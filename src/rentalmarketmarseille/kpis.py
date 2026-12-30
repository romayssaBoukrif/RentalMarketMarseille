"""Reusable, pure KPI computation functions for the Marseille rental market.

Every function accepts an analysis-ready ``pandas.DataFrame`` (produced by
``features.build_enrichment_features`` and validated by
``validation.validate_analysis_ready``), never mutates its input, and performs
no network I/O, file writes, plotting, or UI state management.

Unit & Population Conventions
-----------------------------
* **Unit of observation (listing)**: one validated source-scoped record from
  Bien'ici, PAP, or ParuVendu. Cross-portal deduplication is heuristic, so
  listing counts measure observed portal advertisements in the snapshot, NOT
  total physical housing stock or verified real-time availability.
* **Period / snapshot**: metrics reflect the acquisition snapshot(s) of the
  input table (never lease-signing transaction dates).
* **Central tendency**: medians are used throughout for skewed monetary and
  surface distributions; median price per m² is always the median of
  per-listing ``price_per_m2`` ratios, never ``median(price) / median(surface)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import build_design_matrices
from scipy.stats import norm
from statsmodels.regression.linear_model import RegressionResultsWrapper

from .integration import SOURCES

FurnishingFilter = Literal["all", "furnished", "unfurnished"]

ZONE_ORDER: tuple[str, ...] = (
    "1. Littoral sud (7e, 8e)",
    "2. Sud et Est (6e, 9e, 12e)",
    "3. Centre et Timone (1er, 4e, 5e)",
    "4. Euromed et Est (2e, 10e, 11e, 13e)",
    "5. Nord et 3e (3e, 14e, 15e, 16e)",
)

ZONE_SHORT_LABELS: dict[str, str] = {
    "1. Littoral sud (7e, 8e)": "Littoral Sud",
    "2. Sud et Est (6e, 9e, 12e)": "Sud & Est",
    "3. Centre et Timone (1er, 4e, 5e)": "Centre & Timone",
    "4. Euromed et Est (2e, 10e, 11e, 13e)": "Euromed & Est",
    "5. Nord et 3e (3e, 14e, 15e, 16e)": "Nord & 3e",
}

PROPERTY_TYPE_ORDER: tuple[str, ...] = ("Studio / T1", "T2", "T3", "T4+")
DPE_ORDER: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G")
SURFACE_BAND_BINS: tuple[float, ...] = (0.0, 25.0, 40.0, 60.0, 80.0, np.inf)
SURFACE_BAND_LABELS: tuple[str, ...] = ("<=25", "25-40", "40-60", "60-80", ">80")

DEFAULT_RENTAL_BUDGET_EUR: float = 800.0
DEFAULT_STUDENT_BUDGET_EUR = DEFAULT_RENTAL_BUDGET_EUR
DEFAULT_MIN_GROUP_SIZE: int = 5


@dataclass(frozen=True)
class HeadlineKPIs:
    """Core snapshot-level rental market indicators."""

    listing_count: int
    median_rent_eur: float
    median_price_per_m2: float
    median_surface_m2: float
    budget_eur: float
    furnishing_filter: FurnishingFilter
    eligible_budget_count: int
    affordable_count: int
    affordability_pct: float


@dataclass(frozen=True)
class AffordabilityResult:
    """Rental affordability metrics with explicit denominator."""

    budget_eur: float
    furnishing_filter: FurnishingFilter
    eligible_count: int
    affordable_count: int
    over_budget_count: int
    affordability_pct: float


def _require_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required KPI columns: {missing}")


def _valid_core_listings(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows with positive rent, surface, and price_per_m2 without mutating df."""
    _require_columns(df, ("price_total_eur", "surface_m2", "price_per_m2"))
    price = pd.to_numeric(df["price_total_eur"], errors="coerce")
    surface = pd.to_numeric(df["surface_m2"], errors="coerce")
    ppm2 = pd.to_numeric(df["price_per_m2"], errors="coerce")
    mask = price.gt(0.0) & surface.gt(0.0) & ppm2.gt(0.0)
    out = df.loc[mask].copy()
    out["price_total_eur"] = price.loc[mask]
    out["surface_m2"] = surface.loc[mask]
    out["price_per_m2"] = ppm2.loc[mask]
    return out


def _apply_furnishing_filter(
    df: pd.DataFrame, furnishing: FurnishingFilter
) -> pd.DataFrame:
    if furnishing == "all":
        return df
    _require_columns(df, ("is_furnished_binary",))
    flag = pd.to_numeric(df["is_furnished_binary"], errors="coerce")
    if furnishing == "furnished":
        return df.loc[flag.eq(1.0)].copy()
    if furnishing == "unfurnished":
        return df.loc[flag.eq(0.0)].copy()
    raise ValueError(
        f"Invalid furnishing filter {furnishing!r}; expected 'all', 'furnished', or 'unfurnished'."
    )


def within_budget_mask(prices: pd.Series, budget_eur: float) -> pd.Series:
    """Select positive monthly rents up to and including the budget."""
    return pd.to_numeric(prices, errors="coerce").between(
        0, budget_eur, inclusive="right"
    )


def compute_affordability(
    df: pd.DataFrame,
    *,
    budget_eur: float = DEFAULT_STUDENT_BUDGET_EUR,
    furnishing: FurnishingFilter = "all",
    urban_zone: str | None = None,
    property_type_label: str | None = None,
) -> AffordabilityResult:
    """Compute rental affordability (% of eligible observed listings).

    Definition
    ----------
    * **Numerator**: eligible listings with ``price_total_eur <= budget_eur``
      (boundary inclusive).
    * **Denominator**: all valid listings (``price_total_eur > 0``) remaining
      after optional geography, property-type, and furnishing filters. When
      ``furnishing == 'all'``, listings with unknown furnishing status remain in
      the denominator; when ``'furnished'`` or ``'unfurnished'`` is selected,
      unknown furnishing rows are excluded from both numerator and denominator.
    * **Empty group**: returns ``affordability_pct = NaN`` (undefined), never
      ``0.0%``, so empty slices are distinguishable from true zero affordability.
    """
    if budget_eur <= 0.0 or not np.isfinite(budget_eur):
        raise ValueError(f"budget_eur must be finite and > 0, got {budget_eur!r}")

    _require_columns(df, ("price_total_eur",))
    price = pd.to_numeric(df["price_total_eur"], errors="coerce")
    sub = df.loc[price.gt(0.0)].copy()
    sub["price_total_eur"] = price.loc[price.gt(0.0)]

    if urban_zone is not None:
        _require_columns(sub, ("urban_zone",))
        sub = sub.loc[sub["urban_zone"].astype("string").eq(urban_zone)].copy()
    if property_type_label is not None:
        _require_columns(sub, ("property_type_label",))
        sub = sub.loc[
            sub["property_type_label"].astype("string").eq(property_type_label)
        ].copy()

    sub = _apply_furnishing_filter(sub, furnishing)

    eligible = len(sub)
    if eligible == 0:
        return AffordabilityResult(
            budget_eur=float(budget_eur),
            furnishing_filter=furnishing,
            eligible_count=0,
            affordable_count=0,
            over_budget_count=0,
            affordability_pct=float("nan"),
        )

    affordable = int(within_budget_mask(sub["price_total_eur"], budget_eur).sum())
    over_budget = eligible - affordable
    pct = round(100.0 * affordable / eligible, 2)
    return AffordabilityResult(
        budget_eur=float(budget_eur),
        furnishing_filter=furnishing,
        eligible_count=eligible,
        affordable_count=affordable,
        over_budget_count=over_budget,
        affordability_pct=pct,
    )


def compute_headline_kpis(
    df: pd.DataFrame,
    *,
    budget_eur: float = DEFAULT_STUDENT_BUDGET_EUR,
    furnishing: FurnishingFilter = "all",
) -> HeadlineKPIs:
    """Compute core snapshot-level KPIs from a validated rental DataFrame."""
    valid = _valid_core_listings(df)
    count = len(valid)
    if count == 0:
        median_rent = float("nan")
        median_ppm2 = float("nan")
        median_surface = float("nan")
    else:
        median_rent = round(float(valid["price_total_eur"].median()), 2)
        median_ppm2 = round(float(valid["price_per_m2"].median()), 2)
        median_surface = round(float(valid["surface_m2"].median()), 2)

    aff = compute_affordability(valid, budget_eur=budget_eur, furnishing=furnishing)
    return HeadlineKPIs(
        listing_count=count,
        median_rent_eur=median_rent,
        median_price_per_m2=median_ppm2,
        median_surface_m2=median_surface,
        budget_eur=aff.budget_eur,
        furnishing_filter=aff.furnishing_filter,
        eligible_budget_count=aff.eligible_count,
        affordable_count=aff.affordable_count,
        affordability_pct=aff.affordability_pct,
    )


def summarize_by_group(
    df: pd.DataFrame,
    group_col: str,
    *,
    categories: tuple[object, ...] | None = None,
    budget_eur: float = DEFAULT_STUDENT_BUDGET_EUR,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> pd.DataFrame:
    """Summarize counts, medians, IQR, and budget share by a categorical column."""
    if min_group_size < 1:
        raise ValueError(f"min_group_size must be >= 1, got {min_group_size!r}")

    _require_columns(df, (group_col,))
    valid = _valid_core_listings(df)

    if categories is None:
        observed_cats = tuple(valid[group_col].dropna().unique().tolist())
    else:
        observed_cats = categories

    rows: list[dict[str, object]] = []
    for cat in observed_cats:
        sub = valid.loc[valid[group_col].eq(cat)]
        n = len(sub)
        if n == 0:
            rows.append(
                {
                    group_col: cat,
                    "listing_count": 0,
                    "meets_min_sample": False,
                    "median_rent_eur": float("nan"),
                    "iqr_rent_eur": float("nan"),
                    "median_price_per_m2": float("nan"),
                    "iqr_price_per_m2": float("nan"),
                    "median_surface_m2": float("nan"),
                    "affordable_count": 0,
                    "affordability_pct": float("nan"),
                }
            )
            continue

        q75_rent, q25_rent = np.percentile(sub["price_total_eur"], [75, 25])
        q75_ppm2, q25_ppm2 = np.percentile(sub["price_per_m2"], [75, 25])
        affordable = int(sub["price_total_eur"].le(budget_eur).sum())
        rows.append(
            {
                group_col: cat,
                "listing_count": n,
                "meets_min_sample": n >= min_group_size,
                "median_rent_eur": round(float(sub["price_total_eur"].median()), 2),
                "iqr_rent_eur": round(float(q75_rent - q25_rent), 2),
                "median_price_per_m2": round(float(sub["price_per_m2"].median()), 2),
                "iqr_price_per_m2": round(float(q75_ppm2 - q25_ppm2), 2),
                "median_surface_m2": round(float(sub["surface_m2"].median()), 2),
                "affordable_count": affordable,
                "affordability_pct": round(100.0 * affordable / n, 2),
            }
        )

    return pd.DataFrame(rows)


def summarize_by_zone(
    df: pd.DataFrame,
    *,
    budget_eur: float = DEFAULT_STUDENT_BUDGET_EUR,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> pd.DataFrame:
    """Summarize rental KPIs across the 5 canonical Marseille urban zones."""
    summary = summarize_by_group(
        df,
        "urban_zone",
        categories=ZONE_ORDER,
        budget_eur=budget_eur,
        min_group_size=min_group_size,
    )
    summary.insert(
        1,
        "zone_short",
        summary["urban_zone"].map(ZONE_SHORT_LABELS).fillna(summary["urban_zone"]),
    )
    return summary


def summarize_by_arrondissement(
    df: pd.DataFrame,
    *,
    budget_eur: float = DEFAULT_STUDENT_BUDGET_EUR,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> pd.DataFrame:
    """Summarize rental KPIs across Marseille arrondissements 1..16."""
    return summarize_by_group(
        df,
        "arrondissement",
        categories=tuple(range(1, 17)),
        budget_eur=budget_eur,
        min_group_size=min_group_size,
    )


def summarize_by_property_type(
    df: pd.DataFrame,
    *,
    budget_eur: float = DEFAULT_STUDENT_BUDGET_EUR,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> pd.DataFrame:
    """Summarize rental KPIs across Studio / T1, T2, T3, and T4+."""
    return summarize_by_group(
        df,
        "property_type_label",
        categories=PROPERTY_TYPE_ORDER,
        budget_eur=budget_eur,
        min_group_size=min_group_size,
    )


def summarize_by_surface_band(
    df: pd.DataFrame,
    *,
    budget_eur: float = DEFAULT_STUDENT_BUDGET_EUR,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> pd.DataFrame:
    """Summarize opposite rent vs. price/m² gradients across surface bands."""
    valid = _valid_core_listings(df)
    valid["surface_band"] = pd.cut(
        valid["surface_m2"],
        bins=list(SURFACE_BAND_BINS),
        labels=list(SURFACE_BAND_LABELS),
        include_lowest=True,
    ).astype(object)
    return summarize_by_group(
        valid,
        "surface_band",
        categories=SURFACE_BAND_LABELS,
        budget_eur=budget_eur,
        min_group_size=min_group_size,
    )


def summarize_dpe_distribution(
    df: pd.DataFrame,
    *,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> tuple[pd.DataFrame, int]:
    """Summarize listing counts and medians by DPE grade (A-G) plus missing count.

    Returns ``(grade_summary_df, missing_dpe_count)`` where missing DPE rows
    are explicitly counted and excluded from grade-level rows.
    """
    _require_columns(df, ("dpe_class",))
    valid = _valid_core_listings(df)
    grades = valid["dpe_class"].astype("string").str.strip().str.upper()
    is_valid_grade = grades.isin(DPE_ORDER)
    missing_count = int((~is_valid_grade).sum())

    graded = valid.loc[is_valid_grade].copy()
    graded["dpe_grade"] = grades.loc[is_valid_grade]
    summary = summarize_by_group(
        graded,
        "dpe_grade",
        categories=DPE_ORDER,
        min_group_size=min_group_size,
    )
    total_graded = int(summary["listing_count"].sum())
    if total_graded > 0:
        summary["share_of_graded_pct"] = (
            100.0 * summary["listing_count"] / total_graded
        ).round(2)
    else:
        summary["share_of_graded_pct"] = float("nan")
    return summary, missing_count


def compute_budget_affordability_by_zone(
    df: pd.DataFrame,
    *,
    budget_eur: float = DEFAULT_STUDENT_BUDGET_EUR,
    furnishing: FurnishingFilter = "all",
) -> pd.DataFrame:
    """Compute monthly rental budget composition preserving zone denominators.

    Mirrors ``visualisation.ipynb``: for each zone, after applying the optional
    furnishing filter, the denominator ``eligible_zone_count`` is ALL valid
    listings in that zone (including over-budget listings). Type shares
    (``Studio / T1``, ``T2``, ``T3``, ``T4+``) and ``over_budget_pct`` therefore
    sum to 100% whenever ``eligible_zone_count > 0``, and are ``NaN`` when a
    zone has zero eligible listings.
    """
    if budget_eur <= 0.0 or not np.isfinite(budget_eur):
        raise ValueError(f"budget_eur must be finite and > 0, got {budget_eur!r}")

    _require_columns(df, ("price_total_eur", "urban_zone", "property_type_label"))
    price = pd.to_numeric(df["price_total_eur"], errors="coerce")
    sub = df.loc[
        price.gt(0.0)
        & df["urban_zone"].isin(ZONE_ORDER)
        & df["property_type_label"].isin(PROPERTY_TYPE_ORDER)
    ].copy()
    sub["price_total_eur"] = price.loc[sub.index]
    sub = _apply_furnishing_filter(sub, furnishing)

    rows: list[dict[str, object]] = []
    for zone in ZONE_ORDER:
        zone_sub = sub.loc[sub["urban_zone"].eq(zone)]
        den = len(zone_sub)
        under = zone_sub.loc[
            within_budget_mask(zone_sub["price_total_eur"], budget_eur)
        ]
        aff_count = len(under)
        over_count = den - aff_count

        row: dict[str, object] = {
            "urban_zone": zone,
            "zone_short": ZONE_SHORT_LABELS[zone],
            "eligible_zone_count": den,
            "affordable_count": aff_count,
            "over_budget_count": over_count,
            "affordability_pct": (
                round(100.0 * aff_count / den, 2) if den > 0 else float("nan")
            ),
            "over_budget_pct": (
                round(100.0 * over_count / den, 2) if den > 0 else float("nan")
            ),
        }
        for typ in PROPERTY_TYPE_ORDER:
            typ_count = int(under["property_type_label"].eq(typ).sum())
            col_slug = (
                typ.lower().replace(" / ", "_").replace("+", "_plus").replace(" ", "_")
            )
            row[f"affordable_{col_slug}_count"] = typ_count
            row[f"affordable_{col_slug}_pct"] = (
                round(100.0 * typ_count / den, 2) if den > 0 else float("nan")
            )
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_upfront_move_in_costs(
    df: pd.DataFrame,
    *,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Summarize upfront move-in costs on complete cases (rent + deposit + fees).

    Unknown deposits or agency fees are never treated as zero; rows with missing
    ``upfront_move_in_cost_eur`` are excluded and counted in
    ``excluded_missing_count``.
    """
    _require_columns(
        df, ("price_total_eur", "upfront_move_in_cost_eur", "is_furnished_binary")
    )
    total_rows = len(df)
    price = pd.to_numeric(df["price_total_eur"], errors="coerce")
    upfront = pd.to_numeric(df["upfront_move_in_cost_eur"], errors="coerce")
    complete_mask = price.gt(0.0) & upfront.ge(0.0)
    complete = df.loc[complete_mask].copy()
    complete["price_total_eur"] = price.loc[complete_mask]
    complete["upfront_move_in_cost_eur"] = upfront.loc[complete_mask]
    complete["rent_months"] = (
        complete["upfront_move_in_cost_eur"] / complete["price_total_eur"]
    )

    eligible_count = len(complete)
    overall: dict[str, object] = {
        "total_listings": total_rows,
        "eligible_complete_count": eligible_count,
        "excluded_missing_count": total_rows - eligible_count,
        "median_upfront_eur": (
            round(float(complete["upfront_move_in_cost_eur"].median()), 2)
            if eligible_count > 0
            else float("nan")
        ),
        "median_rent_months": (
            round(float(complete["rent_months"].median()), 2)
            if eligible_count > 0
            else float("nan")
        ),
    }

    furn = pd.to_numeric(complete["is_furnished_binary"], errors="coerce")
    group_rows: list[dict[str, object]] = []
    for label, flag_val in (("Unfurnished", 0.0), ("Furnished", 1.0)):
        sub = complete.loc[furn.eq(flag_val)]
        n = len(sub)
        group_rows.append(
            {
                "furnishing_status": label,
                "eligible_complete_count": n,
                "meets_min_sample": n >= min_group_size,
                "median_upfront_eur": (
                    round(float(sub["upfront_move_in_cost_eur"].median()), 2)
                    if n > 0
                    else float("nan")
                ),
                "median_rent_months": (
                    round(float(sub["rent_months"].median()), 2)
                    if n > 0
                    else float("nan")
                ),
            }
        )

    return overall, pd.DataFrame(group_rows)


def compare_furnished_by_zone(
    df: pd.DataFrame,
    *,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> pd.DataFrame:
    """Compare furnished vs. unfurnished medians within each urban zone.

    Rows with missing ``is_furnished_binary`` are excluded from both groups.
    """
    _require_columns(df, ("is_furnished_binary", "urban_zone"))
    valid = _valid_core_listings(df)
    furn = pd.to_numeric(valid["is_furnished_binary"], errors="coerce")
    known = valid.loc[furn.isin([0.0, 1.0])].copy()
    known["is_furnished_binary"] = furn.loc[known.index]

    rows: list[dict[str, object]] = []
    for zone in ZONE_ORDER:
        z_sub = known.loc[known["urban_zone"].eq(zone)]
        unfurn = z_sub.loc[z_sub["is_furnished_binary"].eq(0.0)]
        furn_sub = z_sub.loc[z_sub["is_furnished_binary"].eq(1.0)]
        n_unfurn = len(unfurn)
        n_furn = len(furn_sub)

        med_ppm2_unfurn = (
            round(float(unfurn["price_per_m2"].median()), 2)
            if n_unfurn > 0
            else float("nan")
        )
        med_ppm2_furn = (
            round(float(furn_sub["price_per_m2"].median()), 2)
            if n_furn > 0
            else float("nan")
        )
        if n_unfurn > 0 and n_furn > 0 and med_ppm2_unfurn > 0:
            premium_pct = round(
                100.0 * (med_ppm2_furn - med_ppm2_unfurn) / med_ppm2_unfurn, 2
            )
        else:
            premium_pct = float("nan")

        rows.append(
            {
                "urban_zone": zone,
                "zone_short": ZONE_SHORT_LABELS[zone],
                "n_unfurnished": n_unfurn,
                "n_furnished": n_furn,
                "meets_min_sample": (
                    n_unfurn >= min_group_size and n_furn >= min_group_size
                ),
                "median_surface_unfurnished_m2": (
                    round(float(unfurn["surface_m2"].median()), 2)
                    if n_unfurn > 0
                    else float("nan")
                ),
                "median_surface_furnished_m2": (
                    round(float(furn_sub["surface_m2"].median()), 2)
                    if n_furn > 0
                    else float("nan")
                ),
                "median_price_per_m2_unfurnished": med_ppm2_unfurn,
                "median_price_per_m2_furnished": med_ppm2_furn,
                "furnished_ppm2_premium_pct": premium_pct,
            }
        )

    return pd.DataFrame(rows)


def summarize_charges_and_amenities(df: pd.DataFrame) -> dict[str, object]:
    """Summarize observed vs. imputed charges and known-amenity distributions."""
    _require_columns(
        df,
        (
            "charges_eur",
            "charges_share_pct",
            "charges_eur_source",
            "amenities_known_count",
            "amenity_score",
        ),
    )
    total = len(df)
    source = df["charges_eur_source"].astype("string").str.strip()
    observed_mask = source.eq("observed") & df["charges_eur"].notna()
    imputed_mask = source.str.startswith("imputed_") & df["charges_eur"].notna()
    missing_charges_mask = df["charges_eur"].isna()

    observed = df.loc[observed_mask]
    all_with_charges = df.loc[df["charges_eur"].notna()]

    known_amenities = df.loc[
        pd.to_numeric(df["amenities_known_count"], errors="coerce").gt(0)
        & df["amenity_score"].notna()
    ]

    return {
        "total_listings": total,
        "observed_charges_count": int(observed_mask.sum()),
        "imputed_charges_count": int(imputed_mask.sum()),
        "missing_charges_count": int(missing_charges_mask.sum()),
        "median_observed_charges_eur": (
            round(float(observed["charges_eur"].median()), 2)
            if len(observed) > 0
            else float("nan")
        ),
        "median_observed_charges_share_pct": (
            round(float(observed["charges_share_pct"].median()), 2)
            if len(observed) > 0
            else float("nan")
        ),
        "median_all_charges_eur": (
            round(float(all_with_charges["charges_eur"].median()), 2)
            if len(all_with_charges) > 0
            else float("nan")
        ),
        "amenities_known_listings_count": len(known_amenities),
        "amenities_unknown_listings_count": total - len(known_amenities),
        "median_amenity_score": (
            round(float(known_amenities["amenity_score"].median()), 2)
            if len(known_amenities) > 0
            else float("nan")
        ),
    }


@dataclass(frozen=True)
class ZoneAncova:
    """One HC3 fit and the complete cases defining its reference population."""

    model: RegressionResultsWrapper
    complete: pd.DataFrame
    reference_surface_m2: float
    zones: tuple[str, ...]

    def profile_grid(
        self,
        zones: tuple[str, ...],
        surfaces: float | np.ndarray,
        property_type_label: str,
        is_furnished: int,
        dpe_class: str,
    ) -> pd.DataFrame:
        """Build prediction inputs with the original model's surface centering."""
        profile = {
            "property_type_label": property_type_label,
            "is_furnished_binary": float(is_furnished),
            "dpe_class": dpe_class.upper(),
        }
        for column, value in profile.items():
            if not self.complete[column].eq(value).any():
                raise ValueError(f"Unsupported profile: {column} = {value}.")
        if not all(zone in self.zones for zone in zones):
            raise ValueError("A selected zone has no complete observations.")
        if not np.isfinite(surfaces).all() or np.any(np.asarray(surfaces) <= 0):
            raise ValueError("Surface must be positive and finite.")
        return pd.DataFrame(
            {
                **profile,
                "urban_zone": zones,
                "surface_centered": np.log(surfaces / self.reference_surface_m2),
            }
        )


def fit_zone_ancova_model(df: pd.DataFrame) -> ZoneAncova:
    """Fit the notebook's log-rent model once for both adjusted comparisons."""
    cols = (
        "price_total_eur",
        "surface_m2",
        "urban_zone",
        "property_type_label",
        "is_furnished_binary",
        "dpe_class",
    )
    _require_columns(df, cols)
    comp = df.loc[:, list(cols)].dropna().copy()
    for column in ("price_total_eur", "surface_m2", "is_furnished_binary"):
        comp[column] = pd.to_numeric(comp[column], errors="coerce").astype(float)
    comp = comp.loc[
        comp["price_total_eur"].gt(0)
        & np.isfinite(comp["price_total_eur"])
        & comp["surface_m2"].gt(0)
        & np.isfinite(comp["surface_m2"])
        & comp["is_furnished_binary"].isin([0, 1])
    ].copy()
    for column in ("urban_zone", "property_type_label", "dpe_class"):
        comp[column] = comp[column].astype(object)
    observed = set(comp["urban_zone"])
    present_zones = tuple(z for z in ZONE_ORDER if z in observed)
    if len(comp) < 15 or len(present_zones) < 2:
        raise ValueError(
            "Insufficient complete multi-zone cases to fit the adjusted ANCOVA model."
        )

    ref_surface = float(comp["surface_m2"].median())
    comp["surface_centered"] = np.log(comp["surface_m2"] / ref_surface)

    model = smf.ols(
        "np.log(price_total_eur) ~ surface_centered * C(urban_zone)"
        " + C(property_type_label) + C(is_furnished_binary) + C(dpe_class)",
        data=comp,
    ).fit(cov_type="HC3")

    if model.df_resid <= 0 or model.model.rank < model.model.exog.shape[1]:
        raise ValueError(
            "Insufficient independent observations for the adjusted model."
        )
    if (
        not np.isfinite(model.params).all()
        or not np.isfinite(model.cov_params()).all().all()
    ):
        raise ValueError(
            "The adjusted model has non-finite coefficients or uncertainty."
        )
    return ZoneAncova(model, comp, ref_surface, present_zones)


def fit_adjusted_zone_ancova(
    df: pd.DataFrame | ZoneAncova,
    *,
    property_type_label: str = "Studio / T1",
    surface_m2: float = 23.0,
    is_furnished: int = 1,
    dpe_class: str = "C",
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Estimate monthly rent and robust 95% intervals for an identical profile."""
    fit = df if isinstance(df, ZoneAncova) else fit_zone_ancova_model(df)
    model, comp, ref_surface = fit.model, fit.complete, fit.reference_surface_m2
    present_zones = fit.zones
    pred_grid = fit.profile_grid(
        present_zones, float(surface_m2), property_type_label, is_furnished, dpe_class
    )

    summary = model.get_prediction(pred_grid).summary_frame(alpha=0.05)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        rents = np.exp(summary[["mean", "mean_ci_lower", "mean_ci_upper"]].to_numpy())
    if not np.isfinite(rents).all() or (rents <= 0).any():
        raise ValueError(
            "The model cannot estimate finite rents and intervals for this profile."
        )
    rows: list[dict[str, object]] = []
    for idx, zone in enumerate(present_zones):
        exact_support = int(
            (
                comp["urban_zone"].eq(zone)
                & comp["property_type_label"].eq(property_type_label)
                & comp["is_furnished_binary"].eq(float(is_furnished))
                & comp["dpe_class"].eq(dpe_class.upper())
            ).sum()
        )
        rows.append(
            {
                "urban_zone": zone,
                "zone_short": ZONE_SHORT_LABELS.get(zone, zone),
                "adjusted_rent_eur": round(float(rents[idx, 0]), 2),
                "ci_95_lower_eur": round(float(rents[idx, 1]), 2),
                "ci_95_upper_eur": round(float(rents[idx, 2]), 2),
                "exact_profile_support": exact_support,
            }
        )

    diagnostics: dict[str, float | int] = {
        "complete_cases": len(comp),
        "adjusted_r2": round(float(model.rsquared_adj), 4),
        "reference_surface_m2": round(ref_surface, 2),
    }
    return pd.DataFrame(rows), diagnostics


def compute_adjusted_rent_gap(
    df: pd.DataFrame | ZoneAncova,
    *,
    zone_a: str,
    zone_b: str,
    property_type_label: str = "Studio / T1",
    is_furnished: int = 1,
    dpe_class: str = "C",
) -> pd.DataFrame:
    """Return 100 × (rent A / rent B − 1) and pointwise HC3 intervals."""
    if zone_a == zone_b:
        raise ValueError("Choose two different zones.")
    fit = df if isinstance(df, ZoneAncova) else fit_zone_ancova_model(df)
    comp = fit.complete
    typical = comp.loc[
        comp["property_type_label"].eq(property_type_label), "surface_m2"
    ]
    if typical.empty:
        raise ValueError(f"Unsupported property type: {property_type_label}.")
    low, high = typical.quantile([0.10, 0.90])
    if high <= max(10, low):
        raise ValueError("Insufficient surface variation for this property type.")
    sizes = np.linspace(max(10, low), high, 45)
    grid = fit.profile_grid(
        (zone_a,) * len(sizes) + (zone_b,) * len(sizes),
        np.tile(sizes, 2),
        property_type_label,
        is_furnished,
        dpe_class,
    )
    design = fit.model.model.data.model_spec
    matrix = np.asarray(build_design_matrices([design], grid)[0])
    first, second = np.split(matrix, 2)
    contrast = first - second
    log_ratio = contrast @ fit.model.params.to_numpy()
    # Each row uses the full joint covariance of both zone predictions.
    variance = np.einsum(
        "ij,jk,ik->i", contrast, fit.model.cov_params().to_numpy(), contrast
    )
    margin = norm.ppf(0.975) * np.sqrt(np.maximum(variance, 0.0))
    with np.errstate(over="ignore", invalid="ignore"):
        gaps = 100 * np.expm1(
            np.column_stack([log_ratio, log_ratio - margin, log_ratio + margin])
        )
    if not np.isfinite(gaps).all():
        raise ValueError(
            "The model cannot estimate a finite gap and interval for these zones."
        )
    result = pd.DataFrame(
        gaps, columns=["gap_pct", "ci_95_lower_pct", "ci_95_upper_pct"]
    )
    result.insert(0, "surface_m2", sizes)
    return result


def compute_dpe_fg_share(
    df: pd.DataFrame,
    *,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> dict[str, object]:
    """Compute share of F/G listings among known DPE grades (A-G).

    Missing or unrecognized DPE grades are excluded from the denominator and
    reported separately as ``missing_dpe_count`` and ``missing_dpe_share_pct``.
    """
    if min_group_size < 1:
        raise ValueError(f"min_group_size must be >= 1, got {min_group_size!r}")

    _require_columns(df, ("dpe_class",))
    valid = _valid_core_listings(df)
    total_valid = len(valid)

    grades = valid["dpe_class"].astype("string").str.strip().str.upper()
    known_mask = grades.isin(DPE_ORDER)
    known_count = int(known_mask.sum())
    missing_count = total_valid - known_count
    fg_count = int(grades.loc[known_mask].isin(("F", "G")).sum())

    return {
        "total_listings": total_valid,
        "known_dpe_count": known_count,
        "fg_count": fg_count,
        "fg_share_of_known_pct": (
            round(100.0 * fg_count / known_count, 2)
            if known_count > 0
            else float("nan")
        ),
        "missing_dpe_count": missing_count,
        "missing_dpe_share_pct": (
            round(100.0 * missing_count / total_valid, 2)
            if total_valid > 0
            else float("nan")
        ),
        "meets_min_sample": known_count >= min_group_size,
    }


def summarize_by_portal(
    df: pd.DataFrame,
    *,
    budget_eur: float = DEFAULT_STUDENT_BUDGET_EUR,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
    portals: tuple[str, ...] = SOURCES,
) -> pd.DataFrame:
    """Summarize advertisement counts, shares, and medians by source portal."""
    _require_columns(df, ("source_site",))
    labels = {portal.casefold(): portal for portal in portals}
    sites = df["source_site"].astype("string").str.strip().str.casefold()
    summary = summarize_by_group(
        df.assign(source_site=sites.map(labels)),
        "source_site",
        categories=portals,
        budget_eur=budget_eur,
        min_group_size=min_group_size,
    )
    total = int(summary["listing_count"].sum())
    if total > 0:
        summary["share_of_listings_pct"] = (
            100.0 * summary["listing_count"] / total
        ).round(2)
    else:
        summary["share_of_listings_pct"] = float("nan")
    return summary


def summarize_zone_by_property_type(
    df: pd.DataFrame,
    *,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> pd.DataFrame:
    """Cross-group summary of advertisement counts, shares, and medians for zone x property type."""
    _require_columns(df, ("urban_zone", "property_type_label"))
    valid = _valid_core_listings(df)
    rows: list[dict[str, object]] = []
    for zone in ZONE_ORDER:
        z_sub = valid.loc[valid["urban_zone"].eq(zone)]
        zone_total = len(z_sub)
        for ptype in PROPERTY_TYPE_ORDER:
            sub = z_sub.loc[z_sub["property_type_label"].eq(ptype)]
            n = len(sub)
            rows.append(
                {
                    "urban_zone": zone,
                    "zone_short": ZONE_SHORT_LABELS[zone],
                    "property_type_label": ptype,
                    "listing_count": n,
                    "share_of_zone_pct": (
                        round(100.0 * n / zone_total, 2)
                        if zone_total > 0
                        else float("nan")
                    ),
                    "meets_min_sample": n >= min_group_size,
                    "median_rent_eur": (
                        round(float(sub["price_total_eur"].median()), 2)
                        if n > 0
                        else float("nan")
                    ),
                    "median_price_per_m2": (
                        round(float(sub["price_per_m2"].median()), 2)
                        if n > 0
                        else float("nan")
                    ),
                }
            )
    return pd.DataFrame(rows)


def summarize_dpe_by_furnishing(
    df: pd.DataFrame,
    *,
    min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
) -> tuple[pd.DataFrame, int]:
    """Cross-group summary of DPE grade (A-G) x furnishing status.

    Rows with missing DPE grade or unknown furnishing status are excluded from
    the cross-tab rows and counted in ``excluded_missing_count``.
    """
    _require_columns(df, ("dpe_class", "is_furnished_binary"))
    valid = _valid_core_listings(df)
    grades = valid["dpe_class"].astype("string").str.strip().str.upper()
    furn = pd.to_numeric(valid["is_furnished_binary"], errors="coerce")

    complete_mask = grades.isin(DPE_ORDER) & furn.isin([0.0, 1.0])
    excluded_count = int((~complete_mask).sum())
    comp = valid.loc[complete_mask].copy()
    comp["dpe_grade"] = grades.loc[complete_mask]
    comp["furnishing_flag"] = furn.loc[complete_mask]

    rows: list[dict[str, object]] = []
    for grade in DPE_ORDER:
        g_sub = comp.loc[comp["dpe_grade"].eq(grade)]
        grade_total = len(g_sub)
        for label, flag_val in (("Unfurnished", 0.0), ("Furnished", 1.0)):
            sub = g_sub.loc[g_sub["furnishing_flag"].eq(flag_val)]
            n = len(sub)
            rows.append(
                {
                    "dpe_grade": grade,
                    "furnishing_status": label,
                    "listing_count": n,
                    "share_of_dpe_grade_pct": (
                        round(100.0 * n / grade_total, 2)
                        if grade_total > 0
                        else float("nan")
                    ),
                    "meets_min_sample": n >= min_group_size,
                    "median_rent_eur": (
                        round(float(sub["price_total_eur"].median()), 2)
                        if n > 0
                        else float("nan")
                    ),
                    "median_price_per_m2": (
                        round(float(sub["price_per_m2"].median()), 2)
                        if n > 0
                        else float("nan")
                    ),
                }
            )
    return pd.DataFrame(rows), excluded_count
