"""Pandera publication-gate validation for the analysis-ready Marseille dataset."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from .config import Config, EnrichmentSettings, load_config, load_enrichment_config
from .integration import SOURCES

CROSS_SOURCE_DUPLICATE_POLICY = (
    "Confirmed within-source duplicates sharing (source_site, listing_id) or "
    "(source_site, url) are forbidden and must be deduplicated prior to publication. "
    "Cross-source candidate duplicates (the same physical apartment advertised across "
    "different portals such as Bienici and PAP) are intentionally retained in the "
    "analysis-ready dataset and exported separately for review."
)

ANALYSIS_READY_REQUIRED_COLUMNS: tuple[str, ...] = (
    "source_site",
    "listing_id",
    "url",
    "title",
    "property_type",
    "price_total_eur",
    "surface_m2",
    "rooms",
    "bedrooms",
    "zipcode",
    "charges_eur",
    "depot_garantie_eur",
    "honoraires_eur",
    "dpe_class",
    "ges_class",
    "is_furnished",
    "has_elevator",
    "has_balcony_terrace",
    "has_parking",
    "latitude",
    "longitude",
    "raw_text",
    "price_per_m2",
    "charges_eur_estimated",
    "charges_eur_source",
    "arrondissement",
    "property_type_label",
    "surface_per_room",
    "charges_share_pct",
    "net_rent_eur",
    "upfront_move_in_cost_eur",
    "urban_zone",
    "gps_was_missing",
    "has_exact_gps",
    "has_valid_gps",
    "dist_vieux_port_km",
    "dpe_numeric",
    "dpe_is_missing",
    "is_furnished_binary",
    "has_elevator_binary",
    "has_balcony_terrace_binary",
    "has_parking_binary",
    "is_renovated",
    "amenities_known_count",
    "amenity_score",
)

VALID_CHARGES_SOURCES = frozenset(
    {"observed", "imputed_random_forest", "imputed_median", "missing"}
)


class DatasetValidationError(RuntimeError):
    """Raised when the analysis-ready dataset violates the publication contract."""

    def __init__(
        self,
        message: str,
        violations: list[dict[str, object]] | None = None,
    ) -> None:
        self.violations = violations or []
        super().__init__(message)


def _normalize_zipcode_series(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return text.str.replace(r"\.0$", "", regex=True)


def _non_empty_mask(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype("string").str.strip().ne("")


def build_analysis_ready_schema(
    config: Config | None = None,
    enrichment_settings: EnrichmentSettings | None = None,
) -> pa.DataFrameSchema:
    """Build the Pandera schema for the final analysis-ready dataset."""
    cfg = config or load_config()
    enrich = enrichment_settings or load_enrichment_config()

    valid_zipcodes = {
        f"{cfg.postal_code_prefix}{arr:02d}" for arr in cfg.valid_arrondissements
    }
    valid_sources = {src.casefold() for src in SOURCES}
    valid_zones = set(enrich.zone_by_arrondissement.values())
    valid_room_labels = set(enrich.room_labels)
    valid_energy = {grade.upper() for grade in enrich.dpe_grades}

    def _check_source_identity(df: pd.DataFrame) -> pd.Series:
        return _non_empty_mask(df["listing_id"]) | _non_empty_mask(df["url"])

    def _check_unique_source_listing_id(df: pd.DataFrame) -> pd.Series:
        has_id = _non_empty_mask(df["listing_id"])
        keys = pd.DataFrame(
            {
                "site": df["source_site"].astype("string").str.strip().str.casefold(),
                "id": df["listing_id"].astype("string").str.strip(),
            },
            index=df.index,
        )
        dup = has_id & keys.duplicated(subset=["site", "id"], keep=False)
        return ~dup

    def _check_unique_source_url(df: pd.DataFrame) -> pd.Series:
        has_url = _non_empty_mask(df["url"])
        keys = pd.DataFrame(
            {
                "site": df["source_site"].astype("string").str.strip().str.casefold(),
                "url": df["url"].astype("string").str.strip(),
            },
            index=df.index,
        )
        dup = has_url & keys.duplicated(subset=["site", "url"], keep=False)
        return ~dup

    def _check_zipcode_arrondissement_match(df: pd.DataFrame) -> pd.Series:
        zips = _normalize_zipcode_series(df["zipcode"])
        zip_arr = pd.to_numeric(zips.str[-2:], errors="coerce")
        arr = pd.to_numeric(df["arrondissement"], errors="coerce")
        return zip_arr.notna() & arr.notna() & zip_arr.eq(arr)

    def _check_price_per_m2_consistency(df: pd.DataFrame) -> pd.Series:
        price = pd.to_numeric(df["price_total_eur"], errors="coerce")
        surface = pd.to_numeric(df["surface_m2"], errors="coerce")
        ppm2 = pd.to_numeric(df["price_per_m2"], errors="coerce")
        expected = (price / surface).round(2)
        return ppm2.notna() & expected.notna() & (ppm2 - expected).abs().le(0.05)

    def _check_charges_bounds_and_net_rent(df: pd.DataFrame) -> pd.Series:
        price = pd.to_numeric(df["price_total_eur"], errors="coerce")
        charges = pd.to_numeric(df["charges_eur"], errors="coerce")
        net_rent = pd.to_numeric(df["net_rent_eur"], errors="coerce")

        missing_charges = charges.isna()
        valid_limits = (
            charges.ge(0.0)
            & charges.le(cfg.max_charges_eur)
            & charges.le(cfg.max_charges_rent_ratio * price + 0.01)
        )
        expected_net = (price - charges).round(2)
        valid_net = net_rent.notna() & (net_rent - expected_net).abs().le(0.05)
        return (missing_charges & net_rent.isna()) | (
            (~missing_charges) & valid_limits & valid_net
        )

    def _check_imputation_contract(df: pd.DataFrame) -> pd.Series:
        charges = pd.to_numeric(df["charges_eur"], errors="coerce")
        estimated = df["charges_eur_estimated"].astype(bool)
        source = df["charges_eur_source"].astype("string").str.strip()

        valid_imputed = (
            estimated
            & charges.notna()
            & source.isin({"imputed_random_forest", "imputed_median"})
        )
        valid_observed = (~estimated) & charges.notna() & source.eq("observed")
        valid_missing = (~estimated) & charges.isna() & source.eq("missing")
        return valid_imputed | valid_observed | valid_missing

    def _check_amenity_score_consistency(df: pd.DataFrame) -> pd.Series:
        known = pd.to_numeric(df["amenities_known_count"], errors="coerce")
        score = pd.to_numeric(df["amenity_score"], errors="coerce")

        zero_known = known.eq(0) & score.isna()
        positive_known = (
            known.between(1, 5) & score.notna() & score.ge(0.0) & score.le(known)
        )
        return zero_known | positive_known

    def _check_gps_consistency(df: pd.DataFrame) -> pd.Series:
        lat = pd.to_numeric(df["latitude"], errors="coerce")
        lon = pd.to_numeric(df["longitude"], errors="coerce")
        missing_flag = df["gps_was_missing"].astype(bool)
        exact_flag = pd.to_numeric(df["has_exact_gps"], errors="coerce")
        valid_flag = df["has_valid_gps"].astype(bool)
        dist = pd.to_numeric(df["dist_vieux_port_km"], errors="coerce")

        raw_missing = lat.isna() | lon.isna()
        presence_ok = missing_flag.eq(raw_missing) & exact_flag.eq(
            (~raw_missing).astype(int)
        )
        in_bbox = (
            (~raw_missing)
            & lat.between(enrich.lat_min, enrich.lat_max)
            & lon.between(enrich.lon_min, enrich.lon_max)
        )
        bbox_ok = valid_flag.eq(in_bbox)
        dist_ok = (valid_flag & dist.notna() & dist.ge(0.0)) | (
            (~valid_flag) & dist.isna()
        )
        return presence_ok & bbox_ok & dist_ok

    def _check_dpe_consistency(df: pd.DataFrame) -> pd.Series:
        dpe_num = pd.to_numeric(df["dpe_numeric"], errors="coerce")
        dpe_missing = pd.to_numeric(df["dpe_is_missing"], errors="coerce")
        return (dpe_num.isna() & dpe_missing.eq(1)) | (
            dpe_num.between(1.0, float(len(enrich.dpe_grades))) & dpe_missing.eq(0)
        )

    return pa.DataFrameSchema(
        columns={
            "source_site": pa.Column(
                None,
                nullable=False,
                checks=[
                    pa.Check(
                        lambda s: (
                            s.astype("string")
                            .str.strip()
                            .str.casefold()
                            .isin(valid_sources)
                        ),
                        error=f"source_site must be one of {SOURCES}",
                    )
                ],
            ),
            "listing_id": pa.Column(None, nullable=True),
            "url": pa.Column(None, nullable=True),
            "title": pa.Column(None, nullable=True),
            "property_type": pa.Column(None, nullable=True),
            "price_total_eur": pa.Column(
                float,
                coerce=True,
                nullable=False,
                checks=[
                    pa.Check.in_range(
                        min_value=cfg.min_rent_eur,
                        max_value=cfg.max_rent_eur,
                    )
                ],
            ),
            "surface_m2": pa.Column(
                float,
                coerce=True,
                nullable=False,
                checks=[
                    pa.Check.in_range(
                        min_value=cfg.min_surface_m2,
                        max_value=cfg.max_surface_m2,
                    )
                ],
            ),
            "rooms": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: s.isna() | s.between(1.0, float(cfg.max_rooms)),
                        error=f"rooms must be within [1, {cfg.max_rooms}] when present",
                    )
                ],
            ),
            "bedrooms": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: s.isna() | s.between(0.0, float(cfg.max_rooms)),
                        error="bedrooms must be >= 0 when present",
                    )
                ],
            ),
            "zipcode": pa.Column(
                None,
                nullable=False,
                checks=[
                    pa.Check(
                        lambda s: _normalize_zipcode_series(s).isin(valid_zipcodes),
                        error="zipcode must be a valid Marseille postal code (13001-13016)",
                    )
                ],
            ),
            "charges_eur": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: s.isna() | s.between(0.0, cfg.max_charges_eur),
                        error=f"charges_eur must lie within [0, {cfg.max_charges_eur}] when present",
                    )
                ],
            ),
            "depot_garantie_eur": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: s.isna() | s.ge(0.0),
                        error="depot_garantie_eur must be >= 0 when present",
                    )
                ],
            ),
            "honoraires_eur": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: s.isna() | s.ge(0.0),
                        error="honoraires_eur must be >= 0 when present",
                    )
                ],
            ),
            "dpe_class": pa.Column(
                None,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: (
                            s.isna()
                            | s.astype("string")
                            .str.strip()
                            .str.upper()
                            .isin(valid_energy)
                        ),
                        error="dpe_class must be in A-G when present",
                    )
                ],
            ),
            "ges_class": pa.Column(
                None,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: (
                            s.isna()
                            | s.astype("string")
                            .str.strip()
                            .str.upper()
                            .isin(valid_energy)
                        ),
                        error="ges_class must be in A-G when present",
                    )
                ],
            ),
            "is_furnished": pa.Column(
                None,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: (
                            s.isna()
                            | s.astype("string").str.strip().isin({"Oui", "Non"})
                        ),
                        error="is_furnished must be 'Oui', 'Non', or missing",
                    )
                ],
            ),
            "has_elevator": pa.Column(
                None,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: (
                            s.isna()
                            | s.astype("string").str.strip().isin({"Oui", "Non"})
                        ),
                        error="has_elevator must be 'Oui', 'Non', or missing",
                    )
                ],
            ),
            "has_balcony_terrace": pa.Column(
                None,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: (
                            s.isna()
                            | s.astype("string").str.strip().isin({"Oui", "Non"})
                        ),
                        error="has_balcony_terrace must be 'Oui', 'Non', or missing",
                    )
                ],
            ),
            "has_parking": pa.Column(
                None,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: (
                            s.isna()
                            | s.astype("string").str.strip().isin({"Oui", "Non"})
                        ),
                        error="has_parking must be 'Oui', 'Non', or missing",
                    )
                ],
            ),
            "latitude": pa.Column(float, coerce=True, nullable=True),
            "longitude": pa.Column(float, coerce=True, nullable=True),
            "raw_text": pa.Column(None, nullable=True),
            "price_per_m2": pa.Column(
                float,
                coerce=True,
                nullable=False,
                checks=[
                    pa.Check.in_range(
                        min_value=cfg.min_price_per_m2,
                        max_value=cfg.max_price_per_m2,
                    )
                ],
            ),
            "charges_eur_estimated": pa.Column(bool, coerce=True, nullable=False),
            "charges_eur_source": pa.Column(
                None,
                nullable=False,
                checks=[
                    pa.Check(
                        lambda s: (
                            s.astype("string").str.strip().isin(VALID_CHARGES_SOURCES)
                        ),
                        error=f"charges_eur_source must be one of {sorted(VALID_CHARGES_SOURCES)}",
                    )
                ],
            ),
            "arrondissement": pa.Column(
                int,
                coerce=True,
                nullable=False,
                checks=[pa.Check.isin(cfg.valid_arrondissements)],
            ),
            "property_type_label": pa.Column(
                None,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: (
                            s.isna()
                            | s.astype("string").str.strip().isin(valid_room_labels)
                        ),
                        error=f"property_type_label must be in {sorted(valid_room_labels)} when present",
                    )
                ],
            ),
            "surface_per_room": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: s.isna() | s.gt(0.0),
                        error="surface_per_room must be > 0 when present",
                    )
                ],
            ),
            "charges_share_pct": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: (
                            s.isna()
                            | s.between(0.0, cfg.max_charges_rent_ratio * 100.0 + 0.1)
                        ),
                        error="charges_share_pct exceeds configured maximum share",
                    )
                ],
            ),
            "net_rent_eur": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: s.isna() | s.gt(0.0),
                        error="net_rent_eur must be > 0 when present",
                    )
                ],
            ),
            "upfront_move_in_cost_eur": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: s.isna() | s.gt(0.0),
                        error="upfront_move_in_cost_eur must be > 0 when present",
                    )
                ],
            ),
            "urban_zone": pa.Column(
                None,
                nullable=False,
                checks=[
                    pa.Check(
                        lambda s: s.astype("string").str.strip().isin(valid_zones),
                        error="urban_zone must match configured Marseille urban zones",
                    )
                ],
            ),
            "gps_was_missing": pa.Column(bool, coerce=True, nullable=False),
            "has_exact_gps": pa.Column(
                int,
                coerce=True,
                nullable=False,
                checks=[pa.Check.isin([0, 1])],
            ),
            "has_valid_gps": pa.Column(bool, coerce=True, nullable=False),
            "dist_vieux_port_km": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: s.isna() | s.ge(0.0),
                        error="dist_vieux_port_km must be >= 0 when present",
                    )
                ],
            ),
            "dpe_numeric": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: (
                            s.isna() | s.between(1.0, float(len(enrich.dpe_grades)))
                        ),
                        error="dpe_numeric must be in [1, 7] when present",
                    )
                ],
            ),
            "dpe_is_missing": pa.Column(
                int,
                coerce=True,
                nullable=False,
                checks=[pa.Check.isin([0, 1])],
            ),
            "is_furnished_binary": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[pa.Check(lambda s: s.isna() | s.isin([0.0, 1.0]))],
            ),
            "has_elevator_binary": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[pa.Check(lambda s: s.isna() | s.isin([0.0, 1.0]))],
            ),
            "has_balcony_terrace_binary": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[pa.Check(lambda s: s.isna() | s.isin([0.0, 1.0]))],
            ),
            "has_parking_binary": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[pa.Check(lambda s: s.isna() | s.isin([0.0, 1.0]))],
            ),
            "is_renovated": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[pa.Check(lambda s: s.isna() | s.isin([0.0, 1.0]))],
            ),
            "amenities_known_count": pa.Column(
                int,
                coerce=True,
                nullable=False,
                checks=[pa.Check.in_range(min_value=0, max_value=5)],
            ),
            "amenity_score": pa.Column(
                float,
                coerce=True,
                nullable=True,
                checks=[
                    pa.Check(
                        lambda s: s.isna() | s.between(0.0, 5.0),
                        error="amenity_score must lie within [0, 5] when present",
                    )
                ],
            ),
        },
        checks=[
            pa.Check(
                _check_source_identity,
                error="every row must have a non-empty source-scoped listing_id or url",
            ),
            pa.Check(
                _check_unique_source_listing_id,
                error="duplicate (source_site, listing_id) detected in final dataset",
            ),
            pa.Check(
                _check_unique_source_url,
                error="duplicate (source_site, url) detected in final dataset",
            ),
            pa.Check(
                _check_zipcode_arrondissement_match,
                error="zipcode suffix must match arrondissement",
            ),
            pa.Check(
                _check_price_per_m2_consistency,
                error="price_per_m2 must equal round(price_total_eur / surface_m2, 2) within 0.05",
            ),
            pa.Check(
                _check_charges_bounds_and_net_rent,
                error="charges_eur and net_rent_eur must satisfy configured limits and price - charges",
            ),
            pa.Check(
                _check_imputation_contract,
                error="charges_eur_estimated and charges_eur_source must match charges_eur presence",
            ),
            pa.Check(
                _check_amenity_score_consistency,
                error="amenity_score must be NaN when amenities_known_count == 0 and <= amenities_known_count otherwise",
            ),
            pa.Check(
                _check_gps_consistency,
                error="gps_was_missing, has_exact_gps, has_valid_gps, and dist_vieux_port_km must be mutually consistent",
            ),
            pa.Check(
                _check_dpe_consistency,
                error="dpe_numeric and dpe_is_missing must be mutually consistent",
            ),
        ],
        strict=False,
        ordered=False,
    )


def validate_analysis_ready(
    df: pd.DataFrame,
    config: Config | None = None,
    enrichment_settings: EnrichmentSettings | None = None,
) -> pd.DataFrame:
    """Validate the final analysis-ready dataset before publication.

    Rejects empty tables, missing mandatory KPI/provenance columns, invalid
    Marseille postal codes, source-scoped duplicate keys, out-of-range numeric
    values, and cross-field inconsistencies by raising :class:`DatasetValidationError`.
    """
    if not isinstance(df, pd.DataFrame):
        raise DatasetValidationError(
            f"Expected a pandas DataFrame, got {type(df).__name__}."
        )
    if df.empty:
        raise DatasetValidationError(
            "Analysis-ready dataset is empty (0 rows); refusing to publish."
        )
    if df.columns.duplicated().any():
        dups = df.columns[df.columns.duplicated()].tolist()
        raise DatasetValidationError(
            f"Duplicate column names detected in analysis-ready dataset: {dups}."
        )

    missing_cols = [
        col for col in ANALYSIS_READY_REQUIRED_COLUMNS if col not in df.columns
    ]
    if missing_cols:
        raise DatasetValidationError(
            f"Analysis-ready dataset is missing required columns: {missing_cols}.",
            violations=[{"check": "missing_columns", "columns": missing_cols}],
        )

    schema = build_analysis_ready_schema(config, enrichment_settings)
    try:
        validated = schema.validate(df.copy(), lazy=True)
    except pa.errors.SchemaErrors as exc:
        records = exc.failure_cases.to_dict(orient="records")
        summary = "; ".join(
            f"{row.get('column')}: {row.get('check')}" for row in records[:6]
        )
        raise DatasetValidationError(
            f"Analysis-ready validation failed ({len(records)} failure(s)): {summary}",
            violations=records,
        ) from exc

    return validated
