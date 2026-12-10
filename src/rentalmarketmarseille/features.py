"""Deterministic row-level feature engineering for Marseille rental listings.

Design Notes
------------
* Independent of imputation internals: operates directly on whatever DataFrame
  columns are passed in (whether ``charges_eur`` is observed, imputed, or missing).
* Never equates missing fees or unknown amenities with zero: ``upfront_move_in_cost_eur``
  remains ``NaN`` when deposit or agency fees are unknown, and ``amenity_score``
  uses ``min_count=1`` so rows with zero known amenities remain ``NaN``.
* Coordinate presence vs. accuracy: ``gps_was_missing`` / ``has_exact_gps`` track
  whether raw latitude/longitude values are present, whereas ``has_valid_gps``
  verifies that coordinates fall inside the configured Marseille bounding box
  before computing ``dist_vieux_port_km``.
"""

import re
import unicodedata

import numpy as np
import pandas as pd

from .config import EnrichmentSettings, load_enrichment_config

RENOVATION_POS = r"\b(?:renove\w*|refait\s+a\s+neuf|entierement\s+renove\w*)\b"
RENOVATION_NEG = (
    r"\b(?:non\s+renove\w*|pas\s+renove\w*|a\s+renover|travaux\s+a\s+prevoir)\b"
)

AMENITY_BINARY_COLUMNS = (
    "is_furnished_binary",
    "has_elevator_binary",
    "has_balcony_terrace_binary",
    "has_parking_binary",
    "is_renovated",
)


def _normalize_text(value: object) -> str:
    """Lowercase and strip Unicode accents without altering missing values."""
    if (
        value is None
        or (isinstance(value, float) and np.isnan(value))
        or pd.isna(value)
    ):
        return ""
    s = unicodedata.normalize("NFKD", str(value).casefold())
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def renovation_from_description(value: object) -> float:
    """Infer renovation status (1.0 / 0.0 / NaN) from listing description text."""
    s = _normalize_text(value)
    if not s:
        return np.nan
    neg = bool(re.search(RENOVATION_NEG, s))
    pos = bool(re.search(RENOVATION_POS, re.sub(RENOVATION_NEG, "", s)))
    if pos and neg:
        return np.nan
    if neg:
        return 0.0
    if pos:
        return 1.0
    return np.nan


def map_status_binary(series: pd.Series) -> pd.Series:
    """Convert standardized Oui/Non (or 1/0/True/False) values to 1.0, 0.0, or NaN."""
    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        return numeric.where(numeric.isin([0.0, 1.0])).astype(float)

    def _convert(val: object) -> float:
        if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
            return np.nan
        norm = _normalize_text(val).strip()
        return {
            "oui": 1.0,
            "true": 1.0,
            "1": 1.0,
            "1.0": 1.0,
            "non": 0.0,
            "false": 0.0,
            "0": 0.0,
            "0.0": 0.0,
        }.get(norm, np.nan)

    return series.map(_convert).astype(float)


def compute_price_per_m2(
    price_total_eur: pd.Series, surface_m2: pd.Series
) -> pd.Series:
    """Compute rounded price per m², returning NaN when surface is missing or <= 0."""
    price = pd.to_numeric(price_total_eur, errors="coerce")
    surface = pd.to_numeric(surface_m2, errors="coerce")
    valid = price.notna() & surface.gt(0)
    result = pd.Series(np.nan, index=price.index, dtype=float)
    result.loc[valid] = (price.loc[valid] / surface.loc[valid]).round(2)
    return result


def add_financial_and_size_features(
    df: pd.DataFrame,
    settings: EnrichmentSettings | None = None,
    *,
    recompute_price_per_m2: bool = False,
) -> pd.DataFrame:
    """Add arrondissement, property type label, price/m², surface/room, net rent & costs."""
    cfg = settings or load_enrichment_config()
    result = df.copy()

    zipcode = result["zipcode"].astype("string").str.extract(r"(\d{5})")[0]
    arr_numeric = pd.to_numeric(zipcode.str[-2:], errors="coerce")
    valid_arr = arr_numeric.isin(cfg.valid_arrondissements)
    result["arrondissement"] = arr_numeric.where(valid_arr).astype("Int64")

    rooms = pd.to_numeric(result["rooms"], errors="coerce")
    bins = [*cfg.room_bins, np.inf]
    result["property_type_label"] = pd.cut(
        rooms, bins=bins, labels=list(cfg.room_labels)
    )

    computed_ppm2 = compute_price_per_m2(
        result["price_total_eur"], result["surface_m2"]
    )
    if "price_per_m2" in result.columns and not recompute_price_per_m2:
        existing_ppm2 = pd.to_numeric(result["price_per_m2"], errors="coerce")
        result["price_per_m2"] = existing_ppm2.fillna(computed_ppm2)
    else:
        result["price_per_m2"] = computed_ppm2

    surface = pd.to_numeric(result["surface_m2"], errors="coerce")
    valid_rooms = surface.notna() & rooms.gt(0)
    surface_per_room = pd.Series(np.nan, index=result.index, dtype=float)
    surface_per_room.loc[valid_rooms] = (
        surface.loc[valid_rooms] / rooms.loc[valid_rooms]
    ).round(2)
    result["surface_per_room"] = surface_per_room

    price_total = pd.to_numeric(result["price_total_eur"], errors="coerce")
    charges = pd.to_numeric(result["charges_eur"], errors="coerce")
    valid_price = price_total.gt(0) & charges.notna()
    charges_share = pd.Series(np.nan, index=result.index, dtype=float)
    charges_share.loc[valid_price] = (
        100.0 * charges.loc[valid_price] / price_total.loc[valid_price]
    ).round(1)
    result["charges_share_pct"] = charges_share

    result["net_rent_eur"] = (price_total - charges).round(2)

    deposit = pd.to_numeric(result["depot_garantie_eur"], errors="coerce")
    fees = pd.to_numeric(result["honoraires_eur"], errors="coerce")
    # Intentional NaN propagation: unknown deposit or fees stay unknown (never 0).
    result["upfront_move_in_cost_eur"] = (price_total + deposit + fees).round(0)

    return result


def add_geographic_features(
    df: pd.DataFrame, settings: EnrichmentSettings | None = None
) -> pd.DataFrame:
    """Add Marseille urban zone mapping, GPS presence/accuracy flags, and Vieux-Port distance."""
    cfg = settings or load_enrichment_config()
    result = df.copy()

    if "arrondissement" not in result.columns:
        zipcode = result["zipcode"].astype("string").str.extract(r"(\d{5})")[0]
        arr_numeric = pd.to_numeric(zipcode.str[-2:], errors="coerce")
        result["arrondissement"] = arr_numeric.where(
            arr_numeric.isin(cfg.valid_arrondissements)
        ).astype("Int64")

    result["urban_zone"] = result["arrondissement"].map(cfg.zone_by_arrondissement)

    lat = pd.to_numeric(result["latitude"], errors="coerce")
    lon = pd.to_numeric(result["longitude"], errors="coerce")

    # Coordinate presence vs. geographic accuracy:
    # gps_was_missing / has_exact_gps reflect whether raw coordinates exist;
    # has_valid_gps checks that coordinates fall inside the Marseille bounding box.
    result["gps_was_missing"] = lat.isna() | lon.isna()
    result["has_exact_gps"] = (~result["gps_was_missing"]).astype(int)
    valid_gps = lat.between(cfg.lat_min, cfg.lat_max) & lon.between(
        cfg.lon_min, cfg.lon_max
    )
    result["has_valid_gps"] = valid_gps

    lat0, lon0 = np.radians([cfg.reference_latitude, cfg.reference_longitude])
    lat_rad, lon_rad = np.radians(lat), np.radians(lon)
    haversine_a = (
        np.sin((lat_rad - lat0) / 2.0) ** 2
        + np.cos(lat0) * np.cos(lat_rad) * np.sin((lon_rad - lon0) / 2.0) ** 2
    )
    distance_km = (
        cfg.earth_radius_km
        * 2.0
        * np.arctan2(np.sqrt(haversine_a), np.sqrt(1.0 - haversine_a))
    )
    result["dist_vieux_port_km"] = distance_km.where(valid_gps).round(2)

    return result


def add_dpe_and_amenity_features(
    df: pd.DataFrame, settings: EnrichmentSettings | None = None
) -> pd.DataFrame:
    """Add DPE numeric/missing flags and binary amenity scores preserving unknown values."""
    cfg = settings or load_enrichment_config()
    result = df.copy()

    dpe_map = {grade.upper(): idx for idx, grade in enumerate(cfg.dpe_grades, start=1)}
    dpe_clean = result["dpe_class"].astype("string").str.strip().str.upper()
    result["dpe_numeric"] = dpe_clean.map(dpe_map).astype(float)
    result["dpe_is_missing"] = result["dpe_numeric"].isna().astype(int)

    for col in ("is_furnished", "has_elevator", "has_balcony_terrace", "has_parking"):
        result[f"{col}_binary"] = map_status_binary(result[col])

    if "raw_text" in result.columns:
        renovated = result["raw_text"].apply(renovation_from_description)
    else:
        renovated = pd.Series(np.nan, index=result.index, dtype=float)

    if "source_site" in result.columns and cfg.untrusted_text_sources:
        untrusted = result["source_site"].isin(cfg.untrusted_text_sources)
        renovated = renovated.where(~untrusted, np.nan)
    result["is_renovated"] = renovated.astype(float)

    amenity_cols = list(AMENITY_BINARY_COLUMNS)
    result["amenities_known_count"] = result[amenity_cols].notna().sum(axis=1)
    # min_count=1 ensures rows with 0 known amenities stay NaN rather than becoming 0.
    result["amenity_score"] = result[amenity_cols].sum(axis=1, min_count=1)

    return result


def build_enrichment_features(
    df: pd.DataFrame,
    settings: EnrichmentSettings | None = None,
    *,
    recompute_price_per_m2: bool = False,
) -> pd.DataFrame:
    """Apply all row-level enrichment features while preserving row count and index."""
    cfg = settings or load_enrichment_config()
    enriched = add_financial_and_size_features(
        df, cfg, recompute_price_per_m2=recompute_price_per_m2
    )
    enriched = add_geographic_features(enriched, cfg)
    enriched = add_dpe_and_amenity_features(enriched, cfg)
    return enriched
