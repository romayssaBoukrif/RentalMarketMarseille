"""Data cleaning and validation rules for integrated Marseille rental listings.

All functions treat their input DataFrame as immutable (returning a fresh copy)
and preserve the exact business rules established in
`notebooks/integration_cleaning_preprocessing.ipynb`.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd

from rentalmarketmarseille.config import Config, load_config

__all__ = [
    "AMENITY_COLUMNS",
    "VALID_ENERGY_GRADES",
    "clean_financial_and_room_inconsistencies",
    "clean_listings",
    "deduplicate_listings",
    "filter_seasonal_and_price_outliers",
    "filter_valid_listings",
    "find_cross_source_candidates",
    "normalize_amenities_and_infer_parking",
    "normalize_text",
    "normalize_yes_no",
    "parking_from_description",
]

logger = logging.getLogger(__name__)

VALID_ENERGY_GRADES = frozenset("ABCDEFG")
AMENITY_COLUMNS = (
    "is_furnished",
    "has_elevator",
    "has_balcony_terrace",
    "has_parking",
)

SEASONAL_POS_PATTERN = re.compile(
    r"\blocation\s+saisonni[eè]re\b|\bpar\s+nuit\b|\bnuit[eé]e?s?\b",
    flags=re.IGNORECASE,
)
SEASONAL_NEG_PATTERN = re.compile(
    r"\b(?:pas\s+de?|non)\s+location\s+saisonni[eè]re\b",
    flags=re.IGNORECASE,
)

PARKING_POS_PATTERN = re.compile(
    r"\b(?:avec\s+(?:un\s+|une\s+)?(?:place\s+de\s+)?(?:parking|garage|box)"
    r"|place\s+de\s+parking\s+(?:privative?|incluse?|reservee?)"
    r"|garage\s+privatif|parking\s+(?:prive|privatif|inclus|reserve)"
    r"|box\s+(?:ferme|privatif))\b"
)
PARKING_NEG_PATTERN = re.compile(
    r"\b(?:sans|aucun(?:e)?|pas\s+de|absence\s+de)"
    r"\s+(?:place\s+de\s+)?(?:parking|garage|box)\b"
)
PARKING_NEAR_PATTERN = re.compile(
    r"\b(?:parking|garage|box)\s+"
    r"(?:a\s+proximite|proche|public|dans\s+la\s+rue)\b"
)


def normalize_text(value: Any) -> str:
    """Lowercase and strip Unicode combining accents for keyword matching."""
    if pd.isna(value):
        return ""
    decomposed = unicodedata.normalize("NFKD", str(value).casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_yes_no(value: Any) -> str | pd._libs.missing.NAType:
    """Normalize scraped boolean/French strings to 'Oui', 'Non', or pd.NA."""
    cleaned = normalize_text(value).strip()
    return {
        "oui": "Oui",
        "non": "Non",
        "true": "Oui",
        "false": "Non",
        "1": "Oui",
        "0": "Non",
    }.get(cleaned, pd.NA)


def parking_from_description(value: Any) -> str | pd._libs.missing.NAType:
    """Infer private/included parking from description text without false positives."""
    text = normalize_text(value)
    if not text:
        return pd.NA

    # Ignore mentions of nearby or public street parking.
    text = PARKING_NEAR_PATTERN.sub("", text)

    negative = bool(PARKING_NEG_PATTERN.search(text))
    text_without_neg = PARKING_NEG_PATTERN.sub("", text)
    positive = bool(PARKING_POS_PATTERN.search(text_without_neg))

    if positive and negative:
        return pd.NA
    if negative:
        return "Non"
    if positive:
        return "Oui"
    return pd.NA


def filter_valid_listings(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Normalize postcodes, filter invalid rent/surface, and normalize DPE/GES/rooms.

    Preserves Cell 12 rules:
    - Extract 5-digit Marseille postcode matching `{postal_code_prefix}\\d{2}`
      (handles numeric float strings such as `"13006.0"`).
    - Keep rows within configured valid postcodes, rent bounds, and surface bounds.
    - Keep DPE/GES classes in A–G only; invalid labels become `pd.NA`.
    - Replace `rooms <= 0` or `rooms > max_rooms` with `np.nan` without guessing.
    - Compute `price_per_m2 = round(price_total_eur / surface_m2, 2)`.
    """
    result = df.copy()
    postcode_regex = rf"({re.escape(config.postal_code_prefix)}\d{{2}})"
    result["zipcode"] = (
        result["zipcode"].astype("string").str.extract(postcode_regex, expand=False)
    )

    valid_zipcodes = set(config.valid_zipcodes)
    valid_rows = (
        result["zipcode"].isin(valid_zipcodes)
        & result["price_total_eur"].between(config.min_rent_eur, config.max_rent_eur)
        & result["surface_m2"].between(config.min_surface_m2, config.max_surface_m2)
    )
    removed = int((~valid_rows).sum())
    logger.info("Removed %d rows outside postcode, rent, or surface bounds", removed)
    result = result.loc[valid_rows].copy()

    for col in ("dpe_class", "ges_class"):
        if col in result.columns:
            normalized_grade = result[col].astype("string").str.strip().str.upper()
            result[col] = normalized_grade.where(
                normalized_grade.isin(VALID_ENERGY_GRADES), pd.NA
            )

    if "rooms" in result.columns:
        invalid_rooms = result["rooms"].le(0) | result["rooms"].gt(config.max_rooms)
        result.loc[invalid_rooms, "rooms"] = np.nan

    result["price_per_m2"] = (result["price_total_eur"] / result["surface_m2"]).round(2)
    return result


def find_cross_source_candidates(
    df: pd.DataFrame, keys: tuple[str, ...] | list[str] | None = None
) -> pd.DataFrame:
    """Return rows sharing identical characteristics for manual review (no deletion)."""
    match_keys = list(keys or ("zipcode", "price_total_eur", "surface_m2", "rooms"))
    available_keys = [k for k in match_keys if k in df.columns]
    if not available_keys or df.empty:
        return df.iloc[0:0].copy()

    candidates = df.loc[df.duplicated(available_keys, keep=False)].copy()
    return candidates.sort_values(available_keys, kind="mergesort")


def deduplicate_listings(
    df: pd.DataFrame, config: Config
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deduplicate confirmed source URLs/IDs, keeping the most complete record.

    Tie-breaking is deterministic: among records with equal non-missing field counts,
    the record appearing earlier in `df` is retained. Cross-source candidate matches
    are returned separately for review without automatic removal.
    """
    if df.empty:
        return df.copy(), df.copy()

    ranked = df.copy()
    ranked["_known_count"] = ranked.notna().sum(axis=1)
    ranked["_orig_order"] = np.arange(len(ranked))
    ranked = ranked.sort_values(
        by=["_known_count", "_orig_order"],
        ascending=[False, True],
        kind="mergesort",
    ).drop(columns=["_known_count", "_orig_order"])

    has_url = ranked["url"].notna() & ranked["url"].astype(str).str.strip().ne("")
    url_duplicate = has_url & ranked.duplicated(["source_site", "url"], keep="first")

    has_id = ranked["listing_id"].notna() & ranked["listing_id"].astype(
        str
    ).str.strip().ne("")
    id_duplicate = has_id & ranked.duplicated(
        ["source_site", "listing_id"], keep="first"
    )

    confirmed_duplicates = url_duplicate | id_duplicate
    logger.info(
        "Removed %d confirmed duplicate URLs/IDs", int(confirmed_duplicates.sum())
    )
    deduped = ranked.loc[~confirmed_duplicates].copy()

    candidates = find_cross_source_candidates(deduped, config.cross_source_keys)
    logger.info(
        "Identified %d cross-source candidate rows (retained for review)",
        len(candidates),
    )
    return deduped, candidates


def filter_seasonal_and_price_outliers(
    df: pd.DataFrame, config: Config
) -> pd.DataFrame:
    """Exclude explicit seasonal rentals (on trusted text sources) and €/m² outliers.

    ParuVendu `raw_text` contains site-wide navigation text, so seasonal text
    filtering is applied only to `config.text_trusted_sources` (Bien'ici and PAP).
    """
    result = df.copy()
    if "price_per_m2" not in result.columns:
        result["price_per_m2"] = (
            result["price_total_eur"] / result["surface_m2"]
        ).round(2)

    text = result["raw_text"].fillna("").astype(str)
    is_seasonal = text.str.contains(SEASONAL_POS_PATTERN)
    is_negated = text.str.contains(SEASONAL_NEG_PATTERN)
    trusted_source = (
        result["source_site"]
        .astype(str)
        .str.casefold()
        .isin({s.casefold() for s in config.text_trusted_sources})
    )
    exclude_seasonal = is_seasonal & (~is_negated) & trusted_source

    in_price_m2_range = result["price_per_m2"].between(
        config.min_price_per_m2, config.max_price_per_m2
    )
    logger.info(
        "Excluding %d seasonal rentals and %d price_per_m2 outliers",
        int(exclude_seasonal.sum()),
        int((~in_price_m2_range).sum()),
    )
    return result.loc[(~exclude_seasonal) & in_price_m2_range].copy()


def clean_financial_and_room_inconsistencies(
    df: pd.DataFrame, config: Config
) -> pd.DataFrame:
    """Nullify inconsistent bedroom counts, charges, deposits, and agency fees.

    Rows are kept even when individual secondary fields fail sanity checks.
    Agency fee upper-bound filtering is skipped for PAP to match Cell 16.
    """
    result = df.copy()

    if "bedrooms" in result.columns:
        bad_bedrooms = result["bedrooms"].lt(0)
        if "rooms" in result.columns:
            bad_bedrooms = bad_bedrooms | (
                result["rooms"].notna() & result["bedrooms"].gt(result["rooms"])
            )
        result.loc[bad_bedrooms, "bedrooms"] = np.nan

    if "charges_eur" in result.columns:
        bad_charges = (
            result["charges_eur"].lt(0)
            | result["charges_eur"].gt(config.max_charges_eur)
            | result["charges_eur"].ge(
                config.max_charges_rent_ratio * result["price_total_eur"]
            )
        )
        result.loc[bad_charges, "charges_eur"] = np.nan

    if "depot_garantie_eur" in result.columns:
        bad_deposit = result["depot_garantie_eur"].lt(0) | result[
            "depot_garantie_eur"
        ].gt(config.max_deposit_rent_ratio * result["price_total_eur"])
        result.loc[bad_deposit, "depot_garantie_eur"] = np.nan

    if "honoraires_eur" in result.columns:
        bad_fees = result["honoraires_eur"].lt(0) | result["honoraires_eur"].gt(
            config.max_fees_per_m2 * result["surface_m2"]
        )
        non_pap = result["source_site"].astype(str).str.casefold().ne("pap")
        result.loc[bad_fees & non_pap, "honoraires_eur"] = np.nan

    return result


def normalize_amenities_and_infer_parking(
    df: pd.DataFrame, config: Config
) -> pd.DataFrame:
    """Standardize Yes/No/unknown amenities and infer missing parking on safe sources."""
    result = df.copy()

    for col in AMENITY_COLUMNS:
        if col in result.columns:
            # Keep all-missing amenity columns writable with Arrow-backed pandas.
            result[col] = result[col].apply(normalize_yes_no).astype("string")

    if "has_parking" in result.columns and "raw_text" in result.columns:
        safe_sites = (
            result["source_site"]
            .astype(str)
            .str.casefold()
            .isin({s.casefold() for s in config.text_trusted_sources})
        )
        inferred = result["raw_text"].apply(parking_from_description)
        fill_mask = result["has_parking"].isna() & safe_sites & inferred.notna()
        result.loc[fill_mask, "has_parking"] = inferred.loc[fill_mask]
        logger.info("Inferred missing parking values for %d rows", int(fill_mask.sum()))

    return result


def clean_listings(
    df: pd.DataFrame, config: Config | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full deterministic cleaning pipeline on integrated rental listings.

    Returns `(cleaned_df, cross_source_candidates_df)` without mutating `df`.
    """
    cfg = config or load_config()
    valid = filter_valid_listings(df, cfg)
    deduped, cross_source_candidates = deduplicate_listings(valid, cfg)
    filtered = filter_seasonal_and_price_outliers(deduped, cfg)
    consistent = clean_financial_and_room_inconsistencies(filtered, cfg)
    cleaned = normalize_amenities_and_infer_parking(consistent, cfg)
    return cleaned, cross_source_candidates
