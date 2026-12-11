"""Harmonize source DataFrames and integrate Marseille rental listings."""

import logging

import pandas as pd

from rentalmarketmarseille.config.integration_settings import (
    IntegrationSettings,
)

logger = logging.getLogger(__name__)


COMMON_COLUMNS = (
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
)

NUMERIC_COLUMNS = (
    "price_total_eur",
    "surface_m2",
    "rooms",
    "bedrooms",
    "charges_eur",
    "depot_garantie_eur",
    "honoraires_eur",
    "latitude",
    "longitude",
)

SOURCES = ("bienici", "pap", "paruvendu")

COLUMN_ALIASES = {
    "id": "listing_id",
    "dpe_energy_class": "dpe_class",
    "has_balcony": "has_balcony_terrace",
}

def standardize_columns(
    table: pd.DataFrame,
    site: str,
) -> pd.DataFrame:

    if site not in SOURCES:
        raise ValueError(f"Unknown source: {site}")

    if not table.columns.is_unique:
        raise ValueError(
            f"{site}: duplicate input column names"
        )

    missing = {
        "price_total_eur",
        "surface_m2",
    } - set(table.columns)

    if missing:
        raise ValueError(
            f"{site}: missing core columns {sorted(missing)}"
        )

    result = table.copy()

    # Check the existing source provenance.
    if "source_site" in result:

        labels = (
            result["source_site"]
            .astype("string")
            .str.strip()
            .str.casefold()
        )

        labels = (
            labels.str.replace("’", "'", regex=False)
            .str.replace("'", "", regex=False)
        )

        if (
            labels.notna()
            & labels.ne("")
            & labels.ne(site)
        ).any():
            raise ValueError(
                f"{site}: conflicting source_site values"
            )

    # Harmonize current and historical column names.
    for old, new in COLUMN_ALIASES.items():

        if old not in result:
            continue

        if new not in result:
            result = result.rename(
                columns={old: new}
            )
            continue

        left = result[new].astype("string")
        right = result[old].astype("string")

        if (
            left.notna()
            & right.notna()
            & left.ne(right)
        ).any():
            raise ValueError(
                f"{site}: conflicting values in {old} and {new}"
            )

        result[new] = left.combine_first(right)
        result = result.drop(columns=old)

    # Align columns and preserve missing information.
    result = result.reindex(
        columns=COMMON_COLUMNS
    ).copy()

    result["source_site"] = site

    # Normalize column types.
    for column in COMMON_COLUMNS:

        if column in NUMERIC_COLUMNS:

            numeric = pd.to_numeric(
                result[column],
                errors="coerce",
            )

            invalid = (
                result[column].notna()
                & numeric.isna()
            )

            if invalid.any():
                logger.warning(
                    "%s: %d invalid values in %s",
                    site,
                    invalid.sum(),
                    column,
                )

            result[column] = numeric.astype(
                "float64"
            )

        else:
            result[column] = result[column].astype(
                "string"
            )

    return result


def exclude_commercial(
    table: pd.DataFrame,
    settings: IntegrationSettings,
) -> pd.DataFrame:

    categories = {
        value.strip().casefold()
        for value in settings.commercial_types
    }

    category = (
        table["property_type"]
        .fillna("")
        .str.strip()
        .str.casefold()
    )

    title = (
        table["title"]
        .fillna("")
        .str.strip()
        .str.casefold()
    )

    unwanted = (
        category.isin(categories)
        | title.str.contains(
            settings.commercial_title_pattern,
            regex=True,
            na=False,
        )
    )

    logger.info(
        "Excluded %d non-residential listings",
        int(unwanted.sum()),
    )

    return table.loc[~unwanted].copy()


def correct_pap_charges(
    table: pd.DataFrame,
    settings: IntegrationSettings,
) -> pd.DataFrame:

    result = table.copy()

    charges = result["charges_eur"]
    rent = result["price_total_eur"]

    suspect = (
        result["source_site"].eq("pap")
        & (
            charges.lt(0)
            | charges.gt(
                settings.max_charges_eur
            )
            | charges.ge(
                settings.max_charges_rent_ratio * rent
            )
        )
    )

    result.loc[
        suspect, "charges_eur"
    ] = float("nan")

    logger.info(
        "Marked %d PAP charge values as missing",
        int(suspect.sum()),
    )

    return result

def integrate_sources(
    bienici_df: pd.DataFrame,
    pap_df: pd.DataFrame,
    paruvendu_df: pd.DataFrame,
    settings: IntegrationSettings,
) -> pd.DataFrame:

    frames = []

    for site, table in zip(
        SOURCES,
        (bienici_df, pap_df, paruvendu_df),
        strict=True,
    ):

        standardized = standardize_columns(
            table,
            site,
        )

        selected = exclude_commercial(
            standardized,
            settings,
        )

        if site == "pap":
            selected = correct_pap_charges(
                selected,
                settings,
            )

        logger.info(
            "%s: %d input rows, %d integrated",
            site,
            len(table),
            len(selected),
        )

        frames.append(selected)

    integrated = pd.concat(
        frames,
        ignore_index=True,
    )

    logger.info(
        "Integration completed: %d rows",
        len(integrated),
    )

    return integrated

