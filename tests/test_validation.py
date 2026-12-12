"""Tests for the final analysis-ready dataset publication gate (#12)."""

import pandas as pd
import pytest

from rentalmarketmarseille.cleaning import clean_listings
from rentalmarketmarseille.features import build_enrichment_features
from rentalmarketmarseille.imputation import impute_missing_charges
from rentalmarketmarseille.integration import IntegrationSettings, integrate_sources
from rentalmarketmarseille.validation import (
    CROSS_SOURCE_DUPLICATE_POLICY,
    DatasetValidationError,
    validate_analysis_ready,
)


def _valid_analysis_ready_df() -> pd.DataFrame:
    """Build two realistic analysis-ready rows via the actual modular pipeline."""
    bienici = pd.DataFrame(
        [
            {
                "source_site": "Bienici",
                "id": "bi-501",
                "url": "https://www.bienici.com/annonce/bi-501",
                "title": "Appartement T2 rénové",
                "property_type": "flat",
                "price_total_eur": 900.0,
                "charges_eur": 80.0,
                "depot_garantie_eur": 820.0,
                "honoraires_eur": 540.0,
                "surface_m2": 45.0,
                "rooms": 2.0,
                "bedrooms": 1.0,
                "zipcode": "13006",
                "dpe_class": "C",
                "ges_class": "B",
                "is_furnished": "Non",
                "has_elevator": "Oui",
                "has_balcony_terrace": "Oui",
                "has_parking": "Non",
                "latitude": 43.286,
                "longitude": 5.382,
                "raw_text": "Bel appartement rénové avec balcon.",
            }
        ]
    )
    pap = pd.DataFrame(
        [
            {
                "source_site": "PAP",
                "url": "https://www.pap.fr/annonces/pap-901",
                "title": "Location studio Marseille 1er",
                "property_type": "studio",
                "price_total_eur": 600.0,
                "surface_m2": 25.0,
                "rooms": 1.0,
                "bedrooms": 0.0,
                "zipcode": "13001",
                "charges_eur": None,
                "depot_garantie_eur": None,
                "honoraires_eur": None,
                "dpe_class": None,
                "ges_class": None,
                "is_furnished": None,
                "has_elevator": None,
                "has_balcony_terrace": None,
                "raw_text": "Studio proche Vieux-Port.",
            }
        ]
    )
    paruvendu = pd.DataFrame(
        columns=["source_site", "url", "price_total_eur", "surface_m2"]
    )
    integrated = integrate_sources(
        bienici,
        pap,
        paruvendu,
        IntegrationSettings(
            commercial_types=("bureau", "commerce", "local", "garage", "parking"),
            commercial_title_pattern=r"^(?:bureaux?|commerces?|local|garage|parking)\b",
            max_charges_eur=400.0,
            max_charges_rent_ratio=0.45,
        ),
    )
    cleaned, _ = clean_listings(integrated)
    imputed = impute_missing_charges(cleaned)
    return build_enrichment_features(imputed)


def test_accepts_valid_pipeline_output_with_optional_unknowns() -> None:
    df = _valid_analysis_ready_df()
    validated = validate_analysis_ready(df)
    assert len(validated) == 2
    assert "cross-source candidate duplicates" in CROSS_SOURCE_DUPLICATE_POLICY.lower()


def test_catches_real_poc_issue_missing_imputation_provenance_and_valid_gps_flag() -> (
    None
):
    # Real PoC dataset (marseille_analysis_ready.csv) omitted charges_eur_source
    # and has_valid_gps, preventing downstream KPI consumers from distinguishing
    # observed vs. imputed charges or valid Marseille bounding-box coordinates.
    df = _valid_analysis_ready_df().drop(
        columns=["charges_eur_source", "has_valid_gps"]
    )
    with pytest.raises(DatasetValidationError, match="missing required columns"):
        validate_analysis_ready(df)


def test_allows_cross_source_candidates_while_rejecting_within_source_duplicates() -> (
    None
):
    # Same apartment listed on two different portals (Bienici + PAP) is allowed:
    df = _valid_analysis_ready_df()
    df.loc[1, ["zipcode", "price_total_eur", "surface_m2", "rooms"]] = [
        "13006",
        900.0,
        45.0,
        2.0,
    ]
    df.loc[1, ["arrondissement", "urban_zone", "price_per_m2", "surface_per_room"]] = [
        6,
        "2. Sud et Est (6e, 9e, 12e)",
        20.0,
        22.5,
    ]
    assert len(validate_analysis_ready(df)) == 2

    # Duplicate (source_site, listing_id) within the same source is rejected:
    dup_id = df.copy()
    dup_id.loc[1, ["source_site", "listing_id"]] = ["Bienici", "bi-501"]
    with pytest.raises(
        DatasetValidationError, match="duplicate \\(source_site, listing_id\\)"
    ):
        validate_analysis_ready(dup_id)

    # Duplicate (source_site, url) within the same source is rejected:
    dup_url = df.copy()
    dup_url.loc[1, ["source_site", "listing_id", "url"]] = [
        "Bienici",
        "bi-999",
        "https://www.bienici.com/annonce/bi-501",
    ]
    with pytest.raises(
        DatasetValidationError, match="duplicate \\(source_site, url\\)"
    ):
        validate_analysis_ready(dup_url)


def test_rejects_invalid_marseille_postcode_and_missing_identity() -> None:
    bad_zip = _valid_analysis_ready_df()
    bad_zip.loc[0, "zipcode"] = "13000"
    with pytest.raises(DatasetValidationError, match="zipcode"):
        validate_analysis_ready(bad_zip)

    no_identity = _valid_analysis_ready_df()
    no_identity.loc[1, ["listing_id", "url"]] = [None, ""]
    with pytest.raises(DatasetValidationError, match="source-scoped listing_id or url"):
        validate_analysis_ready(no_identity)


def test_rejects_price_per_m2_mismatch_and_excessive_charges() -> None:
    bad_ppm2 = _valid_analysis_ready_df()
    bad_ppm2.loc[0, "price_per_m2"] = 35.0
    with pytest.raises(DatasetValidationError, match="price_per_m2"):
        validate_analysis_ready(bad_ppm2)

    bad_charges = _valid_analysis_ready_df()
    bad_charges.loc[0, "charges_eur"] = 450.0
    bad_charges.loc[0, "net_rent_eur"] = 450.0
    with pytest.raises(DatasetValidationError, match="charges_eur"):
        validate_analysis_ready(bad_charges)


def test_rejects_inconsistent_imputation_flag_and_amenity_score() -> None:
    bad_imputation = _valid_analysis_ready_df()
    bad_imputation.loc[1, "charges_eur_estimated"] = True
    bad_imputation.loc[1, "charges_eur_source"] = "missing"
    with pytest.raises(DatasetValidationError, match="charges_eur_estimated"):
        validate_analysis_ready(bad_imputation)

    bad_amenity_zero = _valid_analysis_ready_df()
    bad_amenity_zero.loc[1, "amenities_known_count"] = 0
    bad_amenity_zero.loc[1, "amenity_score"] = 0.0
    with pytest.raises(DatasetValidationError, match="amenity_score"):
        validate_analysis_ready(bad_amenity_zero)

    bad_amenity_overflow = _valid_analysis_ready_df()
    bad_amenity_overflow.loc[0, "amenities_known_count"] = 2
    bad_amenity_overflow.loc[0, "amenity_score"] = 4.0
    with pytest.raises(DatasetValidationError, match="amenity_score"):
        validate_analysis_ready(bad_amenity_overflow)


def test_rejects_empty_final_dataset() -> None:
    empty_df = _valid_analysis_ready_df().iloc[0:0]
    with pytest.raises(DatasetValidationError, match="empty"):
        validate_analysis_ready(empty_df)
