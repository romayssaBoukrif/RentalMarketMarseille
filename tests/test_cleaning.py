import numpy as np
import pandas as pd
import pytest

from rentalmarketmarseille.cleaning import (
    clean_financial_and_room_inconsistencies,
    clean_listings,
    deduplicate_listings,
    filter_seasonal_and_price_outliers,
    filter_valid_listings,
    normalize_amenities_and_infer_parking,
    normalize_yes_no,
    parking_from_description,
)
from rentalmarketmarseille.config import load_config


@pytest.fixture
def default_config():
    return load_config()


def _base_row(**overrides) -> dict:
    row = {
        "source_site": "bienici",
        "listing_id": "id-1",
        "url": "https://example.com/ad/1",
        "title": "Appartement T3 lumineux",
        "property_type": "flat",
        "price_total_eur": 1000.0,
        "surface_m2": 50.0,
        "rooms": 3.0,
        "bedrooms": 2.0,
        "zipcode": "13006",
        "charges_eur": 80.0,
        "depot_garantie_eur": 920.0,
        "honoraires_eur": 600.0,
        "dpe_class": "c",
        "ges_class": "Invalid",
        "is_furnished": "Oui",
        "has_elevator": "non",
        "has_balcony_terrace": None,
        "has_parking": None,
        "latitude": 43.29,
        "longitude": 5.38,
        "raw_text": "Bel appartement T3 calme.",
    }
    row.update(overrides)
    return row


def test_filter_valid_listings_postcodes_bounds_energy_and_rooms(default_config):
    df = pd.DataFrame(
        [
            _base_row(zipcode="13006.0", dpe_class=" b ", ges_class="X", rooms=3.0),
            _base_row(
                listing_id="id-2", url="u2", zipcode="13017"
            ),  # invalid arrondissement
            _base_row(listing_id="id-3", url="u3", zipcode="13100"),  # Aubagne
            _base_row(
                listing_id="id-4", url="u4", price_total_eur=200.0
            ),  # rent too low
            _base_row(listing_id="id-5", url="u5", surface_m2=8.0),  # surface < 9 m2
            _base_row(
                listing_id="id-6", url="u6", rooms=0.0, surface_m2=40.0
            ),  # invalid rooms -> NaN
            _base_row(
                listing_id="id-7", url="u7", rooms=25.0, surface_m2=100.0
            ),  # rooms > 20 -> NaN
        ]
    )
    snapshot = df.copy(deep=True)

    out = filter_valid_listings(df, default_config)

    pd.testing.assert_frame_equal(df, snapshot)
    assert list(out["listing_id"]) == ["id-1", "id-6", "id-7"]
    assert out.iloc[0]["zipcode"] == "13006"
    assert out.iloc[0]["dpe_class"] == "B"
    assert pd.isna(out.iloc[0]["ges_class"])
    assert out.iloc[0]["price_per_m2"] == 20.0
    assert pd.isna(out.iloc[1]["rooms"])
    assert pd.isna(out.iloc[2]["rooms"])


def test_deduplicate_listings_keeps_most_complete_and_ties_deterministically(
    default_config,
):
    df = pd.DataFrame(
        [
            # Same URL in bienici: second row has more non-missing fields -> keep second
            _base_row(
                listing_id="dup-a",
                url="https://example.com/same",
                charges_eur=np.nan,
                depot_garantie_eur=np.nan,
            ),
            _base_row(
                listing_id="dup-b",
                url="https://example.com/same",
                charges_eur=90.0,
                depot_garantie_eur=910.0,
            ),
            # Tie on completeness for same listing_id in pap -> keep earlier row ("first-title")
            _base_row(
                source_site="pap",
                listing_id="pap-99",
                url="https://pap.fr/1",
                price_total_eur=1350.0,
                title="first-title",
            ),
            _base_row(
                source_site="pap",
                listing_id="pap-99",
                url="https://pap.fr/2",
                price_total_eur=1350.0,
                title="second-title",
            ),
            # Cross-source candidate matching (zipcode, price_total_eur, surface_m2, rooms) with bienici row
            _base_row(
                source_site="paruvendu",
                listing_id="pv-55",
                url="https://paruvendu.fr/55",
                charges_eur=90.0,
                depot_garantie_eur=910.0,
            ),
        ]
    )

    deduped, candidates = deduplicate_listings(df, default_config)

    assert len(deduped) == 3
    assert "dup-b" in set(deduped["listing_id"])
    assert "dup-a" not in set(deduped["listing_id"])
    pap_row = deduped.loc[deduped["listing_id"] == "pap-99"].iloc[0]
    assert pap_row["title"] == "first-title"

    # Cross-source candidate is NOT deleted, only reported
    assert "pv-55" in set(deduped["listing_id"])
    assert set(candidates["source_site"]) == {"bienici", "paruvendu"}
    assert len(candidates) == 2


def test_filter_seasonal_and_price_outliers(default_config):
    df = pd.DataFrame(
        [
            _base_row(
                listing_id="ok", price_per_m2=20.0, raw_text="Bail classique 1 an."
            ),
            _base_row(
                listing_id="negated-seasonal",
                price_per_m2=20.0,
                raw_text="Bail habitation, pas de location saisonnière.",
            ),
            _base_row(
                listing_id="seasonal-bienici",
                source_site="bienici",
                price_per_m2=25.0,
                raw_text="Superbe studio en location saisonnière à la semaine.",
            ),
            _base_row(
                listing_id="paruvendu-menu-noise",
                source_site="paruvendu",
                price_per_m2=22.0,
                raw_text="Vacances Location saisonnière Espagne ... Appartement T3 Marseille",
            ),
            _base_row(listing_id="too-cheap", price_per_m2=7.5),
            _base_row(listing_id="too-expensive", price_per_m2=46.0),
        ]
    )

    out = filter_seasonal_and_price_outliers(df, default_config)
    assert list(out["listing_id"]) == [
        "ok",
        "negated-seasonal",
        "paruvendu-menu-noise",
    ]


def test_clean_financial_and_room_inconsistencies(default_config):
    df = pd.DataFrame(
        [
            # Valid row
            _base_row(
                listing_id="valid",
                price_total_eur=1000.0,
                surface_m2=50.0,
                rooms=3.0,
                bedrooms=2.0,
                charges_eur=100.0,
                depot_garantie_eur=1800.0,
                honoraires_eur=650.0,
            ),
            # Invalid bedrooms (> rooms), charges (>= 45% rent), deposit (> 2.2x rent), fees (> 20*surface)
            _base_row(
                listing_id="bad-bienici",
                source_site="bienici",
                price_total_eur=1000.0,
                surface_m2=50.0,
                rooms=2.0,
                bedrooms=4.0,
                charges_eur=500.0,
                depot_garantie_eur=2500.0,
                honoraires_eur=1500.0,
            ),
            # PAP fees above 20*surface are preserved per Cell 16 rule
            _base_row(
                listing_id="pap-fees-kept",
                source_site="pap",
                price_total_eur=1000.0,
                surface_m2=50.0,
                rooms=2.0,
                bedrooms=-1.0,
                charges_eur=-10.0,
                depot_garantie_eur=-5.0,
                honoraires_eur=1500.0,
            ),
        ]
    )

    out = clean_financial_and_room_inconsistencies(df, default_config)

    assert len(out) == 3
    assert out.iloc[0]["bedrooms"] == 2.0
    assert out.iloc[0]["charges_eur"] == 100.0
    assert out.iloc[0]["depot_garantie_eur"] == 1800.0
    assert out.iloc[0]["honoraires_eur"] == 650.0

    assert pd.isna(out.iloc[1]["bedrooms"])
    assert pd.isna(out.iloc[1]["charges_eur"])
    assert pd.isna(out.iloc[1]["depot_garantie_eur"])
    assert pd.isna(out.iloc[1]["honoraires_eur"])

    assert pd.isna(out.iloc[2]["bedrooms"])
    assert pd.isna(out.iloc[2]["charges_eur"])
    assert pd.isna(out.iloc[2]["depot_garantie_eur"])
    assert out.iloc[2]["honoraires_eur"] == 1500.0


def test_normalize_amenities_and_parking_inference(default_config):
    assert normalize_yes_no("OUI") == "Oui"
    assert normalize_yes_no("false") == "Non"
    assert pd.isna(normalize_yes_no("peut-être"))
    assert pd.isna(normalize_yes_no(None))

    assert (
        parking_from_description("Appartement avec une place de parking privative")
        == "Oui"
    )
    assert parking_from_description("Sans parking ni garage") == "Non"
    assert pd.isna(parking_from_description("Parking public à proximité immédiate"))
    assert pd.isna(parking_from_description("Garage privatif ou sans parking"))

    df = pd.DataFrame(
        [
            _base_row(
                listing_id="infer-yes",
                source_site="bienici",
                is_furnished="true",
                has_elevator="0",
                has_balcony_terrace="unknown",
                has_parking=None,
                raw_text="T3 lumineux avec garage privatif en sous-sol.",
            ),
            _base_row(
                listing_id="nearby-ignored",
                source_site="pap",
                has_parking=None,
                raw_text="Nombreux parkings dans la rue et parking proche.",
            ),
            _base_row(
                listing_id="paruvendu-not-inferred",
                source_site="paruvendu",
                has_parking=None,
                raw_text="Parking Garage ... avec place de parking privative",
            ),
            _base_row(
                listing_id="explicit-preserved",
                source_site="bienici",
                has_parking="Non",
                raw_text="Avec place de parking privative",
            ),
        ]
    )

    out = normalize_amenities_and_infer_parking(df, default_config)

    assert out.iloc[0]["is_furnished"] == "Oui"
    assert out.iloc[0]["has_elevator"] == "Non"
    assert pd.isna(out.iloc[0]["has_balcony_terrace"])
    assert out.iloc[0]["has_parking"] == "Oui"
    assert pd.isna(out.iloc[1]["has_parking"])
    assert pd.isna(out.iloc[2]["has_parking"])
    assert out.iloc[3]["has_parking"] == "Non"


def test_clean_listings_end_to_end_immutability_and_missing_values(default_config):
    raw = pd.DataFrame(
        [
            _base_row(
                listing_id="keep-1",
                zipcode="13008",
                price_total_eur=1200.0,
                surface_m2=60.0,
                rooms=3.0,
                bedrooms=2.0,
                charges_eur=110.0,
                depot_garantie_eur=1090.0,
                honoraires_eur=700.0,
                dpe_class="d",
                ges_class="e",
                is_furnished="Oui",
                has_elevator="Non",
                has_balcony_terrace=np.nan,
                has_parking=np.nan,
                raw_text="T3 avec place de parking incluse.",
            ),
            _base_row(
                listing_id="drop-bad-postcode",
                zipcode="75001",
            ),
        ]
    )
    original = raw.copy(deep=True)

    cleaned, candidates = clean_listings(raw, default_config)

    pd.testing.assert_frame_equal(raw, original)
    assert len(cleaned) == 1
    assert len(candidates) == 0
    row = cleaned.iloc[0]
    assert row["listing_id"] == "keep-1"
    assert row["price_per_m2"] == 20.0
    assert row["dpe_class"] == "D"
    assert row["ges_class"] == "E"
    assert row["has_parking"] == "Oui"
