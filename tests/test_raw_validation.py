"""Offline acceptance and rejection tests for raw source Pandera schemas (#11)."""

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from rentalmarketmarseille.raw_validation import (
    BIENICI_REQUIRED_COLUMNS,
    PAP_REQUIRED_COLUMNS,
    PARUVENDU_REQUIRED_COLUMNS,
    RawValidationError,
    validate_raw_batch,
    validate_raw_source,
)
from rentalmarketmarseille.snapshots import SourceMetadata


def _bienici_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "source_site": "Bienici",
        "id": "bi-1001",
        "url": "https://www.bienici.com/annonce/location/marseille/appartement/bi-1001",
        "title": "Appartement T2 lumineux",
        "property_type": "flat",
        "price_total_eur": 850.0,
        "charges_eur": 70.0,
        "depot_garantie_eur": 780.0,
        "honoraires_eur": 520.0,
        "surface_m2": 42.0,
        "rooms": 2.0,
        "bedrooms": 1.0,
        "bathrooms": 1.0,
        "floor": 3.0,
        "city": "Marseille",
        "zipcode": "13006",
        "district": "Castellane",
        "latitude": 43.2855,
        "longitude": 5.3832,
        "dpe_class": "C",
        "ges_class": "B",
        "heating": "Individuel électrique",
        "is_furnished": "Non",
        "has_elevator": "Oui",
        "has_balcony_terrace": None,
        "has_cellar": None,
        "has_parking": "Non",
        "raw_text": "Bel appartement proche métro Castellane.",
    }
    row.update(overrides)
    return row


def _pap_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "source_site": "PAP",
        "url": "https://www.pap.fr/annonces/appartement-marseille-8e-r4001",
        "title": "Location appartement 3 pièces Marseille 8e",
        "property_type": "appartement",
        "price_total_eur": 1150.0,
        "surface_m2": 64.0,
        "rooms": 3.0,
        "bedrooms": 2.0,
        "zipcode": "13008",
        "charges_eur": 95.0,
        "depot_garantie_eur": 1055.0,
        "dpe_class": "D",
        "ges_class": "C",
        "is_furnished": "Non",
        "has_elevator": "Oui",
        "has_balcony_terrace": "Oui",
        "raw_text": "Appartement traversant avec balcon.",
        "honoraires_eur": 0.0,
    }
    row.update(overrides)
    return row


def _paruvendu_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "price_total_eur": 720.0,
        "charges_eur": 50.0,
        "depot_garantie_eur": 670.0,
        "honoraires_eur": 410.0,
        "surface_m2": 32.0,
        "rooms": 1.0,
        "bedrooms": 0.0,
        "zipcode": "13001",
        "dpe_class": "E",
        "ges_class": "D",
        "dpe_consumption_kwh_m2_an": 265.0,
        "ges_emissions_kg_co2_m2_an": 38.0,
        "is_furnished": "Oui",
        "has_elevator": None,
        "has_balcony_terrace": None,
        "heating": None,
        "floor": "2",
        "exposure": None,
        "source_site": "ParuVendu",
        "url": "https://www.paruvendu.fr/immobilier/location/studio-marseille/120001/",
        "property_type": "Studio",
        "raw_text": "Studio meublé Vieux-Port.",
    }
    row.update(overrides)
    return row


def _metadata_for(
    source: str, row_count: int, status: str = "success"
) -> SourceMetadata:
    now = datetime(2026, 12, 10, 8, 0, tzinfo=UTC)
    return SourceMetadata(
        source=source,  # type: ignore[arg-type]
        mode="frozen",
        status=status,
        row_count=row_count,
        acquired_on=date(2026, 12, 10),
        acquisition_started_at=now,
        acquisition_finished_at=now,
        fingerprint="a" * 64,
        snapshot_id=f"snap-{source}-001",
        run_id="run-20261210",
        snapshot_path=Path(f"data/raw/run-20261210/{source}.csv"),
    )


def test_accepts_valid_raw_frames_and_frozen_pap_extra_column() -> None:
    bi_df = pd.DataFrame([_bienici_row()], columns=BIENICI_REQUIRED_COLUMNS)
    pap_df = pd.DataFrame([_pap_row(price_per_m2=17.97)])
    pv_df = pd.DataFrame([_paruvendu_row()], columns=PARUVENDU_REQUIRED_COLUMNS)

    validated = validate_raw_batch(
        {"bienici": bi_df, "pap": pap_df, "paruvendu": pv_df},
        metadata={
            "bienici": _metadata_for("bienici", 1),
            "pap": _metadata_for("pap", 1),
            "paruvendu": _metadata_for("paruvendu", 1),
        },
    )

    assert len(validated["bienici"]) == 1
    assert len(validated["pap"]) == 1
    assert len(validated["paruvendu"]) == 1


def test_allows_legitimate_missing_optionals_and_repairable_dirty_values() -> None:
    # Missing optional fees/amenities/zipcode or repairable dirty values (e.g.
    # city-level postcode 13000, charges > 400, lowercase dpe) are repaired later
    # by integration and cleaning, so raw validation must accept them.
    bi_dirty = pd.DataFrame(
        [
            _bienici_row(
                url=None,
                zipcode="13000",
                charges_eur=650.0,
                depot_garantie_eur=None,
                honoraires_eur=None,
                dpe_class="c",
                is_furnished=None,
                has_elevator=None,
                has_balcony_terrace=None,
                has_cellar=None,
                has_parking=None,
            )
        ]
    )
    out = validate_raw_source("bienici", bi_dirty)
    assert len(out) == 1


@pytest.mark.parametrize(
    ("source", "df"),
    [
        ("bienici", pd.DataFrame(columns=BIENICI_REQUIRED_COLUMNS)),
        ("pap", pd.DataFrame(columns=PAP_REQUIRED_COLUMNS)),
        ("paruvendu", pd.DataFrame(columns=PARUVENDU_REQUIRED_COLUMNS)),
    ],
)
def test_rejects_empty_raw_batches(source: str, df: pd.DataFrame) -> None:
    with pytest.raises(RawValidationError, match="empty"):
        validate_raw_source(source, df)


def test_rejects_missing_required_columns_on_schema_change() -> None:
    pap_df = pd.DataFrame([_pap_row()]).drop(columns=["price_total_eur", "zipcode"])
    with pytest.raises(
        RawValidationError, match="missing required columns"
    ) as exc_info:
        validate_raw_source("pap", pap_df)
    assert exc_info.value.source == "pap"


def test_rejects_wrong_source_site_and_invalid_numeric_values() -> None:
    wrong_site = pd.DataFrame([_bienici_row(source_site="PAP")])
    with pytest.raises(RawValidationError, match="source_site"):
        validate_raw_source("bienici", wrong_site)

    bad_price = pd.DataFrame([_paruvendu_row(price_total_eur=-150.0, surface_m2=0.0)])
    with pytest.raises(RawValidationError, match="strictly positive"):
        validate_raw_source("paruvendu", bad_price)

    non_numeric_surface = pd.DataFrame([_pap_row(surface_m2="not-a-number")])
    with pytest.raises(RawValidationError, match="Raw schema validation failed"):
        validate_raw_source("pap", non_numeric_surface)


def test_rejects_blank_required_url_or_title_in_pap_and_paruvendu() -> None:
    blank_pap_url = pd.DataFrame([_pap_row(url="   ")])
    with pytest.raises(RawValidationError, match="required text field"):
        validate_raw_source("pap", blank_pap_url)

    missing_pv_url = pd.DataFrame([_paruvendu_row(url=None)])
    with pytest.raises(RawValidationError, match="nullable"):
        validate_raw_source("paruvendu", missing_pv_url)


def test_rejects_provenance_mismatch_and_incomplete_batch() -> None:
    bi_df = pd.DataFrame([_bienici_row()])
    with pytest.raises(RawValidationError, match="row_count"):
        validate_raw_source("bienici", bi_df, metadata=_metadata_for("bienici", 5))

    with pytest.raises(RawValidationError, match="status"):
        validate_raw_source(
            "bienici", bi_df, metadata=_metadata_for("bienici", 1, status="failed")
        )

    with pytest.raises(RawValidationError, match="missing sources"):
        validate_raw_batch({"bienici": bi_df})
