"""Offline integration tests with small representative source records."""

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from rentalmarketmarseille.config.integration_settings import (
    IntegrationSettings,
    load_integration_config,
)
from rentalmarketmarseille.integration import (
    COMMON_COLUMNS,
    correct_pap_charges,
    exclude_commercial,
    integrate_sources,
    standardize_columns,
)


@pytest.fixture
def settings():
    return load_integration_config()


def test_standardize_columns():
    raw = pd.DataFrame(
        {
            "id": ["001", "9007199254740993"],
            "source_site": ["Bienici", "Bienici"],
            "price_total_eur": ["650", "invalid"],
            "surface_m2": ["25", "30"],
            "zipcode": ["13008", "13006"],
            "dpe_energy_class": ["D", None],
            "has_balcony": ["Oui", None],
        }
    )
    before = raw.copy(deep=True)
    result = standardize_columns(raw, "bienici")
    assert tuple(result.columns) == COMMON_COLUMNS
    assert result["listing_id"].tolist() == ["001", "9007199254740993"]
    assert result.loc[0, "price_total_eur"] == 650.0
    assert pd.isna(result.loc[1, "price_total_eur"])
    assert result.loc[0, "zipcode"] == "13008"
    assert result.loc[0, "dpe_class"] == "D"
    assert result.loc[0, "has_balcony_terrace"] == "Oui"
    assert result["latitude"].isna().all()
    assert_frame_equal(raw, before)


def test_alias_conflict_and_provenance():
    raw = pd.DataFrame(
        {"id": ["A"], "listing_id": ["B"], "price_total_eur": [600], "surface_m2": [25]}
    )
    with pytest.raises(ValueError, match="conflicting values"):
        standardize_columns(raw, "bienici")
    with pytest.raises(ValueError, match="conflicting source_site"):
        standardize_columns(raw.assign(source_site="PAP"), "bienici")


def test_exclude_commercial(settings):
    raw = pd.DataFrame(
        {
            "title": [
                "Appartement avec bureau",
                "Location bureau Marseille",
                "Maison avec garage",
                None,
            ],
            "property_type": ["appartement", None, "maison", "parking"],
            "price_total_eur": [600, 700, 800, 900],
            "surface_m2": [25, 30, 40, 35],
        }
    )
    frame = standardize_columns(raw, "bienici")
    result = exclude_commercial(frame, settings)
    assert result["title"].tolist() == ["Appartement avec bureau", "Maison avec garage"]
    assert len(frame) == 4


def test_pap_charge_boundaries(settings):
    raw = pd.DataFrame(
        {
            "price_total_eur": [1000, 1000, 1000, 500, 500, 500],
            "surface_m2": [25] * 6,
            "charges_eur": [400, 401, -1, 225, 224, None],
        }
    )
    frame = standardize_columns(raw, "pap")
    result = correct_pap_charges(frame, settings)
    assert result["charges_eur"].isna().tolist() == [
        False,
        True,
        True,
        True,
        False,
        True,
    ]
    assert result.loc[0, "charges_eur"] == 400
    assert frame.loc[1, "charges_eur"] == 401


def test_integrate_sources(settings):
    bi = pd.DataFrame(
        {
            "id": ["A"],
            "price_total_eur": [650],
            "surface_m2": [25],
            "source_site": ["Bienici"],
            "charges_eur": [500],
        }
    )
    pap = pd.DataFrame(
        {
            "price_total_eur": [700],
            "surface_m2": [30],
            "source_site": ["PAP"],
            "charges_eur": [700],
        }
    )
    pv = pd.DataFrame(
        {
            "price_total_eur": [800],
            "surface_m2": [40],
            "source_site": ["ParuVendu"],
            "is_furnished": ["Oui"],
        }
    )
    originals = [frame.copy(deep=True) for frame in (bi, pap, pv)]
    result = integrate_sources(bi, pap, pv, settings)
    assert tuple(result.columns) == COMMON_COLUMNS
    assert result["source_site"].tolist() == ["bienici", "pap", "paruvendu"]
    assert result.loc[0, "charges_eur"] == 500
    assert pd.isna(result.loc[1, "charges_eur"])
    # Verify that integration does not mutate input DataFrames.
    for original, current in zip(originals, (bi, pap, pv), strict=True):
        pd.testing.assert_frame_equal(original, current)


def test_invalid_config():
    with pytest.raises(ValueError, match="Invalid commercial_title_pattern"):
        IntegrationSettings(("bureau",), "(", 400, 0.45)
    with pytest.raises(ValueError, match="max_charges_rent_ratio"):
        IntegrationSettings(("bureau",), "^bureau", 400, 2)


def test_config_independent_of_cwd(tmp_path, monkeypatch):
    expected = load_integration_config()
    monkeypatch.chdir(tmp_path)
    assert load_integration_config() == expected


def test_merge_compatible_aliases():
    raw = pd.DataFrame(
        {
            "id": ["001", "002"],
            "listing_id": [None, "002"],
            "price_total_eur": [600, 700],
            "surface_m2": [25, 30],
        }
    )
    assert standardize_columns(raw, "bienici")["listing_id"].tolist() == ["001", "002"]


def test_missing_core_columns():
    with pytest.raises(ValueError, match="missing core columns"):
        standardize_columns(pd.DataFrame({"title": ["Appartement"]}), "pap")


def test_preserve_urls(settings):
    """Existing URLs must survive integration; missing URLs must stay missing."""
    bi = pd.DataFrame(
        {
            "id": ["BI01", "BI02"],
            "url": ["https://example.com/bi01", None],
            "price_total_eur": [650, 700],
            "surface_m2": [25, 30],
        }
    )
    pap = pd.DataFrame(
        {
            "url": ["https://example.com/pap01"],
            "price_total_eur": [750],
            "surface_m2": [35],
        }
    )
    pv = pd.DataFrame(
        {
            "url": ["https://example.com/pv01"],
            "price_total_eur": [800],
            "surface_m2": [40],
        }
    )

    result = integrate_sources(bi, pap, pv, settings)

    assert result.loc[0, "url"] == bi.loc[0, "url"]
    assert pd.isna(result.loc[1, "url"])
    assert result.loc[2, "url"] == pap.loc[0, "url"]
    assert result.loc[3, "url"] == pv.loc[0, "url"]
