import json
import time
import tomllib
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from rentalmarketmarseille.config import (
    BieniciSettings,
    Config,
    load_bienici_config,
    load_config,
)
from rentalmarketmarseille.config import shared as shared_config
from rentalmarketmarseille.sources.bienici import fetch_bienici

SHARED_TOML = """\
[geography]
city = "Lyon"
postal_code_prefix = "690"
city_postcode = "69000"

[bounds]
valid_arrondissements = [1, 3]
"""

SOURCE_TOML = """\
[api]
suggest_url = "https://example.test/areas"
ads_url = "https://example.test/listings"

[pagination]
max_results = 3
page_size = 2

[requests]
suggest_timeout = 4
ads_timeout = 7
suggest_delay = 0.125
page_delay = 0.75

[filters]
filter_type = "buy"
property_types = ["house"]
on_the_market = false
"""


@pytest.fixture
def config_files(tmp_path):
    shared = tmp_path / "shared.toml"
    source = tmp_path / "config" / "sources" / "bienici.toml"
    source.parent.mkdir(parents=True)
    shared.write_text(SHARED_TOML, encoding="utf-8")
    source.write_text(SOURCE_TOML, encoding="utf-8")
    return shared, source


def test_repository_defaults_resolve_outside_project(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    with (root / "config.toml").open("rb") as file:
        shared = tomllib.load(file)
    with (root / "config/sources/bienici.toml").open("rb") as file:
        source = tomllib.load(file)
    monkeypatch.chdir(tmp_path)
    project_settings = load_config()
    settings = load_bienici_config()

    assert isinstance(project_settings, Config)
    assert isinstance(settings, BieniciSettings)
    assert settings.city == shared["geography"]["city"]
    assert settings.city_postcode == shared["geography"]["city_postcode"]
    assert settings.postal_code_prefix == shared["geography"]["postal_code_prefix"]
    assert project_settings.valid_arrondissements == tuple(
        shared["bounds"]["valid_arrondissements"]
    )
    assert settings.valid_arrondissements == project_settings.valid_arrondissements
    assert settings.suggest_url == source["api"]["suggest_url"]
    assert settings.ads_url == source["api"]["ads_url"]
    assert settings.max_results == source["pagination"]["max_results"]
    assert settings.page_size == source["pagination"]["page_size"]
    for key in ("suggest_timeout", "ads_timeout", "suggest_delay", "page_delay"):
        assert getattr(settings, key) == source["requests"][key]
    assert settings.property_types == tuple(source["filters"]["property_types"])
    assert settings.filter_type == source["filters"]["filter_type"]
    assert settings.on_the_market is source["filters"]["on_the_market"]


def test_custom_relative_paths_resolve_from_project_and_shared_parent(
    tmp_path, monkeypatch
):
    project = tmp_path / "project"
    profile = project / "example"
    profile.mkdir(parents=True)
    (profile / "study.toml").write_text(SHARED_TOML, encoding="utf-8")
    (profile / "provider.toml").write_text(SOURCE_TOML, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(shared_config, "PROJECT_ROOT", project)

    settings = load_bienici_config(
        Path("example/study.toml"), source_path=Path("provider.toml")
    )

    assert settings.city == "Lyon"
    assert settings.arrondissement_postcodes == ("69001", "69003")
    assert settings.max_results == 3


@pytest.mark.parametrize("missing", ["shared", "source"])
def test_missing_config_file_identifies_the_path(tmp_path, missing):
    shared = tmp_path / "shared.toml"
    source = tmp_path / "source.toml"
    if missing == "shared":
        source.write_text(SOURCE_TOML, encoding="utf-8")
    else:
        shared.write_text(SHARED_TOML, encoding="utf-8")

    with pytest.raises(FileNotFoundError) as caught:
        load_bienici_config(shared, source_path=source)

    assert Path(caught.value.filename) == (shared if missing == "shared" else source)


@pytest.mark.parametrize(
    ("document", "old", "new", "field"),
    [
        ("shared", 'city = "Lyon"', "", "city"),
        ("source", "max_results = 3", "", "max_results"),
        ("shared", "[1, 3]", '"1, 3"', "valid_arrondissements"),
        ("source", '["house"]', '"house"', "property_types"),
        ("source", "on_the_market = false", 'on_the_market = "false"', "on_the_market"),
    ],
)
def test_missing_or_invalid_setting_identifies_field(
    config_files, document, old, new, field
):
    shared, source = config_files
    path, content = (
        (shared, SHARED_TOML) if document == "shared" else (source, SOURCE_TOML)
    )
    path.write_text(content.replace(old, new), encoding="utf-8")

    with pytest.raises((ValueError, KeyError, TypeError), match=field):
        load_bienici_config(shared, source_path=source)


def test_legacy_config_without_geography_keeps_data_dir_override(tmp_path, monkeypatch):
    shared = tmp_path / "legacy.toml"
    shared.write_text(
        """\
[paths]
data_dir = "raw"
scraping_subdir = "scraped"
cleaning_subdir = "cleaned"
[files]
bienici = "bi.csv"
pap = "pap.csv"
paruvendu = "pv.csv"
merged = "merged.csv"
analysis_ready = "ready.csv"
[bounds]
min_surface_m2 = 9
valid_arrondissements = [1, 3]
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("DATA_DIR", raising=False)
    assert load_config(shared).bienici_path == tmp_path / "raw" / "scraped" / "bi.csv"

    monkeypatch.setenv("DATA_DIR", str(tmp_path / "override"))
    legacy = load_config(shared)
    assert legacy.bienici_path == tmp_path / "override" / "scraped" / "bi.csv"
    assert legacy.analysis_ready_path == tmp_path / "override" / "cleaned" / "ready.csv"
    assert legacy.valid_arrondissements == (1, 3)


def test_loaded_configuration_controls_offline_collection(config_files, monkeypatch):
    shared, _ = config_files
    settings = load_bienici_config(shared)
    session = Mock(spec=requests.Session)
    monkeypatch.delattr(requests.Session, "request")
    sleep = Mock()
    monkeypatch.setattr(time, "sleep", sleep)
    session.get.return_value.json.side_effect = [
        [
            {"name": "Marseille", "zoneIds": ["wrong-city"]},
            {"postalCode": "69000", "zoneIds": ["city"]},
        ],
        [
            {"postalCode": "69003", "zoneIds": ["wrong-district"]},
            {"name": "Lyon 69001", "zoneIds": ["first"]},
        ],
        [{"postalCode": 69003, "zoneIds": ["third"]}],
        {"realEstateAds": [{"id": "a"}, {"id": "b"}]},
        {"realEstateAds": [{"id": "c"}, {"id": "over-limit"}]},
    ]

    frame = fetch_bienici(settings, session=session)

    assert frame["id"].tolist() == ["a", "b", "c"]
    zone_calls = session.get.call_args_list[:3]
    assert [request.kwargs["params"]["q"] for request in zone_calls] == [
        "Lyon",
        "Lyon 69001",
        "Lyon 69003",
    ]
    for request in zone_calls:
        assert request.args == ("https://example.test/areas",)
        assert request.kwargs["timeout"] == 4
    for request, (offset, size) in zip(
        session.get.call_args_list[3:], [(0, 2), (2, 1)], strict=True
    ):
        assert request.args == ("https://example.test/listings",)
        assert request.kwargs["timeout"] == 7
        assert json.loads(request.kwargs["params"]["filters"]) == {
            "from": offset,
            "size": size,
            "filterType": "buy",
            "propertyType": ["house"],
            "onTheMarket": [False],
            "zoneIdsByTypes": {"zoneIds": ["city", "first", "third"]},
        }
    sleep.assert_any_call(0.125)
    sleep.assert_any_call(0.75)
