from dataclasses import replace
from pathlib import Path

import pytest

from rentalmarketmarseille.config import (
    PapParsingSettings,
    PapSettings,
    load_pap_config,
)
from rentalmarketmarseille.config import shared as shared_config

SHARED_TOML = """\
[geography]
city = "Lyon"
postal_code_prefix = "690"
city_postcode = "69000"

[bounds]
valid_arrondissements = [1, 3]
"""

SOURCE_TOML = """\
[search]
base_url = "https://example.test:8443"
search_path_template = "/recherche/{city}/{department}/{location_id}/{transaction}"
transaction = "locations"
location_id = "g42"
property_types = ["studio"]

[pagination]
first_page = 3
max_pages = 2
max_listings = 4

[requests]
search_timeout_seconds = 3.25
listing_timeout_seconds = 1.5
selector_timeout_seconds = 0.125
search_delay_seconds = 0
listing_delay_seconds = 0.2

[browser]
headless = false
viewport_width = 1024
viewport_height = 768
"""


@pytest.fixture
def config_files(tmp_path):
    profile = tmp_path / "study"
    source = profile / "config/sources/pap.toml"
    source.parent.mkdir(parents=True)
    shared = profile / "shared.toml"
    shared.write_text(SHARED_TOML, encoding="utf-8")
    default_toml = (shared_config.PROJECT_ROOT / "config/sources/pap.toml").read_text(
        encoding="utf-8"
    )
    parsing_section = default_toml[default_toml.index("[parsing]") :]
    source.write_text(SOURCE_TOML + "\n" + parsing_section, encoding="utf-8")
    return shared, source


def test_repository_config_outside_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    settings = load_pap_config()

    assert isinstance(settings, PapSettings)
    assert isinstance(settings.parsing, PapParsingSettings)
    assert settings.parsing.max_text_length == 2000
    assert settings.parsing.amount_search_window == 80
    assert settings.parsing.aliases["villa"] == "maison"
    assert settings.parsing.patterns["surface"].search("42,5 m²")[1] == "42,5"
    assert settings.base_url == "https://www.pap.fr"
    assert settings.location_id == "g12024"
    assert settings.department == "13"
    assert settings.city == "Marseille"
    assert settings.arrondissement_postcodes == tuple(
        f"130{n:02d}" for n in range(1, 17)
    )
    assert (settings.first_page, settings.max_pages, settings.max_listings) == (
        1,
        20,
        10,
    )
    assert settings.property_types == (
        "appartement",
        "studio",
        "maison",
        "loft",
        "duplex",
        "chambre",
        "colocation",
    )
    assert settings.headless
    assert (settings.viewport_width, settings.viewport_height) == (1280, 800)
    assert (
        settings.search_timeout_ms,
        settings.listing_timeout_ms,
        settings.selector_timeout_ms,
    ) == (60000, 30000, 60000)


def test_custom_paths_and_timing_units(config_files, monkeypatch, tmp_path):
    shared, source = config_files
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    monkeypatch.setattr(shared_config, "PROJECT_ROOT", tmp_path)

    settings = load_pap_config(
        Path("study/shared.toml"), source_path=Path("config/sources/pap.toml")
    )
    assert (
        settings
        == load_pap_config(shared, source_path=source)
        == load_pap_config(shared)
    )
    assert settings.city == "Lyon"
    assert settings.department == "69"
    assert settings.arrondissement_postcodes == ("69001", "69003")
    assert settings.base_url == "https://example.test:8443"
    assert settings.property_types == ("studio",)
    assert (settings.first_page, settings.max_pages, settings.max_listings) == (3, 2, 4)
    assert (
        settings.search_timeout_ms,
        settings.listing_timeout_ms,
        settings.selector_timeout_ms,
    ) == (3250, 1500, 125)
    assert (settings.search_delay_seconds, settings.listing_delay_seconds) == (0, 0.2)
    assert not settings.headless
    assert (settings.viewport_width, settings.viewport_height) == (1024, 768)


@pytest.mark.parametrize("missing", ["shared", "source"])
def test_missing_file_names_expected_path(tmp_path, missing):
    shared = tmp_path / "shared.toml"
    source = tmp_path / "source.toml"
    if missing == "source":
        shared.write_text(SHARED_TOML, encoding="utf-8")
    with pytest.raises(FileNotFoundError) as caught:
        load_pap_config(shared, source_path=source)
    assert Path(caught.value.filename) == (shared if missing == "shared" else source)


@pytest.mark.parametrize(
    ("which", "old", "new", "field"),
    [
        ("shared", "[bounds]", "[other]", "bounds"),
        ("shared", 'city = "Lyon"', "", "city"),
        ("source", "max_pages = 2", "", "max_pages"),
        ("source", "[browser]", "[other]", "browser"),
        ("source", '["studio"]', '"studio"', "property_types"),
        ("shared", "[1, 3]", '"1, 3"', "valid_arrondissements"),
    ],
)
def test_missing_or_mistyped_required_configuration(
    config_files, which, old, new, field
):
    shared, source = config_files
    path = shared if which == "shared" else source
    path.write_text(
        path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8"
    )
    with pytest.raises((ValueError, TypeError), match=field):
        load_pap_config(shared, source_path=source)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("base_url", "file:///tmp/pap"),
        ("base_url", "https:///missing-host"),
        ("base_url", "https://user@example.test"),
        ("base_url", "https://example.test:bad"),
        ("base_url", "https://example.test/path"),
        ("base_url", "https://example.test?query=1"),
        ("base_url", "https://exam ple.test"),
        ("city", " "),
        ("transaction", ""),
        ("location_id", None),
        ("postal_code_prefix", 690),
        ("city_postcode", "75000"),
        ("valid_arrondissements", (0,)),
        ("valid_arrondissements", (1, 1)),
        ("valid_arrondissements", (True,)),
        ("property_types", ()),
        ("property_types", ("garage",)),
        ("first_page", 0),
        ("max_pages", -1),
        ("max_listings", False),
        ("search_timeout_seconds", 0),
        ("listing_timeout_seconds", float("nan")),
        ("selector_timeout_seconds", -1),
        ("search_delay_seconds", float("inf")),
        ("listing_delay_seconds", -0.5),
        ("headless", "false"),
        ("viewport_width", 0),
        ("viewport_height", 800.5),
    ],
)
def test_invalid_values_identify_field(config_files, field, value):
    shared, source = config_files
    settings = load_pap_config(shared, source_path=source)
    with pytest.raises(ValueError, match=field):
        replace(settings, **{field: value})


@pytest.mark.parametrize(
    "template",
    [
        "/search/{city}",
        "https://other.test/{transaction}/{city}/{department}/{location_id}",
        "//other.test/{transaction}/{city}/{department}/{location_id}",
        "/../{transaction}/{city}/{department}/{location_id}",
        "/search/{transaction}/{city}/{department}/{location_id}?target={unknown}",
        "/search/{transaction}/{city.__class__}/{department}/{location_id}",
        "/search/{transaction}/{city}/{department}/{location_id!r}",
    ],
)
def test_search_path_template_uses_only_origin_relative_named_fields(
    config_files, template
):
    shared, source = config_files
    settings = load_pap_config(shared, source_path=source)
    with pytest.raises(ValueError, match="search_path_template"):
        replace(settings, search_path_template=template)


@pytest.mark.parametrize(
    ("before", "after", "field"),
    [
        ("[parsing]", "[other]", r"\[parsing\]|parsing\.max_text_length"),
        ("[parsing.patterns]", "[other.patterns]", r"parsing\.patterns"),
        ("\nsurface = ", "\nother_surface = ", r"parsing\.patterns\.surface"),
        ("max_text_length = 2000", "max_text_length = 0", "max_text_length"),
        (
            "amount_search_window = 80",
            "amount_search_window = -1",
            "amount_search_window",
        ),
        ('title = "h1"', 'title = ""', r"selectors\.title"),
        ('title = "h1"', 'title = "["', r"selectors\.title"),
        (
            r"surface = '(\d+(?:[.,]\d+)?)\s*(?:m²|m2)'",
            "surface = '('",
            r"patterns\.surface",
        ),
        (
            r"surface = '(\d+(?:[.,]\d+)?)\s*(?:m²|m2)'",
            r"surface = '\d+ m²'",
            "capture group",
        ),
        ("{equipment}", "{missing}", r"unknown_equipment.*placeholder"),
        ("{prefix}", "130", r"postcode.*placeholder"),
        ('villa = "maison"', 'villa = "château"', r"aliases\.villa"),
        ('villa = "maison"', 'studio = "maison"', r"aliases\.studio"),
        ('["studio"]', '["garage"]', "property_types"),
    ],
)
def test_invalid_parsing_toml(config_files, before, after, field):
    shared, source = config_files
    original = source.read_text(encoding="utf-8")
    assert before in original
    source.write_text(original.replace(before, after), encoding="utf-8")
    with pytest.raises(ValueError, match=field):
        load_pap_config(shared, source_path=source)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("residential", (), "residential"),
        ("residential", ("studio", "studio"), "residential"),
        ("residential", ("Studio",), "residential"),
        ("residential", ("studio", "garage"), "overlap"),
        ("title_exclusions", (("studio",),), "title_exclusions"),
    ],
)
def test_invalid_category_vocabularies(field, value, message):
    with pytest.raises(ValueError, match=message):
        replace(load_pap_config().parsing, **{field: value})


def test_parsing_mappings_cannot_be_mutated():
    parsing = load_pap_config().parsing
    for mapping, name in (
        (parsing.aliases, "villa"),
        (parsing.selectors, "title"),
        (parsing.pattern_sources, "surface"),
        (parsing.patterns, "surface"),
    ):
        with pytest.raises(TypeError):
            mapping[name] = "changed"
