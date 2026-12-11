from dataclasses import replace
from pathlib import Path

import pytest

from rentalmarketmarseille.config import PROJECT_ROOT, load_pap_config
from rentalmarketmarseille.sources._pap_listing import (
    PAP_COLUMNS,
    PapCollectionError,
    parse_pap_listing,
)

URL = "https://example.test/annonces/exemple"
FIXTURE = Path(__file__).parent / "fixtures" / "pap" / "residential_listing.html"


@pytest.fixture
def settings():
    return replace(
        load_pap_config(),
        property_types=("appartement", "studio", "maison"),
        city="Marseille",
        postal_code_prefix="130",
        city_postcode="13000",
        valid_arrondissements=(4,),
    )


def test_complete_raw_listing(settings):
    row = parse_pap_listing(FIXTURE.read_text(encoding="utf-8"), URL, settings)
    expected = {
        "source_site": "PAP",
        "url": URL,
        "title": "Location appartement meublé",
        "property_type": "appartement",
        "price_total_eur": 1250.50,
        "surface_m2": 48.5,
        "rooms": 3,
        "bedrooms": 2,
        "zipcode": "13004",
        "charges_eur": 65.75,
        "depot_garantie_eur": 1100.0,
        "dpe_class": "C",
        "ges_class": "B",
        "is_furnished": "Oui",
        "has_elevator": "Oui",
        "has_balcony_terrace": "Oui",
        "raw_text": (
            "Location appartement meublé Loyer 1\u202f250,50 € 48,5 m² · 3 pièces · 2 chambres · 13004 "
            "Charges mensuelles : 65,75 € Dépôt de garantie : 1.100 € DPE : c · GES : b "
            "Avec ascenseur, sans balcon, avec terrasse. Description : séjour lumineux & calme."
        ),
        "honoraires_eur": 0,
    }
    assert row == expected
    assert tuple(row) == PAP_COLUMNS == tuple(expected)


def test_missing_optional_values_remain_missing(settings):
    row = parse_pap_listing("<h1>Studio</h1>", URL, settings)
    required = {
        "source_site",
        "url",
        "title",
        "property_type",
        "raw_text",
        "honoraires_eur",
    }
    assert all(value is None for key, value in row.items() if key not in required)


@pytest.mark.parametrize(
    "heading",
    [
        "Bureaux à louer",
        "Local commercial et appartement",
        "Garage",
        "Bien à louer",
        "Appartement et commerces",
        "Studio avec local commercial",
        "Studio avec locaux commerciaux et espace commercial",
    ],
)
def test_skips_other_property_categories_even_with_residential_description(
    settings, heading
):
    html = f"<h1>{heading}</h1><p>Proche d'un appartement.</p>"
    assert parse_pap_listing(html, URL, settings) is None


def test_first_title_category_and_villa_normalization_respect_filter(settings):
    row = parse_pap_listing("<h1>Villa avec bureau</h1>", URL, settings)
    assert row["property_type"] == "maison"
    subset = replace(settings, property_types=("studio",))
    assert parse_pap_listing("<h1>Villa avec studio</h1>", URL, subset) is None


@pytest.mark.parametrize("html", ["", "<article>Appartement</article>", "<h1> </h1>"])
def test_missing_listing_heading_fails(settings, html):
    with pytest.raises(PapCollectionError, match="h1"):
        parse_pap_listing(html, URL, settings)


@pytest.mark.parametrize(
    ("amount", "expected"),
    [("850 €", 850), ("1 050 €", 1050), ("1.035 €", 1035), ("1\u00a0250,5 €", 1250.5)],
)
def test_price_and_surface_formats(settings, amount, expected):
    row = parse_pap_listing(
        f"<h1>Studio</h1><p>{amount} · 18.5 m2 · 1 pièce</p>", URL, settings
    )
    assert row["price_total_eur"] == expected
    assert row["surface_m2"] == 18.5
    assert row["rooms"] == 1
    assert row["bedrooms"] is None


def test_charge_and_deposit_labels_do_not_borrow_each_others_amounts(settings):
    html = "<h1>Studio</h1><p>800 € charges comprises. Dépôt de garantie 500 €.</p>"
    row = parse_pap_listing(html, URL, settings)
    assert row["charges_eur"] is None
    assert row["depot_garantie_eur"] == 500


@pytest.mark.parametrize(
    ("phrase", "elevator", "outdoor"),
    [
        ("Sans ascenseur, ni balcon ni terrasse", "Non", "Non"),
        ("Pas d’ascenseur. Sans balcon, avec terrasse.", "Non", "Oui"),
        ("Ascenseur : non. Terrasse absente. Balcon au sud.", "Non", "Oui"),
        ("Ascenseur : non renseigné. Pas de balcon.", None, None),
        ("Avec ascenseur, sans terrasse.", "Oui", None),
        ("Balcon : absent. Terrasse : non.", None, "Non"),
        ("<span>Ascenseur</span><span>Non</span><span>Terrasse</span>", "Non", "Oui"),
    ],
)
def test_equipment_distinguishes_mentions_from_negation(
    settings, phrase, elevator, outdoor
):
    row = parse_pap_listing(f"<h1>Studio</h1><p>{phrase}</p>", URL, settings)
    assert row["has_elevator"] == elevator
    assert row["has_balcony_terrace"] == outdoor


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Location nue", "Non"), ("Studio non-meublé", "Non"), ("Cuisine meublée", None)],
)
def test_furnished_classification(settings, text, expected):
    row = parse_pap_listing(f"<h1>Studio</h1><p>{text}</p>", URL, settings)
    assert row["is_furnished"] == expected


def test_postcode_uses_shared_prefix_and_preserves_out_of_selection_observations(
    settings,
):
    settings = replace(
        settings, city="Exemple", postal_code_prefix="010", city_postcode="01000"
    )
    for text, expected in [
        ("13004 01002", "01002"),
        ("13004", None),
        ("01004", "01004"),
        ("01000", "01000"),
    ]:
        row = parse_pap_listing(f"<h1>Studio</h1><p>{text}</p>", URL, settings)
        assert row["zipcode"] == expected


def test_raw_text_truncation_does_not_limit_field_extraction(settings):
    html = "<h1>Studio</h1><p>" + "x" * 2100 + "</p><p>DPE : A</p>"
    row = parse_pap_listing(html, URL, settings)
    assert row["raw_text"] == ("Studio " + "x" * 2100)[:2000]
    assert row["dpe_class"] == "A"


def test_edited_toml_drives_detail_parsing(tmp_path):
    source = tmp_path / "custom-pap.toml"
    original = (PROJECT_ROOT / "config/sources/pap.toml").read_text(encoding="utf-8")
    source.write_text(
        original.replace('title = "h1"', 'title = ".property-heading"')
        .replace("max_text_length = 2000", "max_text_length = 6")
        .replace("amount_search_window = 80", "amount_search_window = 5")
        .replace('villa = "maison"', 'villa = "pavillon"')
        .replace('"loft"', '"pavillon"')
        .replace(
            r"surface = '(\d+(?:[.,]\d+)?)\s*(?:m²|m2)'", r"surface = 'Surface=(\d+)'"
        ),
        encoding="utf-8",
    )
    settings = load_pap_config(source_path=source)
    html = (
        '<h1>Navigation</h1><p class="property-heading">Villa</p>'
        "<p>800 € · 99 m² · Surface=45 · Charges : 42 € · Garantie mensuelle : 800 €</p>"
    )
    row = parse_pap_listing(html, URL, settings)
    assert row["title"] == "Villa"
    assert row["property_type"] == "pavillon"
    assert row["surface_m2"] == 45
    assert row["charges_eur"] == 42
    assert row["depot_garantie_eur"] is None
    assert row["raw_text"] == "Naviga"

    longer = replace(
        settings, parsing=replace(settings.parsing, amount_search_window=80)
    )
    assert parse_pap_listing(html, URL, longer)["depot_garantie_eur"] == 800
