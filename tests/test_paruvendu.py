from unittest.mock import MagicMock

import pytest
import requests
from bs4 import BeautifulSoup

from rentalmarketmarseille.config import ParuvenduSettings
from rentalmarketmarseille.sources.paruvendu import (
    PARUVENDU_COLUMNS,
    ParuvenduAccessBlockedError,
    ParuvenduCollectionError,
    extract_listing_details,
    fetch_paruvendu,
    get_postal_code,
    normalized,
    postal_code_in_text,
    pv_collect_urls,
    to_euros,
    to_number,
)

SAMPLE_LISTING_HTML = """
<!doctype html>
<html>
<head>
  <title>Location appartement 3 pièces 68 m2 Marseille 6 (13006) - ParuVendu.fr</title>
</head>
<body>
  <nav>Accès pro Déposer une annonce gratuite Auto-Moto Seconde main</nav>
  <span class="text-4.5xl">1 150,50 € CC</span>
  <div class="opt19_hd_det"><span>Charges/mois :</span><strong>85 €</strong></div>
  <div class="opt19_hd_det"><span>Dépôt de garantie :</span><strong>1 065,50 €</strong></div>
  <div class="opt19_hd_det"><span>Honoraires TTC :</span><strong>650 €</strong></div>
  <ul>
    <li><span class="uppercase">Surface</span><span class="text-lg">68,5 m² environ</span></li>
    <li><span class="uppercase">Nombre de pièces</span><span class="text-lg">3 pièces</span></li>
    <li><span class="uppercase">Nombre de chambres</span><span class="text-lg">2 chambres</span></li>
    <li><span class="uppercase">Ascenseur</span><span class="text-lg">Oui</span></li>
    <li><span class="uppercase">Balcon / Terrasse</span><span class="text-lg">Non</span></li>
    <li>
      <span class="uppercase">Général</span>
      <span class="text-lg">Chauffage : Individuel électrique</span>
      <span class="text-lg">Étage : 3ème</span>
      <span class="text-lg">Exposition : Sud</span>
    </li>
  </ul>
  <div class="DPE_ng_flex"><span class="NoteActive">c</span></div>
  <div class="DPE_consEnerTxt"><span>142 kWh/m²/an</span></div>
  <div class="DPE_effSerreTxt"><span>18 kg CO2/m²/an</span></div>
  <div id="txtAnnonceTrunc">
    Très bel appartement T3 meublé et lumineux proche Castellane.
  </div>
</body>
</html>
"""

SAMPLE_SEARCH_HTML = """
<html>
<head><title>Locations Marseille 6ème - ParuVendu.fr</title></head>
<body>
  <a href="/immobilier/location/appartement/1248869655A1KILHAP000?utm=1">Ad 1</a>
  <a href="https://www.paruvendu.fr/immobilier/location/appartement/1248869655A1KILHAP000#top">Ad 1 dup</a>
  <a href="/immobilier/location/maison/999888777A1KILHMA000">Ad 2</a>
  <a href="https://otherdomain.example.com/immobilier/location/appartement/111">External</a>
</body>
</html>
"""


def _make_settings(**overrides) -> ParuvenduSettings:
    defaults = {
        "base_url": "https://www.paruvendu.fr",
        "search_url_template": "https://www.paruvendu.fr/immobilier/recherche/location/appartement/marseille-{postcode}/?p={page}",
        "allowed_hosts": ("www.paruvendu.fr", "paruvendu.fr"),
        "listing_path_prefixes": (
            "/immobilier/location/appartement/",
            "/immobilier/location/maison/",
        ),
        "pages_per_arrondissement": 2,
        "max_ads": None,
        "request_timeout": 5.0,
        "search_delay": 0.0,
        "detail_delay": 0.0,
        "max_consecutive_failures": 2,
        "raw_text_max_chars": 500,
        "user_agent": "TestBot/1.0",
        "accept_language": "fr-FR",
        "city": "Marseille",
        "postal_code_prefix": "130",
        "valid_arrondissements": (6,),
    }
    defaults.update(overrides)
    return ParuvenduSettings(**defaults)


def _mock_response(html: str, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = html
    if status_code >= 400:
        err = requests.HTTPError(f"HTTP {status_code}", response=resp)
        resp.raise_for_status.side_effect = err
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_numeric_and_text_helpers():
    assert normalized("  Dépôt   de Garantie ") == "depot de garantie"
    assert to_euros("1 250,50 € CC") == 1250.5
    assert to_euros("730 €") == 730.0
    assert to_euros("sans prix") is None
    assert to_number("75,5m2 environ") == 75.5
    assert to_number("3 pièces") == 3.0
    assert to_number("aucun") is None
    assert postal_code_in_text("Appartement Marseille (13008)") == "13008"
    assert postal_code_in_text("Code 00000") is None


def test_extract_listing_details_from_html_fixture():
    soup = BeautifulSoup(SAMPLE_LISTING_HTML, "html.parser")
    details = extract_listing_details(soup)

    assert details["price_total_eur"] == 1150.5
    assert details["charges_eur"] == 85.0
    assert details["depot_garantie_eur"] == 1065.5
    assert details["honoraires_eur"] == 650.0
    assert details["surface_m2"] == 68.5
    assert details["rooms"] == 3
    assert details["bedrooms"] == 2
    assert details["zipcode"] == "13006"
    assert details["dpe_class"] == "C"
    assert details["ges_class"] is None
    assert details["dpe_consumption_kwh_m2_an"] == 142.0
    assert details["ges_emissions_kg_co2_m2_an"] == 18.0
    assert details["is_furnished"] == "Oui"
    assert details["has_elevator"] == "Oui"
    assert details["has_balcony_terrace"] == "Non"
    assert details["heating"] == "Individuel électrique"
    assert details["floor"] == "3ème"
    assert details["exposure"] == "Sud"


def test_furnished_description_handles_negative_and_ambiguous_text():
    non_meuble = BeautifulSoup(
        '<div id="txtAnnonceTrunc">Appartement non meublé, location nue.</div>',
        "html.parser",
    )
    assert extract_listing_details(non_meuble)["is_furnished"] == "Non"

    ambiguous = BeautifulSoup(
        '<div id="txtAnnonceTrunc">Possibilité meublé ou non meublé selon bail.</div>',
        "html.parser",
    )
    assert extract_listing_details(ambiguous)["is_furnished"] is None


def test_postal_code_prefers_labelled_li_over_title():
    html = """
    <html>
      <head><title>Location Marseille (13001)</title></head>
      <body><li><span class="uppercase">Code postal</span><span class="text-lg">13007</span></li></body>
    </html>
    """
    assert get_postal_code(BeautifulSoup(html, "html.parser")) == "13007"


def test_pv_collect_urls_deduplicates_and_stops_when_page_adds_nothing():
    settings = _make_settings(pages_per_arrondissement=3)
    session = MagicMock(spec=requests.Session)
    # Page 1 returns 2 unique valid URLs; Page 2 returns the exact same URLs -> stops before page 3
    session.get.side_effect = [
        _mock_response(SAMPLE_SEARCH_HTML),
        _mock_response(SAMPLE_SEARCH_HTML),
    ]

    urls = pv_collect_urls(session, settings)
    assert urls == [
        "https://www.paruvendu.fr/immobilier/location/appartement/1248869655A1KILHAP000",
        "https://www.paruvendu.fr/immobilier/location/maison/999888777A1KILHMA000",
    ]
    assert session.get.call_count == 2


def test_later_search_404_keeps_results_and_continues_to_next_arrondissement():
    settings = _make_settings(valid_arrondissements=(6, 8), pages_per_arrondissement=3)
    session = MagicMock(spec=requests.Session)
    other_search = SAMPLE_SEARCH_HTML.replace("1248869655", "1248869656").replace(
        "999888777", "999888778"
    )
    session.get.side_effect = [
        _mock_response(SAMPLE_SEARCH_HTML),
        _mock_response("", status_code=404),
        _mock_response(other_search),
        _mock_response("", status_code=404),
    ]

    urls = pv_collect_urls(session, settings)

    assert len(urls) == 4
    assert any("1248869655" in url for url in urls)
    assert any("1248869656" in url for url in urls)
    assert [call.args[0] for call in session.get.call_args_list] == [
        settings.search_url_template.format(postcode=postcode, page=page)
        for postcode in ("13006", "13008")
        for page in (1, 2)
    ]


@pytest.mark.parametrize("status", [403, 429, 500])
def test_later_search_http_failures_other_than_404_still_raise(status):
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = [
        _mock_response(SAMPLE_SEARCH_HTML),
        _mock_response("", status_code=status),
    ]
    error = (
        ParuvenduAccessBlockedError
        if status in (403, 429)
        else ParuvenduCollectionError
    )
    with pytest.raises(error, match="HTTP " + str(status)):
        pv_collect_urls(session, _make_settings())


def test_first_page_404_exposes_status_and_is_an_incomplete_search():
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response("", status_code=404)
    with pytest.raises(
        ParuvenduCollectionError, match=r"Incomplete.*page 1.*HTTP 404"
    ) as caught:
        pv_collect_urls(session, _make_settings())
    assert caught.value.__cause__.http_status == 404


def test_later_search_timeout_is_not_pagination_end():
    session = MagicMock(spec=requests.Session)
    timeout = requests.ReadTimeout("HTTP 404 appeared in a diagnostic message")
    session.get.side_effect = [_mock_response(SAMPLE_SEARCH_HTML), timeout]
    with pytest.raises(
        ParuvenduCollectionError, match=r"Incomplete.*page 2.*ReadTimeout"
    ) as caught:
        pv_collect_urls(session, _make_settings())
    assert caught.value.__cause__.http_status is None
    assert caught.value.__cause__.__cause__ is timeout


def test_fetch_paruvendu_end_to_end_and_raw_text_preservation():
    settings = _make_settings(pages_per_arrondissement=1)
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = [
        _mock_response(SAMPLE_SEARCH_HTML),
        _mock_response(SAMPLE_LISTING_HTML),
        _mock_response(SAMPLE_LISTING_HTML),
    ]

    df = fetch_paruvendu(settings, session=session)
    assert list(df.columns) == PARUVENDU_COLUMNS
    assert len(df) == 2
    assert set(df["property_type"]) == {"appartement", "maison"}
    assert (df["source_site"] == "ParuVendu").all()
    assert "Accès pro" in df.loc[0, "raw_text"]


def test_fetch_paruvendu_raises_on_access_block_or_challenge():
    settings = _make_settings()
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response(
        "<html><head><title>Just a moment...</title></head><body>Challenge</body></html>"
    )

    with pytest.raises(ParuvenduAccessBlockedError, match="anti-bot challenge"):
        fetch_paruvendu(settings, session=session)


def test_fetch_paruvendu_raises_on_http_403_block():
    settings = _make_settings()
    session = MagicMock(spec=requests.Session)
    session.get.return_value = _mock_response("Forbidden", status_code=403)

    with pytest.raises(ParuvenduAccessBlockedError, match="HTTP 403"):
        fetch_paruvendu(settings, session=session)


def test_listing_timeout_exposes_operation_and_timeout_without_partial_success():
    settings = _make_settings(pages_per_arrondissement=1)
    session = MagicMock(spec=requests.Session)
    timeout = requests.ReadTimeout("read timed out")
    session.get.side_effect = [
        _mock_response(SAMPLE_SEARCH_HTML),
        _mock_response(SAMPLE_LISTING_HTML),
        timeout,
    ]
    with pytest.raises(
        ParuvenduCollectionError, match=r"Incomplete.*Listing 2/2.*ReadTimeout.*5s"
    ) as caught:
        fetch_paruvendu(settings, session=session)
    assert caught.value.__cause__.__cause__ is timeout


def test_fetch_paruvendu_aborts_on_repeated_http_failures():
    settings = _make_settings(valid_arrondissements=(1, 2), max_consecutive_failures=2)
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = requests.ConnectionError("Network down")

    with pytest.raises(ParuvenduCollectionError, match="consecutive failures"):
        fetch_paruvendu(settings, session=session)


def test_search_failure_is_not_hidden_by_success_in_another_district():
    settings = _make_settings(valid_arrondissements=(1, 2), max_ads=1)
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = [
        _mock_response("", status_code=500),
        _mock_response(SAMPLE_SEARCH_HTML),
    ]
    with pytest.raises(
        ParuvenduCollectionError, match="failed search request"
    ) as caught:
        fetch_paruvendu(settings, session=session)
    assert "13001 page 1" in str(caught.value.__cause__)
    assert session.get.call_count == 2


@pytest.mark.parametrize("failure_index", [0, 1])
@pytest.mark.parametrize("status", [404, 502])
def test_single_failed_listing_cannot_return_partial_results(failure_index, status):
    settings = _make_settings(pages_per_arrondissement=1)
    session = MagicMock(spec=requests.Session)
    detail_pages = [_mock_response(SAMPLE_LISTING_HTML) for _ in range(2)]
    detail_pages[failure_index] = _mock_response("", status_code=status)
    session.get.side_effect = [_mock_response(SAMPLE_SEARCH_HTML), *detail_pages]
    with pytest.raises(
        ParuvenduCollectionError, match="1 of 2 selected listings failed"
    ):
        fetch_paruvendu(settings, session=session)
    assert session.get.call_count == 3


def test_pagination_requires_an_explicit_empty_page_or_listing_links():
    settings = _make_settings()
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = [
        _mock_response(SAMPLE_SEARCH_HTML),
        _mock_response("<p>Unknown layout</p>"),
    ]
    with pytest.raises(ParuvenduCollectionError, match="no listing links"):
        pv_collect_urls(session, settings)
    session.get.side_effect = [
        _mock_response(SAMPLE_SEARCH_HTML),
        _mock_response("<p>Aucune annonce</p>"),
    ]
    assert len(pv_collect_urls(session, settings)) == 2


@pytest.mark.parametrize(
    "empty_detail_html",
    [
        SAMPLE_SEARCH_HTML,
        '<title>Annonce ParuVendu</title><div id="txtAnnonceTrunc"></div>',
    ],
)
def test_http_200_without_property_fields_cannot_return_partial_results(
    empty_detail_html,
):
    settings = _make_settings(pages_per_arrondissement=1)
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = [
        _mock_response(SAMPLE_SEARCH_HTML),
        _mock_response(SAMPLE_LISTING_HTML),
        _mock_response(empty_detail_html),
    ]

    with pytest.raises(
        ParuvenduCollectionError,
        match="1 of 2 selected listings have no extracted property fields",
    ):
        fetch_paruvendu(settings, session=session)
