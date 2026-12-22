import time
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pandas as pd
import pytest
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from rentalmarketmarseille.config import load_pap_config
from rentalmarketmarseille.sources import pap

ORIGIN = "https://pap.example.test"
FIRST_AD = f"{ORIGIN}/annonces/a"
SECOND_AD = f"{ORIGIN}/annonces/b"
THIRD_AD = f"{ORIGIN}/annonces/c"
EMPTY_SEARCH = "<html><body><h1>Aucune annonce</h1></body></html>"
COMMERCIAL = '<h1 class="item-title">Local commercial</h1><p>40 m²</p>'
RESIDENTIAL = '<h1 class="item-title">Studio meublé</h1><p>730 € · 28 m²</p>'
RAW_COLUMNS = [
    "source_site",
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
    "dpe_class",
    "ges_class",
    "is_furnished",
    "has_elevator",
    "has_balcony_terrace",
    "raw_text",
    "honoraires_eur",
]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject_browser():
        pytest.fail("A unit test attempted to start Playwright")

    monkeypatch.setattr(pap, "sync_playwright", reject_browser)
    sleep = Mock()
    monkeypatch.setattr(time, "sleep", sleep)
    return sleep


@pytest.fixture
def settings():
    return replace(
        load_pap_config(),
        base_url=ORIGIN,
        max_pages=3,
        max_listings=5,
        search_timeout_seconds=2.75,
        listing_timeout_seconds=1.5,
        selector_timeout_seconds=0.25,
        search_delay_seconds=0.1,
        listing_delay_seconds=0.2,
    )


def cards(*urls):
    return "".join(
        f'<div class="search-list-item"><a href="{url}">Voir l’annonce</a></div>'
        for url in urls
    )


def page_serving(routes, *, status=200, title="PAP", redirect=None):
    """Provide fixed HTML or a navigation exception for each permitted URL."""
    page = MagicMock(spec=Page)
    page.title.return_value = title

    def goto(url, **kwargs):
        body = routes[url]
        if isinstance(body, Exception):
            raise body
        page.url = redirect or url
        page.content.return_value = f"<title>{title}</title>{body}"
        return SimpleNamespace(status=status, ok=200 <= status < 300, url=page.url)

    page.goto.side_effect = goto
    return page


def visited(page):
    return [call.args[0] for call in page.goto.call_args_list]


def test_search_url_matches_original_pap_path_and_pagination():
    settings = load_pap_config()
    original = "https://www.pap.fr/annonce/locations-marseille-13-g12024"
    assert pap.build_pap_search_url(settings, 1) == original
    assert pap.build_pap_search_url(settings, 2) == original + "-2"


def test_search_url_uses_encoded_configuration_and_custom_start(settings):
    settings = replace(
        settings,
        search_path_template="/recherche/{transaction}/{department}/{city}/{location_id}",
        city="Cité Neuve",
        transaction="baux",
        location_id="g17",
        first_page=3,
    )
    expected = f"{ORIGIN}/recherche/baux/13/cit%C3%A9-neuve/g17"
    assert pap.build_pap_search_url(settings, 3) == expected
    assert pap.build_pap_search_url(settings, 4) == expected + "-4"
    with pytest.raises(ValueError):
        pap.build_pap_search_url(settings, 2)


@pytest.mark.parametrize("number", [0, -1, 1.5, True])
def test_invalid_page_number(settings, number):
    with pytest.raises(ValueError):
        pap.build_pap_search_url(settings, number)


def test_search_cards_resolve_and_deduplicate_only_same_origin_listings(settings):
    fixture = Path(__file__).parent / "fixtures" / "pap" / "search_results.html"
    urls = pap.extract_pap_listing_urls(fixture.read_text(encoding="utf-8"), settings)
    assert sorted(urls) == [f"{ORIGIN}/annonces/flat-a", f"{ORIGIN}/annonces/studio-b"]


@pytest.mark.parametrize("message", ["Aucune annonce", "Aucun résultat"])
def test_recognized_empty_search(message, settings):
    assert (
        pap.extract_pap_listing_urls(f"<main><h1>{message}</h1></main>", settings) == []
    )


@pytest.mark.parametrize(
    "html",
    [
        "",
        "<main>En cours de chargement</main>",
        "<main hidden><h1>Aucune annonce</h1></main>",
        "<main>Chargement</main><aside>Favoris : <span>Aucune annonce</span></aside>",
        '<div class="search-list-item"><span>Lien absent</span></div>',
        cards(FIRST_AD) + '<div class="annonce-item"><span>Lien absent</span></div>',
    ],
)
def test_unexpected_search_html_is_an_error(html, settings):
    with pytest.raises(pap.PapCollectionError):
        pap.extract_pap_listing_urls(html, settings)


def test_multiple_search_pages_and_explicit_end(settings, offline):
    search = [pap.build_pap_search_url(settings, i) for i in (1, 2, 3)]
    page = page_serving(
        {
            search[0]: cards(SECOND_AD, FIRST_AD),
            search[1]: cards(THIRD_AD, SECOND_AD),
            search[2]: EMPTY_SEARCH,
        }
    )

    assert pap.collect_pap_listing_urls(page, settings) == [
        FIRST_AD,
        SECOND_AD,
        THIRD_AD,
    ]
    assert visited(page) == search
    for call in page.goto.call_args_list:
        assert call.kwargs["timeout"] == 2750
    offline.assert_any_call(settings.search_delay_seconds)


def test_max_pages_limits_search_even_when_more_results_are_available(settings):
    settings = replace(settings, max_pages=1)
    search = pap.build_pap_search_url(settings, 1)
    page = page_serving({search: cards(FIRST_AD)})

    assert pap.collect_pap_listing_urls(page, settings) == [FIRST_AD]
    assert visited(page) == [search]


@pytest.mark.parametrize("second", [cards(FIRST_AD), "<main>Structure modifiée</main>"])
def test_no_partial_success_on_repeated_or_malformed_search_page(settings, second):
    first_url = pap.build_pap_search_url(settings, 1)
    next_url = pap.build_pap_search_url(settings, 2)
    page = page_serving({first_url: cards(FIRST_AD), next_url: second})

    with pytest.raises(pap.PapCollectionError):
        pap.fetch_pap(settings, page=page)
    assert visited(page) == [first_url, next_url]


def test_search_failure_after_two_successful_pages_aborts_before_listings(settings):
    searches = [pap.build_pap_search_url(settings, i) for i in (1, 2, 3)]
    page = page_serving(
        {
            searches[0]: cards(FIRST_AD),
            searches[1]: cards(SECOND_AD),
            searches[2]: PlaywrightTimeoutError("third page timed out"),
        }
    )
    with pytest.raises(pap.PapCollectionError, match=r"search page 3"):
        pap.fetch_pap(settings, page=page)
    assert visited(page) == searches


@pytest.mark.parametrize("status", [403, 429, 503])
def test_http_denial_or_server_error_is_reported(settings, status):
    page = page_serving({FIRST_AD: RESIDENTIAL}, status=status)
    with pytest.raises(pap.PapCollectionError, match=str(status)):
        pap.fetch_page_html(page, FIRST_AD, settings)


@pytest.mark.parametrize(
    ("title", "body"),
    [
        ("Just a moment", "<main>Loading…</main>"),
        ("PAP", "<main><h1>CAPTCHA</h1><p>Vérifiez que vous êtes humain.</p></main>"),
    ],
)
def test_access_checks_are_reported_without_retry(settings, title, body):
    page = page_serving({FIRST_AD: body}, title=title)
    with pytest.raises(pap.PapCollectionError):
        pap.fetch_page_html(page, FIRST_AD, settings)
    assert visited(page) == [FIRST_AD]


def test_redirect_outside_pap_is_rejected(settings):
    page = page_serving(
        {FIRST_AD: RESIDENTIAL}, redirect="https://other.example.test/annonces/a"
    )
    with pytest.raises(pap.PapCollectionError):
        pap.fetch_page_html(page, FIRST_AD, settings)


def test_missing_detail_with_http_200_cannot_be_skipped_as_an_excluded_title(settings):
    settings = replace(settings, max_pages=1)
    search = pap.build_pap_search_url(settings, 1)
    page = page_serving(
        {
            search: cards(FIRST_AD, SECOND_AD),
            FIRST_AD: RESIDENTIAL,
            SECOND_AD: "<h1>Annonce indisponible</h1>",
        }
    )
    with pytest.raises(pap.PapCollectionError, match="listing 2"):
        pap.fetch_pap(settings, page=page)


def test_unloaded_page_times_out_waiting_for_a_selector(settings):
    failure = PlaywrightTimeoutError("selector deadline")
    page = page_serving({FIRST_AD: "<html><body></body></html>"})
    page.wait_for_selector.side_effect = failure

    with pytest.raises(pap.PapCollectionError) as caught:
        pap.fetch_page_html(page, FIRST_AD, settings)
    assert caught.value.__cause__ is failure
    assert page.wait_for_selector.call_args.kwargs["timeout"] == 250


def test_detail_content_is_read_again_when_it_appears_after_navigation(settings):
    page = page_serving({FIRST_AD: "<main></main>"})

    def render_listing(*args, **kwargs):
        page.content.return_value = RESIDENTIAL

    page.wait_for_selector.side_effect = render_listing
    html = pap.fetch_page_html(page, FIRST_AD, settings)
    assert "Studio meublé" in html
    page.wait_for_selector.assert_called_once()


@pytest.mark.parametrize("search", [False, True])
def test_missing_content_after_selector_wait_fails(settings, search):
    url = pap.build_pap_search_url(settings, 1) if search else FIRST_AD
    page = page_serving({url: "<main></main>"})

    with pytest.raises(pap.PapCollectionError):
        pap.fetch_page_html(page, url, settings, search=search)
    page.wait_for_selector.assert_called_once()


def test_collection_uses_custom_search_selectors_path_and_detail_title(settings):
    settings = replace(
        settings,
        max_pages=1,
        parsing=replace(
            settings.parsing,
            listing_path_prefix="/ad/",
            selectors={
                **settings.parsing.selectors,
                "search_cards": "article.result",
                "listing_link": "a.ad-link[href]",
                "title": ".listing-title",
            },
        ),
    )
    search_url = pap.build_pap_search_url(settings, 1)
    listing_url = f"{ORIGIN}/ad/a"
    page = page_serving(
        {
            search_url: (
                '<article class="result"><a href="/ad/ignored">Help</a>'
                '<a class="ad-link" href="/ad/a">Voir</a></article>'
            ),
            listing_url: '<h2 class="listing-title">Studio</h2><p>750 €</p>',
        }
    )
    frame = pap.fetch_pap(settings, page=page)
    assert visited(page) == [search_url, listing_url]
    assert frame[["title", "url"]].to_dict("records") == [
        {"title": "Studio", "url": listing_url}
    ]


def test_listing_navigation_timeout_preserves_its_cause(settings):
    failure = PlaywrightTimeoutError("navigation deadline")
    page = page_serving({FIRST_AD: failure})
    with pytest.raises(pap.PapCollectionError) as caught:
        pap.fetch_page_html(page, FIRST_AD, settings)
    assert caught.value.__cause__ is failure
    assert page.goto.call_args.kwargs["timeout"] == 1500


def test_listings_cap_counts_residential_records_and_respects_pacing(settings, offline):
    settings = replace(settings, max_listings=1)
    page = page_serving({FIRST_AD: COMMERCIAL, SECOND_AD: RESIDENTIAL})
    records = pap.collect_pap_listings(page, [FIRST_AD, SECOND_AD, THIRD_AD], settings)

    assert [row["url"] for row in records] == [SECOND_AD]
    assert visited(page) == [FIRST_AD, SECOND_AD]
    offline.assert_any_call(settings.listing_delay_seconds)


def test_fetch_pap_returns_ordered_raw_frame_without_writing_or_closing_page(
    settings,
    tmp_path,
    monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    save = Mock(
        side_effect=AssertionError("The PAP collector attempted to export a CSV")
    )
    monkeypatch.setattr(pd.DataFrame, "to_csv", save)
    settings = replace(settings, max_pages=1, max_listings=1)
    search = pap.build_pap_search_url(settings, 1)
    page = page_serving(
        {
            search: cards(FIRST_AD, SECOND_AD),
            FIRST_AD: COMMERCIAL,
            SECOND_AD: RESIDENTIAL,
        }
    )

    frame = pap.fetch_pap(settings, page=page)

    assert isinstance(frame, pd.DataFrame)
    assert frame.columns.tolist() == RAW_COLUMNS
    assert frame["url"].tolist() == [SECOND_AD]
    assert frame["property_type"].tolist() == ["studio"]
    assert frame["price_total_eur"].tolist() == [730.0]
    started = datetime.fromisoformat(frame.attrs["acquisition_started_at"])
    finished = datetime.fromisoformat(frame.attrs["acquisition_finished_at"])
    assert started.utcoffset() == finished.utcoffset() == timedelta(0)
    assert started <= finished
    assert list(tmp_path.iterdir()) == []
    save.assert_not_called()
    page.close.assert_not_called()


@pytest.mark.parametrize("search_body", [EMPTY_SEARCH, cards(FIRST_AD)])
def test_fetch_pap_rejects_empty_or_entirely_nonresidential_results(
    settings, search_body
):
    settings = replace(settings, max_pages=1)
    search = pap.build_pap_search_url(settings, 1)
    page = page_serving({search: search_body, FIRST_AD: COMMERCIAL})

    with pytest.raises(pap.PapCollectionError):
        pap.fetch_pap(settings, page=page)
    page.close.assert_not_called()


def test_detail_failure_after_successful_listing_aborts_the_collection(settings):
    settings = replace(settings, max_pages=1)
    search = pap.build_pap_search_url(settings, 1)
    failure = PlaywrightTimeoutError("last listing failed")
    page = page_serving(
        {search: cards(FIRST_AD, SECOND_AD), FIRST_AD: RESIDENTIAL, SECOND_AD: failure}
    )

    with pytest.raises(pap.PapCollectionError):
        pap.fetch_pap(settings, page=page)
    assert visited(page) == [search, FIRST_AD, SECOND_AD]
    page.close.assert_not_called()


@pytest.fixture
def browser_runtime(monkeypatch):
    manager = MagicMock()
    monkeypatch.setattr(pap, "sync_playwright", lambda: manager)
    chromium = manager.__enter__.return_value.chromium
    browser = chromium.launch.return_value
    context = browser.new_context.return_value
    return manager, chromium, browser, context


def test_unusable_parser_row_cannot_be_published(settings, monkeypatch):
    settings = replace(settings, max_pages=1)
    search = pap.build_pap_search_url(settings, 1)
    page = page_serving({search: cards(FIRST_AD), FIRST_AD: RESIDENTIAL})
    monkeypatch.setattr(pap, "parse_pap_listing", lambda html, url, settings: {})
    with pytest.raises(pap.PapCollectionError, match="without an advertisement"):
        pap.fetch_pap(settings, page=page)


def test_owned_browser_configuration_and_cleanup_on_success(settings, browser_runtime):
    manager, chromium, browser, context = browser_runtime
    settings = replace(
        settings, headless=True, viewport_width=1040, viewport_height=700, max_pages=1
    )
    search = pap.build_pap_search_url(settings, 1)
    context.new_page.return_value = page_serving(
        {search: cards(FIRST_AD), FIRST_AD: RESIDENTIAL}
    )

    assert pap.fetch_pap(settings, use_browser=True)["url"].tolist() == [FIRST_AD]
    assert chromium.launch.call_args.kwargs["headless"] is True
    assert browser.new_context.call_args.kwargs["viewport"] == {
        "width": 1040,
        "height": 700,
    }
    context.close.assert_called_once()
    browser.close.assert_called_once()
    manager.__exit__.assert_called_once()


def test_missing_chromium_reports_install_command_and_original_error(
    settings, browser_runtime
):
    manager, chromium, _, _ = browser_runtime
    failure = PlaywrightError("Executable doesn't exist at the expected cache path")
    chromium.launch.side_effect = failure

    with pytest.raises(
        pap.PapCollectionError, match="uv run playwright install chromium"
    ) as caught:
        pap.fetch_pap(settings, use_browser=True)

    assert caught.value.__cause__ is failure
    assert "launching Chromium" in str(caught.value)
    assert "Executable doesn't exist" in str(caught.value)
    manager.__exit__.assert_called_once()


@pytest.mark.parametrize("stage", ["launch", "context", "page", "navigation"])
def test_owned_browser_resources_closed_on_failure(settings, browser_runtime, stage):
    manager, chromium, browser, context = browser_runtime
    failure = PlaywrightError("browser operation failed")
    if stage == "launch":
        chromium.launch.side_effect = failure
    elif stage == "context":
        browser.new_context.side_effect = failure
    elif stage == "page":
        context.new_page.side_effect = failure
    else:
        search = pap.build_pap_search_url(settings, 1)
        context.new_page.return_value = page_serving({search: failure})

    with pytest.raises(pap.PapCollectionError):
        pap.fetch_pap(settings, use_browser=True)
    if stage in {"page", "navigation"}:
        context.close.assert_called_once()
    if stage != "launch":
        browser.close.assert_called_once()
    manager.__exit__.assert_called_once()
