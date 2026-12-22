"""Collect residential PAP listings with an explicitly configured synchronous browser."""

import json
import logging
import re
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from urllib.parse import quote, unquote, urljoin, urlsplit

import pandas as pd
from bs4 import BeautifulSoup, Comment
from curl_cffi import requests as curl_requests
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page, sync_playwright
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from ..config import PapParsingSettings, PapSettings
from ._pap_listing import PAP_COLUMNS, PapCollectionError, parse_pap_listing

__all__ = ["PapCollectionError", "fetch_pap"]

logger = logging.getLogger(__name__)


def build_pap_search_url(settings: PapSettings, page_number: int) -> str:
    """Build the first search URL or its numbered PAP path variant."""
    if type(page_number) is not int or page_number < settings.first_page:
        raise ValueError(
            "page_number must be an integer at least as large as first_page"
        )
    city_slug = "-".join(settings.city.casefold().split())
    path = settings.search_path_template.format(
        transaction=quote(settings.transaction, safe=""),
        city=quote(city_slug, safe=""),
        department=quote(settings.department, safe=""),
        location_id=quote(settings.location_id, safe=""),
    )
    if page_number != settings.first_page:
        path = f"{path}-{page_number}"
    return urljoin(settings.base_url, path)


def _same_origin(url: str, base: str) -> bool:
    """Compare HTTP origins, including the effective port."""
    if "\\" in url or any(ord(char) < 32 for char in url):
        return False
    try:
        candidate, origin = urlsplit(url), urlsplit(base)
        default_port = 443 if origin.scheme == "https" else 80
        return (
            candidate.scheme == origin.scheme
            and candidate.hostname == origin.hostname
            and candidate.username is None
            and candidate.password is None
            and (candidate.port if candidate.port is not None else default_port)
            == (origin.port if origin.port is not None else default_port)
        )
    except ValueError:
        return False


def _listing_url(href: str, settings: PapSettings) -> str | None:
    """Resolve a same-origin advertisement link and discard its document fragment."""
    try:
        absolute = urljoin(settings.base_url, href)
        if not _same_origin(absolute, settings.base_url):
            return None
        parts = urlsplit(absolute)
    except ValueError:
        return None
    path = unquote(parts.path)
    prefix = settings.parsing.listing_path_prefix
    if (
        not path.startswith(prefix)
        or not path[len(prefix) :].strip("/")
        or "\\" in path
        or any(segment in {".", ".."} for segment in path.split("/"))
    ):
        return None
    return parts._replace(
        netloc=urlsplit(settings.base_url).netloc, fragment=""
    ).geturl()


def _empty_search(soup: BeautifulSoup, parsing: PapParsingSettings) -> bool:
    """Recognize an explicit zero-results message on a search page."""
    for text in soup.find_all(string=True):
        if isinstance(text, Comment) or not parsing.patterns["empty_search"].fullmatch(
            text.strip()
        ):
            continue
        if not any(
            tag.name
            in {
                "script",
                "style",
                "template",
                "noscript",
                "head",
                "footer",
                "nav",
                "aside",
            }
            or tag.has_attr("hidden")
            or str(tag.get("aria-hidden", "")).casefold() == "true"
            or re.search(
                r"(?:display\s*:\s*none|visibility\s*:\s*hidden)",
                str(tag.get("style", "")),
                re.IGNORECASE,
            )
            for tag in text.parents
        ):
            return True
    return False


def _is_ready(soup: BeautifulSoup, search: bool, parsing: PapParsingSettings) -> bool:
    """Require search cards, an explicit empty page, or a nonempty listing heading."""
    if search:
        cards = soup.select(parsing.selectors["search_cards"])
        return (
            all(
                card.select_one(parsing.selectors["listing_link"]) is not None
                for card in cards
            )
            if cards
            else _empty_search(soup, parsing)
        )
    heading = soup.select_one(parsing.selectors["title"])
    return bool(heading and heading.get_text(" ", strip=True))


def _checked_document(
    page: Page, settings: PapSettings, search: bool
) -> tuple[str, BeautifulSoup]:
    """Read the rendered document and detect redirects or an access challenge."""
    if not _same_origin(page.url, settings.base_url):
        raise PapCollectionError("Navigation left the configured PAP origin")
    if not search and _listing_url(page.url, settings) is None:
        raise PapCollectionError(
            "Listing navigation redirected outside the advertisement path"
        )
    html = page.content()
    soup = BeautifulSoup(html, "html.parser")
    parsing = settings.parsing
    blocked = parsing.patterns["blocked"]
    if blocked.search(page.title()) or any(
        blocked.search(tag.get_text(" ", strip=True))
        for tag in soup.select(parsing.selectors["status_headings"])
    ):
        raise PapCollectionError("PAP returned an access restriction or CAPTCHA")
    if soup.select_one(parsing.selectors["challenge_frame"]):
        raise PapCollectionError("PAP returned a verification challenge")
    # Some access interstitials contain only a short instruction, without a heading.
    if any(blocked.fullmatch(text.rstrip(".!… ")) for text in soup.stripped_strings):
        raise PapCollectionError("PAP returned an access restriction or CAPTCHA")
    heading = soup.select_one(parsing.selectors["title"])
    if heading and parsing.patterns["missing_page"].fullmatch(
        heading.get_text(" ", strip=True)
    ):
        raise PapCollectionError("PAP returned a missing-page notice")
    return html, soup


def fetch_page_html(
    page: Page, url: str, settings: PapSettings, *, search: bool = False
) -> str:
    """Navigate once and return the rendered HTML of a ready search or listing page."""
    stage = "search" if search else "listing"
    if not _same_origin(url, settings.base_url) or (
        not search and _listing_url(url, settings) is None
    ):
        raise PapCollectionError(f"Refusing an unexpected {stage} URL")
    timeout = settings.search_timeout_ms if search else settings.listing_timeout_ms
    parsing = settings.parsing
    try:
        response = page.goto(url, wait_until="domcontentloaded", timeout=timeout)
        if response is None:
            raise PapCollectionError(
                f"PAP {stage} navigation returned no HTTP response"
            )
        if not response.ok:
            raise PapCollectionError(
                f"PAP {stage} navigation returned HTTP {response.status}"
            )
        html, soup = _checked_document(page, settings, search)
        if _is_ready(soup, search, parsing):
            return html
        # A dynamically rendered empty result is also a completed search.
        ready = parsing.selectors["title"]
        if search:
            cards = parsing.selectors["search_cards"]
            links = parsing.selectors["listing_link"]
            prefix = json.dumps(
                parsing.pattern_sources["empty_search_prefix"], ensure_ascii=False
            )
            ready = f':is({cards}) :is({links}), :text-matches({prefix}, "i")'
        try:
            page.wait_for_selector(
                ready, state="visible", timeout=settings.selector_timeout_ms
            )
        except PlaywrightTimeoutError as exc:
            # The page can become a challenge while waiting. Inspect its final state.
            _checked_document(page, settings, search)
            raise PapCollectionError(
                f"PAP {stage} content did not become ready"
            ) from exc
        html, soup = _checked_document(page, settings, search)
        if not _is_ready(soup, search, parsing):
            raise PapCollectionError(f"PAP {stage} page lost its expected content")
        return html
    except (PlaywrightError, OSError) as exc:
        raise PapCollectionError(
            f"PAP {stage} navigation failed ({type(exc).__name__})"
        ) from exc


def _checked_html(
    html: str, final_url: str, settings: PapSettings, search: bool
) -> tuple[str, BeautifulSoup]:
    """Validate raw HTTP HTML for redirects, challenges, or missing-page notices."""
    if not _same_origin(final_url, settings.base_url):
        raise PapCollectionError("Navigation left the configured PAP origin")
    if not search and _listing_url(final_url, settings) is None:
        raise PapCollectionError(
            "Listing navigation redirected outside the advertisement path"
        )
    soup = BeautifulSoup(html, "html.parser")
    parsing = settings.parsing
    blocked = parsing.patterns["blocked"]
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    if blocked.search(title) or any(
        blocked.search(tag.get_text(" ", strip=True))
        for tag in soup.select(parsing.selectors["status_headings"])
    ):
        raise PapCollectionError("PAP returned an access restriction or CAPTCHA")
    if soup.select_one(parsing.selectors["challenge_frame"]):
        raise PapCollectionError("PAP returned a verification challenge")
    if any(blocked.fullmatch(text.rstrip(".!… ")) for text in soup.stripped_strings):
        raise PapCollectionError("PAP returned an access restriction or CAPTCHA")
    heading = soup.select_one(parsing.selectors["title"])
    if heading and parsing.patterns["missing_page"].fullmatch(
        heading.get_text(" ", strip=True)
    ):
        raise PapCollectionError("PAP returned a missing-page notice")
    return html, soup


def _fetch_http_html(
    session: curl_requests.Session,
    url: str,
    settings: PapSettings,
    *,
    search: bool = False,
) -> str:
    """Fetch a PAP search or listing page via curl_cffi Chrome impersonation."""
    stage = "search" if search else "listing"
    if not _same_origin(url, settings.base_url) or (
        not search and _listing_url(url, settings) is None
    ):
        raise PapCollectionError(f"Refusing an unexpected {stage} URL")
    timeout_s = (
        settings.search_timeout_ms if search else settings.listing_timeout_ms
    ) / 1000.0
    try:
        response = session.get(url, timeout=timeout_s)
    except Exception as exc:
        raise PapCollectionError(
            f"PAP {stage} HTTP request failed ({type(exc).__name__})"
        ) from exc
    if response.status_code != 200:
        raise PapCollectionError(
            f"PAP {stage} HTTP request returned HTTP {response.status_code}"
        )
    html, soup = _checked_html(response.text, response.url, settings, search)
    if not _is_ready(soup, search, settings.parsing):
        raise PapCollectionError(f"PAP {stage} content was not ready in HTTP response")
    return html


def _collect_via_http(settings: PapSettings) -> tuple[list[dict], datetime, datetime]:
    """Collect PAP URLs and residential listing dicts using a curl_cffi session."""
    started = datetime.now(UTC)
    found: set[str] = set()
    rows: list[dict] = []
    with curl_requests.Session(impersonate="chrome") as session:
        for offset in range(settings.max_pages):
            number = settings.first_page + offset
            if offset:
                time.sleep(settings.search_delay_seconds)
            try:
                html = _fetch_http_html(
                    session,
                    build_pap_search_url(settings, number),
                    settings,
                    search=True,
                )
                links = extract_pap_listing_urls(html, settings)
            except PapCollectionError as exc:
                raise PapCollectionError(f"PAP search page {number}: {exc}") from exc
            if not links:
                logger.info("Search page %d explicitly reports no results", number)
                break
            new_links = set(links) - found
            if not new_links:
                logger.warning(
                    "Search page %d repeated previous listing URLs; stopping pagination",
                    number,
                )
                break
            found.update(new_links)
            logger.info(
                "Search page %d: %d new links, %d repeated, %d total",
                number,
                len(new_links),
                len(links) - len(new_links),
                len(found),
            )
        urls = sorted(found)
        for index, url in enumerate(urls, start=1):
            if index > 1:
                time.sleep(settings.listing_delay_seconds)
            try:
                html = _fetch_http_html(session, url, settings)
                record = parse_pap_listing(html, url, settings)
            except PapCollectionError as exc:
                raise PapCollectionError(
                    f"PAP listing {index} of {len(urls)}: {exc}"
                ) from exc
            if record is None:
                logger.info(
                    "Skipped listing %d outside the selected residential categories",
                    index,
                )
                continue
            rows.append(record)
            logger.info(
                "Parsed listing %d of %d, %d residential rows",
                index,
                len(urls),
                len(rows),
            )
            if len(rows) == settings.max_listings:
                break
    finished = datetime.now(UTC)
    return rows, started, finished


def extract_pap_listing_urls(html: str, settings: PapSettings) -> list[str]:
    """Return unique advertisement URLs from PAP result cards in document order."""
    soup = BeautifulSoup(html, "html.parser")
    parsing = settings.parsing
    cards = soup.select(parsing.selectors["search_cards"])
    if not cards:
        if _empty_search(soup, parsing):
            return []
        raise PapCollectionError(
            "Search page has neither PAP result cards nor an empty-results message"
        )
    urls: dict[str, None] = {}
    repeats = 0
    for card in cards:
        anchor = card.select_one(parsing.selectors["listing_link"])
        href = anchor.get("href") if anchor is not None else None
        if not isinstance(href, str) or not href.strip():
            raise PapCollectionError("PAP result card is missing its link")
        url = _listing_url(href, settings)
        if url is not None:
            if url in urls:
                repeats += 1
            urls[url] = None
    if not urls:
        raise PapCollectionError(
            "Search cards contained no usable PAP advertisement links"
        )
    if repeats:
        logger.info("Skipped %d repeated links within search cards", repeats)
    ignored = len(cards) - len(urls) - repeats
    if ignored:
        logger.warning("Ignored %d unrelated or off-origin search-card links", ignored)
    return list(urls)


def collect_pap_listing_urls(page: Page, settings: PapSettings) -> list[str]:
    """Discover unique candidate URLs across the configured number of search pages."""
    found: set[str] = set()
    for offset in range(settings.max_pages):
        number = settings.first_page + offset
        if offset:
            time.sleep(settings.search_delay_seconds)
        try:
            html = fetch_page_html(
                page, build_pap_search_url(settings, number), settings, search=True
            )
            links = extract_pap_listing_urls(html, settings)
        except PapCollectionError as exc:
            raise PapCollectionError(f"PAP search page {number}: {exc}") from exc
        if not links:
            logger.info("Search page %d explicitly reports no results", number)
            break
        new_links = set(links) - found
        if not new_links:
            raise PapCollectionError(
                f"PAP search page {number}: repeated page, no new listing URLs"
            )
        found.update(new_links)
        logger.info(
            "Search page %d: %d new links, %d repeated, %d total",
            number,
            len(new_links),
            len(links) - len(new_links),
            len(found),
        )
    return sorted(found)


def collect_pap_listings(
    page: Page, urls: list[str], settings: PapSettings
) -> list[dict]:
    """Parse candidates until the residential row limit or the end of the URL list."""
    rows = []
    for index, url in enumerate(urls, start=1):
        if index > 1:
            time.sleep(settings.listing_delay_seconds)
        try:
            html = fetch_page_html(page, url, settings)
            record = parse_pap_listing(html, url, settings)
        except PapCollectionError as exc:
            raise PapCollectionError(
                f"PAP listing {index} of {len(urls)}: {exc}"
            ) from exc
        if record is None:
            logger.info(
                "Skipped listing %d outside the selected residential categories", index
            )
            continue
        rows.append(record)
        logger.info(
            "Parsed listing %d of %d, %d residential rows", index, len(urls), len(rows)
        )
        if len(rows) == settings.max_listings:
            break
    return rows


def fetch_pap(
    settings: PapSettings, *, page: Page | None = None, use_browser: bool = False
) -> pd.DataFrame:
    """Collect a PAP RAW frame; an injected Playwright page remains caller-owned."""
    logger.info(
        "Starting PAP collection for %s (up to %d pages, %d residential listings)",
        settings.city,
        settings.max_pages,
        settings.max_listings,
    )
    try:
        if page is None and not use_browser:
            logger.info("Collecting PAP via curl_cffi (impersonate=chrome)")
            rows, started, finished = _collect_via_http(settings)
        else:
            with ExitStack() as stack:
                if page is None:
                    logger.info("Starting Chromium (headless=%s)", settings.headless)
                    operation = "starting Playwright"
                    try:
                        playwright = stack.enter_context(sync_playwright())
                        operation = "launching Chromium"
                        browser = playwright.chromium.launch(headless=settings.headless)
                        stack.callback(browser.close)
                        operation = "creating the browser context"
                        context = browser.new_context(
                            viewport={
                                "width": settings.viewport_width,
                                "height": settings.viewport_height,
                            }
                        )
                        stack.callback(context.close)
                        operation = "opening the browser page"
                        page = context.new_page()
                    except (PlaywrightError, OSError, RuntimeError) as exc:
                        detail = next(iter(str(exc).splitlines()), type(exc).__name__)
                        raise PapCollectionError(
                            f"Could not initialize Chromium for PAP while {operation}: "
                            f"{type(exc).__name__}: {detail}. "
                            "Check the project Python environment and run "
                            "`uv run playwright install chromium` if browser binaries are missing."
                        ) from exc
                started = datetime.now(UTC)
                urls = collect_pap_listing_urls(page, settings)
                rows = collect_pap_listings(page, urls, settings)
                finished = datetime.now(UTC)
        if not rows:
            raise PapCollectionError(
                "PAP collection produced no usable residential listings"
            )
        frame = pd.DataFrame.from_records(rows, columns=PAP_COLUMNS)
        if frame[["url", "title", "property_type"]].isna().any().any():
            raise PapCollectionError(
                "PAP collection contains a row without an advertisement URL, title or category"
            )
        frame.attrs.update(
            acquisition_started_at=started.isoformat(),
            acquisition_finished_at=finished.isoformat(),
        )
    except PapCollectionError as exc:
        logger.error("PAP collection failed: %s", exc)
        raise
    except (PlaywrightError, OSError) as exc:
        logger.error("Failed to close PAP browser resources")
        raise PapCollectionError("Failed to close PAP browser resources") from exc
    logger.info("Completed PAP collection with %d residential listings", len(frame))
    return frame
