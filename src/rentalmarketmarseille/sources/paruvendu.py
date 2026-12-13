"""Collect ParuVendu rental listings using configurable HTTP and HTML parsing settings.

Note on raw_text contamination:
    Each listing record includes `raw_text` populated from
    `soup.get_text(" ", strip=True)[:settings.raw_text_max_chars]` to preserve the
    exact raw extraction schema from `scraping.ipynb`. Because ParuVendu renders
    site-wide navigation menus (e.g. "Accès pro", "Auto-Moto", "Seconde main")
    in the DOM before the listing description, `raw_text` contains leading
    navigation menu text. Downstream feature extraction (such as furnished status)
    therefore targets specific DOM nodes (`div#txtAnnonceTrunc`) rather than
    `raw_text`.
"""

from __future__ import annotations

import logging
import re
import time
import unicodedata
from contextlib import nullcontext
from typing import Any
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

from rentalmarketmarseille.config import ParuvenduSettings

__all__ = [
    "PARUVENDU_COLUMNS",
    "ParuvenduAccessBlockedError",
    "ParuvenduCollectionError",
    "extract_listing_details",
    "fetch_paruvendu",
    "get_characteristic_text",
    "get_energy_grade",
    "get_postal_code",
    "get_yes_no",
    "normalized",
    "postal_code_in_text",
    "pv_collect_urls",
    "pv_fetch_soup",
    "to_euros",
    "to_number",
]

logger = logging.getLogger(__name__)

CHALLENGE_TITLE_TOKENS = (
    "just a moment",
    "cloudflare",
    "access denied",
    "attention required",
    "captcha",
)

PARUVENDU_COLUMNS = [
    "price_total_eur",
    "charges_eur",
    "depot_garantie_eur",
    "honoraires_eur",
    "surface_m2",
    "rooms",
    "bedrooms",
    "zipcode",
    "dpe_class",
    "ges_class",
    "dpe_consumption_kwh_m2_an",
    "ges_emissions_kg_co2_m2_an",
    "is_furnished",
    "has_elevator",
    "has_balcony_terrace",
    "heating",
    "floor",
    "exposure",
    "source_site",
    "url",
    "property_type",
    "raw_text",
]


class ParuvenduCollectionError(RuntimeError):
    """Raised when ParuVendu requests fail or return unusable/incomplete data."""

    def __init__(self, message: str, *, http_status: int | None = None) -> None:
        super().__init__(message)
        self.http_status = http_status


class ParuvenduAccessBlockedError(ParuvenduCollectionError):
    """Raised when ParuVendu serves an anti-bot challenge or blocks access (HTTP 403/429)."""


def normalized(text: Any) -> str:
    """Lowercase, remove accents, and normalize spaces for label comparisons."""
    decomposed = unicodedata.normalize("NFKD", str(text).casefold())
    no_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(no_accents.split())


def to_euros(text: str | None) -> float | None:
    """Convert '1 250,50 €' or '730 € CC' to float without regex."""
    if not text or "€" not in text:
        return None

    amount = text.split("€", 1)[0].strip()
    amount = amount.replace(" ", "").replace("\u00a0", "").replace("\u202f", "")
    amount = amount.replace(".", "").replace(",", ".")

    try:
        return float(amount)
    except ValueError:
        return None


def to_number(text: str | None) -> float | None:
    """Read leading numbers like '75m2 environ', '2 pièces', '1 chambre'."""
    if not text:
        return None

    value = normalized(text).replace(",", ".")
    token: list[str] = []

    for char in value:
        if char.isdigit() or (char == "." and "." not in token):
            token.append(char)
        else:
            break

    if not token:
        return None

    try:
        return float("".join(token))
    except ValueError:
        return None


def get_characteristic_text(soup: BeautifulSoup, name: str) -> str | None:
    """Read a value inside a <li> carrying the requested uppercase label."""
    expected = normalized(name)

    for li in soup.find_all("li"):
        label = li.find("span", class_="uppercase")
        if (
            label is not None
            and normalized(label.get_text(" ", strip=True)) == expected
        ):
            value = li.find("span", class_="text-lg")
            if value is not None:
                return value.get_text(" ", strip=True)

    return None


def get_yes_no(soup: BeautifulSoup, label: str) -> str | None:
    """Return 'Oui' or 'Non' only when the labelled HTML explicitly states it."""
    value = get_characteristic_text(soup, label)
    if value is None:
        return None

    norm = normalized(value)
    if norm in ("oui", "yes"):
        return "Oui"
    if norm in ("non", "no"):
        return "Non"
    return None


def get_energy_grade(soup: BeautifulSoup, label: str) -> str | None:
    """Return a letter A-G only when a labelled property field provides it."""
    value = get_characteristic_text(soup, label)
    if not value:
        return None

    grade = value.strip().upper()
    return grade if len(grade) == 1 and grade in "ABCDEFG" else None


def postal_code_in_text(text: str | None) -> str | None:
    """Return a five-digit postal code explicitly written in the given text."""
    if not text:
        return None

    for word in str(text).replace("(", " ").replace(")", " ").split():
        candidate = word.strip(" ,;:.!?[]{}")
        if len(candidate) == 5 and candidate.isdigit() and candidate != "00000":
            return candidate

    return None


def get_postal_code(soup: BeautifulSoup) -> str | None:
    """Read the postal code from the ad itself, not the search URL."""
    labelled_value = get_characteristic_text(soup, "Code postal")
    postcode = postal_code_in_text(labelled_value)
    if postcode is not None:
        return postcode

    title_text = soup.title.get_text(" ", strip=True) if soup.title else None
    return postal_code_in_text(title_text)


def extract_listing_details(soup: BeautifulSoup) -> dict[str, Any]:
    """Extract property information from a ParuVendu advertisement HTML tree."""
    record: dict[str, Any] = {
        "price_total_eur": None,
        "charges_eur": None,
        "depot_garantie_eur": None,
        "honoraires_eur": None,
        "surface_m2": None,
        "rooms": None,
        "bedrooms": None,
        "zipcode": None,
        "dpe_class": None,
        "ges_class": None,
        "dpe_consumption_kwh_m2_an": None,
        "ges_emissions_kg_co2_m2_an": None,
        "is_furnished": None,
        "has_elevator": None,
        "has_balcony_terrace": None,
        "heating": None,
        "floor": None,
        "exposure": None,
    }

    # 1. RENT (charges included)
    for span in soup.find_all("span", class_="text-4.5xl"):
        text = span.get_text(" ", strip=True)
        if "€" in text and "CC" in text.upper().split():
            record["price_total_eur"] = to_euros(text)
            break

    # 2. FINANCIAL DETAILS
    for detail in soup.find_all("div", class_="opt19_hd_det"):
        label_span = detail.find("span")
        amount_strong = detail.find("strong")
        if label_span is None or amount_strong is None:
            continue

        label = normalized(label_span.get_text(" ", strip=True))
        amount = to_euros(amount_strong.get_text(" ", strip=True))

        if "charges/mois" in label or "charges / mois" in label:
            record["charges_eur"] = amount
        elif "depot" in label and "garantie" in label:
            record["depot_garantie_eur"] = amount
        elif "honoraires" in label:
            record["honoraires_eur"] = amount

    # 3. SURFACE AREA
    surface_text = get_characteristic_text(soup, "Surface")
    if surface_text is None:
        for span in soup.find_all("span", class_="text-lg"):
            text = normalized(span.get_text(" ", strip=True))
            if text and text[0].isdigit() and ("m2" in text or "m²" in text):
                surface_text = text
                break
    record["surface_m2"] = to_number(surface_text)

    # 4. ROOMS AND BEDROOMS
    room_count = to_number(get_characteristic_text(soup, "Nombre de pièces"))
    bedroom_count = to_number(get_characteristic_text(soup, "Nombre de chambres"))
    record["rooms"] = int(room_count) if room_count is not None else None
    record["bedrooms"] = int(bedroom_count) if bedroom_count is not None else None

    # 5. GENERAL INFORMATION (heating, floor, exposure)
    for li in soup.find_all("li"):
        label = li.find("span", class_="uppercase")
        if label is None or normalized(label.get_text(" ", strip=True)) != "general":
            continue

        for value_span in li.find_all("span", class_="text-lg"):
            item = value_span.get_text(" ", strip=True)
            if ":" not in item:
                continue
            key, value = item.split(":", 1)
            key = normalized(key)
            value = value.strip()

            if key == "chauffage":
                record["heating"] = value
            elif key == "etage":
                record["floor"] = value
            elif key == "exposition":
                record["exposure"] = value

    # 6. POSTAL CODE
    record["zipcode"] = get_postal_code(soup)

    # 7. ENERGY PERFORMANCE (DPE & GES)
    dpe_scales = soup.find_all("div", class_="DPE_ng_flex")
    if len(dpe_scales) == 1:
        active_grade = dpe_scales[0].find("span", class_="NoteActive")
        if active_grade is not None:
            letter = active_grade.get_text(" ", strip=True).upper()
            if len(letter) == 1 and letter in "ABCDEFG":
                record["dpe_class"] = letter

    if record["dpe_class"] is None:
        record["dpe_class"] = get_energy_grade(soup, "DPE")

    consumption = soup.find("div", class_="DPE_consEnerTxt")
    if consumption is not None:
        consumption_span = consumption.find("span")
        if consumption_span is not None:
            record["dpe_consumption_kwh_m2_an"] = to_number(
                consumption_span.get_text(" ", strip=True)
            )

    emissions = soup.find("div", class_="DPE_effSerreTxt")
    if emissions is not None:
        emissions_span = emissions.find("span")
        if emissions_span is not None:
            record["ges_emissions_kg_co2_m2_an"] = to_number(
                emissions_span.get_text(" ", strip=True)
            )

    record["ges_class"] = get_energy_grade(soup, "GES")

    # 8. FURNISHED STATUS FROM DESCRIPTION
    description_tag = soup.find("div", id="txtAnnonceTrunc")
    if description_tag is not None:
        description = normalized(description_tag.get_text(" ", strip=True))

        negative_pattern = (
            r"\b(?:non[\s-]+meuble(?:e|s|es)?|"
            r"pas[\s-]+meuble(?:e|s|es)?|"
            r"sans[\s-]+meubles?|"
            r"location[s]?\s+nue[s]?)\b"
        )
        positive_pattern = r"\bmeuble(?:e|s|es)?\b"

        negative_match = re.search(negative_pattern, description)
        positive_matches = list(re.finditer(positive_pattern, description))

        positive_found = any(
            not (
                negative_match is not None
                and negative_match.start() <= match.start()
                and match.end() <= negative_match.end()
            )
            for match in positive_matches
        )

        if negative_match and positive_found:
            record["is_furnished"] = None
        elif negative_match:
            record["is_furnished"] = "Non"
        elif positive_found:
            record["is_furnished"] = "Oui"

    # 9. OPTIONAL FEATURES
    record["has_elevator"] = get_yes_no(soup, "Ascenseur")
    record["has_balcony_terrace"] = get_yes_no(soup, "Balcon / Terrasse")

    return record


def pv_fetch_soup(
    session: requests.Session,
    url: str,
    settings: ParuvenduSettings,
    *,
    context: str = "ParuVendu request",
) -> BeautifulSoup:
    """Download one HTML page, raising an error on HTTP failure or anti-bot challenge."""
    headers = {
        "User-Agent": settings.user_agent,
        "Accept-Language": settings.accept_language,
    }
    try:
        response = session.get(url, timeout=settings.request_timeout, headers=headers)
        if response.status_code in (403, 429):
            raise ParuvenduAccessBlockedError(
                f"{context}: access restricted (HTTP {response.status_code})",
                http_status=response.status_code,
            )
        response.raise_for_status()
    except ParuvenduAccessBlockedError:
        raise
    except requests.RequestException as exc:
        detail = type(exc).__name__
        if exc.response is not None:
            detail = f"HTTP {exc.response.status_code}"
        elif isinstance(exc, requests.Timeout):
            detail = f"{detail}, configured timeout {settings.request_timeout:g}s"
        elif isinstance(
            exc, (requests.exceptions.InvalidURL, requests.exceptions.MissingSchema)
        ):
            detail = f"{detail}, check the configured URL or listing link"
        http_status = (
            exc.response.status_code
            if isinstance(exc, requests.HTTPError) and exc.response is not None
            else None
        )
        raise ParuvenduCollectionError(
            f"{context}: request failed ({detail})", http_status=http_status
        ) from exc

    soup = BeautifulSoup(response.text, "html.parser")
    page_title = soup.title.get_text(" ", strip=True).lower() if soup.title else ""
    if any(token in page_title for token in CHALLENGE_TITLE_TOKENS):
        raise ParuvenduAccessBlockedError(f"{context}: anti-bot challenge page")
    return soup


def pv_collect_urls(
    session: requests.Session, settings: ParuvenduSettings
) -> list[str]:
    """Collect unique rental apartment and house URLs across configured arrondissements."""
    unique: set[str] = set()
    consecutive_failures = 0
    missed_searches: list[ParuvenduCollectionError] = []

    for postcode in settings.arrondissement_postcodes:
        district_urls: set[str] = set()
        for page_number in range(1, settings.pages_per_arrondissement + 1):
            search_url = settings.search_url_template.format(
                postcode=postcode, page=page_number
            )
            logger.info("ParuVendu search: postcode %s, page %d", postcode, page_number)
            try:
                soup = pv_fetch_soup(
                    session,
                    search_url,
                    settings,
                    context=f"Search {postcode} page {page_number}",
                )
            except ParuvenduAccessBlockedError:
                raise
            except ParuvenduCollectionError as exc:
                if page_number >= 2 and exc.http_status == 404:
                    logger.info(
                        "End of pagination for %s at page %d", postcode, page_number
                    )
                    break
                missed_searches.append(exc)
                consecutive_failures += 1
                logger.warning("%s", exc)
                if consecutive_failures >= settings.max_consecutive_failures:
                    raise ParuvenduCollectionError(
                        f"Aborting ParuVendu URL collection after {consecutive_failures} consecutive failures"
                    ) from exc
                break

            consecutive_failures = 0
            page_urls = set()
            for tag in soup.find_all("a", href=True):
                candidate = urljoin(settings.base_url, str(tag["href"]))
                parsed = urlparse(candidate)
                if parsed.netloc not in settings.allowed_hosts:
                    continue
                if parsed.path.startswith(settings.listing_path_prefixes):
                    page_urls.add(candidate.split("?", 1)[0].split("#", 1)[0])

            if not page_urls:
                text_nodes = {
                    normalized(text).rstrip(".!") for text in soup.stripped_strings
                }
                if text_nodes & {
                    "aucune annonce",
                    "aucun resultat",
                    "aucune annonce trouvee",
                }:
                    break
                raise ParuvenduCollectionError(
                    f"Incomplete ParuVendu search: no listing links or empty-results notice "
                    f"for postcode {postcode}, page {page_number}"
                )
            added = len(page_urls - unique)
            logger.info("New listing URLs on %s p.%d: %d", postcode, page_number, added)
            if page_urls <= district_urls:
                break
            district_urls.update(page_urls)
            unique.update(page_urls)
            if settings.max_ads is not None and len(unique) >= settings.max_ads:
                break
            if settings.search_delay > 0:
                time.sleep(settings.search_delay)
        if settings.max_ads is not None and len(unique) >= settings.max_ads:
            break

    if missed_searches:
        raise ParuvenduCollectionError(
            f"Incomplete ParuVendu search: {len(missed_searches)} failed search request(s); "
            f"first failure: {missed_searches[0]}"
        ) from missed_searches[0]
    return sorted(unique)[: settings.max_ads]


def fetch_paruvendu(
    settings: ParuvenduSettings, *, session: requests.Session | None = None
) -> pd.DataFrame:
    """Return all selected ParuVendu listings or raise on incomplete collection.

    Creates and closes an HTTP session if none is supplied; leaves a caller-provided
    session open so tests can inject a mock session.
    """
    logger.info(
        "Starting ParuVendu collection across %d arrondissements (max_ads=%s)",
        len(settings.arrondissement_postcodes),
        settings.max_ads,
    )
    client_context = requests.Session() if session is None else nullcontext(session)
    with client_context as client:
        urls = pv_collect_urls(client, settings)
        if not urls:
            raise ParuvenduCollectionError("No ParuVendu listing URLs were collected")

        selected = urls if settings.max_ads is None else urls[: settings.max_ads]
        records: list[dict[str, Any]] = []
        consecutive_failures = 0
        missed_listings: list[ParuvenduCollectionError] = []

        for index, url in enumerate(selected, start=1):
            logger.info("Fetching ParuVendu listing %d/%d", index, len(selected))
            try:
                soup = pv_fetch_soup(
                    client,
                    url,
                    settings,
                    context=f"Listing {index}/{len(selected)}",
                )
            except ParuvenduAccessBlockedError:
                raise
            except ParuvenduCollectionError as exc:
                missed_listings.append(exc)
                consecutive_failures += 1
                logger.warning("%s", exc)
                if consecutive_failures >= settings.max_consecutive_failures:
                    raise ParuvenduCollectionError(
                        f"Incomplete ParuVendu run: aborted after {consecutive_failures} consecutive listing failures"
                    ) from exc
            else:
                consecutive_failures = 0
                try:
                    record = extract_listing_details(soup)
                except (TypeError, ValueError) as exc:
                    raise ParuvenduCollectionError(
                        f"Incomplete ParuVendu run: listing {index}/{len(selected)} "
                        f"could not be parsed ({type(exc).__name__})"
                    ) from exc
                record["source_site"] = "ParuVendu"
                record["url"] = url
                record["property_type"] = (
                    "maison" if "/location/maison/" in url else "appartement"
                )
                # Preserve raw page text (including leading navigation menu text) up to max_chars.
                record["raw_text"] = soup.get_text(" ", strip=True)[
                    : settings.raw_text_max_chars
                ]
                records.append(record)

            if settings.detail_delay > 0 and index < len(selected):
                time.sleep(settings.detail_delay)

    if missed_listings:
        raise ParuvenduCollectionError(
            f"Incomplete ParuVendu run: {len(missed_listings)} of {len(selected)} "
            f"selected listings failed; first failure: {missed_listings[0]}"
        ) from missed_listings[0]
    if not records:
        raise ParuvenduCollectionError(
            "ParuVendu collection returned zero usable listing records"
        )

    frame = pd.DataFrame.from_records(records, columns=PARUVENDU_COLUMNS)
    fields = frame.drop(
        columns=["source_site", "url", "property_type", "raw_text"]
    ).replace(r"^\s*$", None, regex=True)
    unusable = fields.isna().all(axis="columns")
    if unusable.any():
        raise ParuvenduCollectionError(
            f"Incomplete ParuVendu run: {int(unusable.sum())} of {len(selected)} "
            "selected listings have no extracted property fields"
        )

    logger.info("Completed ParuVendu collection with %d rows", len(frame))
    return frame
