"""Parse the visible text of PAP's residential listing pages."""

import re

from bs4 import BeautifulSoup

from rentalmarketmarseille.config import PapParsingSettings, PapSettings

PAP_COLUMNS = (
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
)


class PapCollectionError(RuntimeError):
    """A PAP search or listing could not be collected reliably."""


def _property_type(title: str, parsing: PapParsingSettings) -> str | None:
    """Read the first property category from the heading, preserving commercial exclusions."""
    words = parsing.patterns["category_token"].findall(title.casefold())
    tokens = set(words)
    if any(tokens.issuperset(group) for group in parsing.title_exclusions):
        return None
    for word in words:
        if word in parsing.non_residential:
            return None
        category = parsing.aliases.get(word, word)
        if category in parsing.residential:
            return category
    return None


def _euro_value(match: re.Match[str] | None) -> float | None:
    """Read a matched euro amount with French thousands and decimal separators."""
    if match is None:
        return None
    whole = re.sub(r"[.\s]", "", match[1])
    return float(f"{whole}.{match[2] or '0'}")


def _furnished(text: str, parsing: PapParsingSettings) -> str | None:
    """Recognize the worker's explicit French furnished and unfurnished phrases."""
    if parsing.patterns["unfurnished"].search(text):
        return "Non"
    if parsing.patterns["furnished"].search(text):
        return "Oui"
    return None


def _equipment_flags(
    text: str, parsing: PapParsingSettings
) -> tuple[str | None, str | None]:
    """Read elevator and combined outdoor-space flags from explicit equipment mentions."""
    text = parsing.patterns["unknown_equipment"].sub(" ", text.casefold())
    equipment = parsing.patterns["equipment"]
    negated = parsing.patterns["negated_equipment"]
    absent = {
        word.removesuffix("s")
        for phrase in negated.finditer(text)
        for word in equipment.findall(phrase[0])
    }
    positive_text = negated.sub(" ", text)
    present = {word.removesuffix("s") for word in equipment.findall(positive_text)}

    elevator = None
    if "ascenseur" in present:
        elevator = "Oui"
    elif "ascenseur" in absent:
        elevator = "Non"
    outdoor = None
    if {"balcon", "terrasse"} & present:
        outdoor = "Oui"
    elif {"balcon", "terrasse"} <= absent:
        outdoor = "Non"
    return elevator, outdoor


def parse_pap_listing(
    html: str, url: str, settings: PapSettings
) -> dict[str, str | int | float | None] | None:
    """Return a RAW listing or skip a title outside the configured residential categories."""
    parsing = settings.parsing
    patterns = parsing.patterns
    selector = parsing.selectors["title"]
    soup = BeautifulSoup(html, "html.parser")
    heading = soup.select_one(selector)
    title = heading.get_text(" ", strip=True) if heading else ""
    if not title:
        raise PapCollectionError(
            f"Listing detail page has no non-empty title matching {selector!r}"
        )
    category = _property_type(title, parsing)
    if category is None or category not in settings.property_types:
        return None

    text = soup.get_text(" ", strip=True)
    surface = patterns["surface"].search(text)
    rooms = patterns["rooms"].search(text)
    bedrooms = patterns["bedrooms"].search(text)
    # Keep the first printed postcode matching the worker's prefix rule. The
    # shared arrondissement selection is a downstream bound, not a RAW filter.
    postcode = settings.postcode_pattern.search(text)
    dpe = patterns["dpe"].search(text)
    ges = patterns["ges"].search(text)
    elevator, outdoor = _equipment_flags(text, parsing)

    return {
        "source_site": "PAP",
        "url": url,
        "title": title,
        "property_type": category,
        "price_total_eur": _euro_value(patterns["euro"].search(text)),
        "surface_m2": float(surface[1].replace(",", ".")) if surface else None,
        "rooms": int(rooms[1]) if rooms else None,
        "bedrooms": int(bedrooms[1]) if bedrooms else None,
        "zipcode": postcode[0] if postcode else None,
        "charges_eur": _euro_value(patterns["charges"].search(text)),
        "depot_garantie_eur": _euro_value(patterns["deposit"].search(text)),
        "dpe_class": dpe[1].upper() if dpe else None,
        "ges_class": ges[1].upper() if ges else None,
        "is_furnished": _furnished(text, parsing),
        "has_elevator": elevator,
        "has_balcony_terrace": outdoor,
        "raw_text": text[: parsing.max_text_length],
        # Historical project assumption for person-to-person PAP rentals.
        "honoraires_eur": 0,
    }
