"""Collect Bienici listings using configurable search and request settings.

Return a pandas DataFrame .
"""

import json
import logging
import re
import time
from collections.abc import Iterable
from contextlib import nullcontext
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from rentalmarketmarseille.config import BieniciSettings

__all__ = ["BieniciCollectionError", "BieniciSettings", "fetch_bienici"]

logger = logging.getLogger(__name__)


# HTTP requests and collection errors


class BieniciCollectionError(RuntimeError):
    """Raised when a request fails or the collection returns unusable data."""


def _request_json(
    session: requests.Session,
    url: str,
    params: dict[str, str],
    timeout: float,
    context: str,
) -> Any:
    """Send a GET request and return the decoded JSON response.

    Include the current operation in errors to identify the failed request.
    """
    try:
        response = session.get(
            url, params=params, timeout=timeout, headers={"Accept": "application/json"}
        )
        # Treat unsuccessful HTTP responses as request failures.
        response.raise_for_status()
    except requests.RequestException as exc:
        detail = type(exc).__name__
        if exc.response is not None:
            detail = f"HTTP {exc.response.status_code}"
        raise BieniciCollectionError(f"{context}: request failed ({detail})") from exc
    try:
        return response.json()
    except ValueError as exc:
        raise BieniciCollectionError(f"{context}: invalid JSON") from exc


# Geographic zone lookup


def _matches_zone(
    item: dict[str, Any], postcode: str | None, settings: BieniciSettings
) -> bool:
    """Check whether an API suggestion matches the requested city or district."""
    name = str(item.get("name") or "").strip().casefold()
    city = settings.city.strip().casefold()
    kind = item.get("type")
    if kind is not None and kind != ("city" if postcode is None else "arrondissement"):
        return False
    expected = settings.city_postcode if postcode is None else postcode
    same_city = (
        name == city
        if postcode is None
        else name == city or name.startswith(f"{city} ")
    )
    if (kind is not None or name) and not same_city:
        return False
    if "postalCodes" in item:
        # Current responses carry a list of postal codes and an explicit zone type.
        codes = item["postalCodes"]
        return isinstance(codes, list) and expected in {
            str(code).strip() for code in codes if type(code) in (str, int)
        }
    postal = str(item.get("postalCode") or "").strip()
    if postal:
        return postal == expected
    if postcode is None:
        return same_city
    return same_city and bool(re.search(rf"\b{re.escape(postcode)}\b", name))


def bi_get_marseille_zones(
    session: requests.Session, settings: BieniciSettings
) -> list[str | int]:
    """Find unique Bienici zone IDs for the city or the configured districts.

    Zone IDs are required by the listings endpoint.
    """
    zones: list[str | int] = []
    postcodes = (
        (None,) if settings.city_wide_only else settings.arrondissement_postcodes
    )
    scope = "city-wide" if settings.city_wide_only else "arrondissement"
    logger.info(
        "Looking up %s with %d %s queries", settings.city, len(postcodes), scope
    )
    for postcode in postcodes:
        query = f"{settings.city} {postcode}" if postcode else settings.city
        context = f"Zone lookup for {query}"
        suggestions = _request_json(
            session,
            settings.suggest_url,
            {"q": query},
            settings.suggest_timeout,
            context,
        )
        if not isinstance(suggestions, list):
            raise BieniciCollectionError(f"{context}: expected a list of suggestions")
        for item in suggestions:
            if not isinstance(item, dict):
                raise BieniciCollectionError(f"{context}: expected a suggestion object")
            # Ignore suggestions that do not match the requested area.
            if not _matches_zone(item, postcode, settings):
                continue
            ids = item.get("zoneIds")
            if not isinstance(ids, list) or not ids:
                raise BieniciCollectionError(f"{context}: missing or empty zoneIds")
            for zone_id in ids:
                if type(zone_id) is not int and not (
                    isinstance(zone_id, str) and zone_id.strip()
                ):
                    raise BieniciCollectionError(f"{context}: invalid or empty zone ID")
                if zone_id not in zones:
                    zones.append(zone_id)
            # Use the first matching suggestion for this search.
            break
        else:
            raise BieniciCollectionError(
                f"{context}: no matching {settings.city} suggestion "
                f"among {len(suggestions)} result(s); check the suggestion fields "
                "with the notebook's Bienici diagnostic"
            )
        time.sleep(settings.suggest_delay)
    logger.info(
        "Resolved %s search to %d distinct zone IDs",
        settings.city,
        len(zones),
    )
    return zones


# Listing collection and pagination


def bi_fetch_raw_ads(
    session: requests.Session, zones: list[str | int], settings: BieniciSettings
) -> list[dict[str, Any]]:
    """Retrieve raw listing dictionaries page by page up to max_results.

    The limit applies before duplicate listings are removed.
    """
    if not zones:
        raise BieniciCollectionError("Cannot request listings without zone IDs")
    raw_ads: list[dict[str, Any]] = []
    while len(raw_ads) < settings.max_results:
        # Start at the next uncollected listing and respect the remaining limit.
        offset = len(raw_ads)
        size = min(settings.page_size, settings.max_results - offset)
        # Build the API search filters from the supplied settings.
        filters = {
            "size": size,
            "from": offset,
            "filterType": settings.filter_type,
            "propertyType": list(settings.property_types),
            "zoneIdsByTypes": {"zoneIds": zones},
            "onTheMarket": [settings.on_the_market],
        }
        context = f"Listings at offset {offset}"
        payload = _request_json(
            session,
            settings.ads_url,
            {"filters": json.dumps(filters)},
            settings.ads_timeout,
            context,
        )
        ads = payload.get("realEstateAds") if isinstance(payload, dict) else None
        if not isinstance(ads, list) or not all(isinstance(ad, dict) for ad in ads):
            raise BieniciCollectionError(
                f"{context}: expected realEstateAds to be a list of objects"
            )
        if not ads:
            # An empty first page is treated as an error; later empty pages end pagination.
            if offset == 0:
                raise BieniciCollectionError(
                    f"{context}: empty initial listing response"
                )
            logger.info("Reached the end of the listings at offset %d", offset)
            break
        if len(ads) > size:
            logger.warning(
                "Offset %d returned %d listings for a requested %d",
                offset,
                len(ads),
                size,
            )
        # Do not exceed the requested limit even if the API returns extra listings.
        raw_ads.extend(ads[:size])
        logger.info(
            "Offset %d returned %d listings, %d collected",
            offset,
            len(ads),
            len(raw_ads),
        )
        if len(raw_ads) < settings.max_results:
            time.sleep(settings.page_delay)
    logger.info("Collected %d raw listings", len(raw_ads))
    return raw_ads


# Listing transformation helpers


def bi_optional_boolean(value: object) -> str | None:
    """Convert True and False to Oui and Non; keep unknown values as None."""
    if value is True:
        return "Oui"
    if value is False:
        return "Non"
    return None


def _optional_object(value: Any, field: str) -> dict[str, Any]:
    """Return a nested dictionary, or an empty dictionary when it is missing."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise BieniciCollectionError(f"Expected {field} to be an object")
    return value


# Convert raw listings into tabular data


def bi_flatten_ad(ad: dict[str, Any]) -> dict[str, Any]:
    """Transform one raw API listing into a flat dictionary of standardized fields."""
    # Remove HTML markup from the listing description.
    html = ad.get("description")
    if html is not None and not isinstance(html, str):
        raise BieniciCollectionError("Expected description to be text")
    description = (
        BeautifulSoup(html, "html.parser").get_text(" ", strip=True) if html else None
    )
    blur = _optional_object(ad.get("blurInfo"), "blurInfo")
    # Prefer the approximate position, then the centroid.
    # Fall back to the listing coordinates separately for latitude and longitude.
    position = _optional_object(
        blur.get("position"), "blurInfo.position"
    ) or _optional_object(blur.get("centroid"), "blurInfo.centroid")
    district = _optional_object(ad.get("district"), "district")
    # Combine balcony and terrace into one field while preserving unknown values.
    balcony, terrace = ad.get("hasBalcony"), ad.get("hasTerrace")
    outdoor = None
    if balcony is True or terrace is True:
        outdoor = True
    elif balcony is False and terrace is False:
        outdoor = False
    postal = ad.get("postalCode")

    # Map API field names to the output schema.
    return {
        "source_site": "Bienici",
        "id": ad.get("id"),
        "url": ad.get("url"),
        "title": ad.get("title"),
        "property_type": ad.get("propertyType"),
        "price_total_eur": ad.get("price"),
        "charges_eur": ad.get("charges"),
        "depot_garantie_eur": ad.get("safetyDeposit"),
        "honoraires_eur": ad.get("agencyRentalFee"),
        "surface_m2": ad.get("surfaceArea"),
        "rooms": ad.get("roomsQuantity"),
        "bedrooms": ad.get("bedroomsQuantity"),
        "bathrooms": ad.get("bathroomsQuantity"),
        "floor": ad.get("floor"),
        "city": ad.get("city"),
        "zipcode": str(postal).strip() if postal is not None else None,
        "district": district.get("name"),
        "latitude": position.get("lat")
        if position.get("lat") is not None
        else ad.get("lat"),
        "longitude": position.get("lon")
        if position.get("lon") is not None
        else ad.get("lon"),
        "dpe_class": ad.get("energyClassification"),
        "ges_class": ad.get("greenhouseGazClassification"),
        "heating": ad.get("heating"),
        "is_furnished": bi_optional_boolean(ad.get("isFurnished")),
        "has_elevator": bi_optional_boolean(ad.get("hasElevator")),
        "has_balcony_terrace": bi_optional_boolean(outdoor),
        "has_cellar": bi_optional_boolean(ad.get("hasCellar")),
        "has_parking": bi_optional_boolean(ad.get("hasParking")),
        "raw_text": description or None,
    }


def bi_flatten_ads(raw_ads: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Flatten listings into a DataFrame and remove duplicates with known IDs.

    Keep the first occurrence of each known ID and all listings without an ID.
    """
    seen_ids = set()
    rows = []
    duplicates = 0
    for ad in raw_ads:
        # Only deduplicate listings that have a non-empty ID.
        ad_id = ad.get("id")
        if ad_id is not None and not (isinstance(ad_id, str) and not ad_id.strip()):
            if type(ad_id) not in (str, int):
                raise BieniciCollectionError(
                    "Expected a listing ID to be a string or integer"
                )
            if ad_id in seen_ids:
                duplicates += 1
                continue
            seen_ids.add(ad_id)
        rows.append(bi_flatten_ad(ad))
    logger.info(
        "Kept %d rows with %d distinct known IDs, removed %d duplicates",
        len(rows),
        len(seen_ids),
        duplicates,
    )
    # Preserve the expected columns even when no listings are available.
    if not rows:
        return pd.DataFrame(columns=list(bi_flatten_ad({})))
    frame = pd.DataFrame.from_records(rows)
    # Preserve original ID values, avoiding precision loss from float conversion.
    frame["id"] = pd.Series([row["id"] for row in rows], dtype=object)
    return frame


# Public collection entry point


def fetch_bienici(
    settings: BieniciSettings, *, session: requests.Session | None = None
) -> pd.DataFrame:
    """Collect, transform and validate listings, then return a DataFrame.

    Create and close an HTTP session if none is supplied. Leave a caller-provided
    session open so it can be reused or replaced with a mock during tests.
    """
    logger.info(
        "Starting Bienici collection with a limit of %d raw listings",
        settings.max_results,
    )
    try:
        # Manage only sessions created by this function.
        client_context = requests.Session() if session is None else nullcontext(session)
        with client_context as client:
            # Resolve geographic IDs, then retrieve the matching raw listings.
            zones = bi_get_marseille_zones(client, settings)
            raw_ads = bi_fetch_raw_ads(client, zones, settings)
        frame = bi_flatten_ads(raw_ads)

        # Reject empty collections and rows with no listing data beyond the source label.
        # Treat blank strings as missing values for this check only.
        fields = frame.drop(columns="source_site").replace(r"^\s*$", None, regex=True)
        if fields.empty or fields.isna().all(axis="columns").any():
            raise BieniciCollectionError(
                "Collection contains an empty listing or no usable rows"
            )
    except BieniciCollectionError as exc:
        logger.error("Bienici collection failed: %s", exc)
        raise
    logger.info("Completed Bienici collection with %d rows", len(frame))
    return frame
