import json
import time
from dataclasses import replace
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from rentalmarketmarseille.sources.bienici import (
    BieniciCollectionError,
    BieniciSettings,
    bi_fetch_raw_ads,
    bi_flatten_ad,
    bi_flatten_ads,
    bi_get_marseille_zones,
    bi_optional_boolean,
    fetch_bienici,
)

# Keys follow the column order of the original Bienici CSV.
EXPECTED_ROW = {
    "source_site": "Bienici",
    "id": "ad-1",
    "url": "https://example.test/annonce/1",
    "title": "Appartement",
    "property_type": "flat",
    "price_total_eur": 850,
    "charges_eur": 45,
    "depot_garantie_eur": 805,
    "honoraires_eur": 400,
    "surface_m2": 54.5,
    "rooms": 3,
    "bedrooms": 2,
    "bathrooms": 1,
    "floor": 0,
    "city": "Marseille",
    "zipcode": "13001",
    "district": "Noailles",
    "latitude": 43.3,
    "longitude": 5.38,
    "dpe_class": "C",
    "ges_class": "B",
    "heating": "individuel",
    "is_furnished": "Non",
    "has_elevator": "Oui",
    "has_balcony_terrace": "Oui",
    "has_cellar": None,
    "has_parking": "Non",
    "raw_text": "Appartement lumineux & calme",
}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject_network(*args, **kwargs):
        pytest.fail("A test attempted a real HTTP request")

    monkeypatch.setattr(requests.Session, "request", reject_network)
    sleep = Mock()
    monkeypatch.setattr(time, "sleep", sleep)
    return sleep


@pytest.fixture
def settings():
    return BieniciSettings(
        suggest_url="https://example.test/suggest",
        ads_url="https://example.test/ads",
        max_results=7,
        page_size=3,
        suggest_timeout=2.5,
        ads_timeout=4,
        suggest_delay=0.25,
        page_delay=0.5,
        city="Marseille",
        postal_code_prefix="130",
        city_postcode="13000",
        valid_arrondissements=tuple(range(1, 17)),
        filter_type="rent",
        property_types=("house", "flat", "loft"),
        on_the_market=True,
    )


@pytest.fixture
def session():
    client = Mock(spec=requests.Session)
    client.headers = {}
    return client


def response(payload):
    result = Mock(spec=requests.Response)
    result.json.return_value = payload
    return result


def zone_responses(settings):
    city = {"name": settings.city, "zoneIds": ["zone-13"]}
    return [
        response([{**city, "postalCode": f"{settings.postal_code_prefix}{i:02d}"}])
        for i in settings.valid_arrondissements
    ]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, "Oui"),
        (False, "Non"),
        (None, None),
        (0, None),
        (1, None),
        ("false", None),
    ],
)
def test_optional_boolean(value, expected):
    assert bi_optional_boolean(value) == expected


def test_flatten_valid_listing():
    ad = {
        "id": "ad-1",
        "url": "https://example.test/annonce/1",
        "title": "Appartement",
        "propertyType": "flat",
        "price": 850,
        "charges": 45,
        "safetyDeposit": 805,
        "agencyRentalFee": 400,
        "surfaceArea": 54.5,
        "roomsQuantity": 3,
        "bedroomsQuantity": 2,
        "bathroomsQuantity": 1,
        "floor": 0,
        "city": "Marseille",
        "postalCode": 13001,
        "district": {"name": "Noailles"},
        "blurInfo": {"position": {"lat": 43.3, "lon": 5.38}},
        "energyClassification": "C",
        "greenhouseGazClassification": "B",
        "heating": "individuel",
        "isFurnished": False,
        "hasElevator": True,
        "hasTerrace": True,
        "hasParking": False,
        "description": "<p>Appartement <b>lumineux</b> &amp; calme</p>",
    }

    assert bi_flatten_ad(ad) == EXPECTED_ROW


def test_missing_optional_fields_and_no_invented_url():
    row = bi_flatten_ad({"id": "ad-1", "description": "<p> </p>"})
    assert row["source_site"] == "Bienici"
    assert row["id"] == "ad-1"
    assert all(
        row[key] is None for key in EXPECTED_ROW if key not in {"source_site", "id"}
    )
    assert bi_flatten_ad({"postalCode": " 01000 "})["zipcode"] == "01000"


@pytest.mark.parametrize(
    ("balcony", "terrace", "expected"),
    [
        (True, True, "Oui"),
        (True, False, "Oui"),
        (False, True, "Oui"),
        (True, None, "Oui"),
        (None, True, "Oui"),
        (False, False, "Non"),
        (False, None, None),
        (None, False, None),
        (None, None, None),
    ],
)
def test_balcony_and_terrace(balcony, terrace, expected):
    row = bi_flatten_ad({"hasBalcony": balcony, "hasTerrace": terrace})
    assert row["has_balcony_terrace"] == expected


@pytest.mark.parametrize(
    ("blur", "expected"),
    [
        ({"position": {"lat": 0, "lon": None}, "centroid": {"lon": 2}}, (0, 5)),
        ({"position": {}, "centroid": {"lat": 3, "lon": 4}}, (3, 4)),
        (None, (43, 5)),
    ],
)
def test_coordinate_fallback(blur, expected):
    row = bi_flatten_ad({"blurInfo": blur, "lat": 43, "lon": 5})
    assert (row["latitude"], row["longitude"]) == expected


def test_deduplication_preserves_order_and_listings_without_ids():
    ads = [
        {"id": "a", "title": "First"},
        {"title": "No ID"},
        {"id": "a", "title": "Duplicate"},
        {"id": None, "title": "Null ID"},
        {"id": "", "title": "Empty ID 1"},
        {"id": "", "title": "Empty ID 2"},
    ]

    frame = bi_flatten_ads(ads)
    assert frame.columns.tolist() == list(EXPECTED_ROW)
    assert frame["title"].tolist() == [
        "First",
        "No ID",
        "Null ID",
        "Empty ID 1",
        "Empty ID 2",
    ]


def test_large_numeric_ids_remain_distinct_alongside_a_missing_id():
    first = 2**53
    frame = bi_flatten_ads([{"id": first}, {"id": first + 1}, {"title": "No ID"}])

    assert frame["id"].iloc[:2].tolist() == [first, first + 1]
    assert pd.isna(frame["id"].iloc[2])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ads_url", "/listings"),
        ("max_results", 0),
        ("page_size", -1),
        ("page_size", 0.5),
        ("suggest_timeout", 0),
        ("ads_timeout", -0.5),
        ("suggest_delay", -0.1),
        ("suggest_delay", float("inf")),
        ("page_delay", -1),
        ("city", " "),
        ("postal_code_prefix", "ABC"),
        ("city_postcode", "13"),
        ("valid_arrondissements", ()),
        ("valid_arrondissements", (0,)),
        ("filter_type", " "),
        ("property_types", ()),
        ("property_types", ("flat", "")),
        ("on_the_market", 1),
    ],
)
def test_invalid_settings(settings, field, value):
    with pytest.raises((TypeError, ValueError)):
        replace(settings, **{field: value})


def test_discovers_all_arrondissements_in_order(session, offline, settings):
    queries = [f"Marseille 130{i:02d}" for i in range(1, 17)]
    session.get.side_effect = [
        response(
            [
                {"name": "Lyon", "zoneIds": ["wrong-city"]},
                {
                    "name": "Marseille 8e",
                    "type": "arrondissement",
                    "postalCodes": ["13008"],
                    "zoneIds": ["wrong-district"],
                },
                {
                    "name": "Marseille",
                    "type": "city",
                    "postalCodes": ["13000"],
                    "zoneIds": ["wrong-scope"],
                },
                {
                    "name": "Marseille 1er",
                    "type": "arrondissement",
                    "postalCodes": ["13001"],
                    "zoneIds": ["shared", 13, "shared"],
                },
            ]
        ),
        *[
            response([{"name": query, "zoneIds": ["shared", query]}])
            for query in queries[1:]
        ],
    ]

    assert bi_get_marseille_zones(session, settings) == ["shared", 13, *queries[1:]]
    for request, query in zip(session.get.call_args_list, queries, strict=True):
        assert request.args == (settings.suggest_url,)
        assert request.kwargs["params"] == {"q": query}
        assert request.kwargs["timeout"] == settings.suggest_timeout
    offline.assert_any_call(settings.suggest_delay)


def test_city_wide_lookup_uses_city_zone_without_district_queries(session, settings):
    settings = replace(settings, city_wide_only=True)
    session.get.return_value = response(
        [
            {"name": "Marseille 1er", "postalCode": "13001", "zoneIds": ["district"]},
            {
                "name": "Marseille",
                "type": "city",
                "postalCodes": ["13000"],
                "zoneIds": ["whole-city"],
            },
        ]
    )
    assert bi_get_marseille_zones(session, settings) == ["whole-city"]
    session.get.assert_called_once()
    assert session.get.call_args.kwargs["params"] == {"q": "Marseille"}


def test_city_wide_lookup_rejects_a_district_only_response(session, settings):
    settings = replace(settings, city_wide_only=True)
    session.get.return_value = response(
        [
            {"name": "Marseille 1er", "postalCode": "13001", "zoneIds": ["district"]},
        ]
    )
    with pytest.raises(
        BieniciCollectionError, match="no matching Marseille suggestion"
    ):
        bi_get_marseille_zones(session, settings)


def test_discovers_configured_city_and_only_selected_arrondissements(session, settings):
    settings = replace(
        settings,
        city="Port-Test",
        postal_code_prefix="045",
        city_postcode="04590",
        valid_arrondissements=(8, 2),
    )
    session.get.side_effect = [
        response([{"name": "Port-Test 04508", "zoneIds": ["eighth"]}]),
        response([{"postalCode": "04502", "zoneIds": ["second"]}]),
    ]

    assert bi_get_marseille_zones(session, settings) == ["eighth", "second"]
    queries = [request.kwargs["params"]["q"] for request in session.get.call_args_list]
    assert queries == ["Port-Test 04508", "Port-Test 04502"]


@pytest.mark.parametrize(
    "suggestion",
    [
        {"name": "Marseille", "postalCode": "13008", "zoneIds": ["wrong"]},
        {"name": "Marseille", "zoneIds": ["city"]},
        {
            "name": "Marseille",
            "type": "city",
            "postalCodes": ["13001"],
            "zoneIds": ["city"],
        },
        {
            "name": "Other 1er",
            "type": "arrondissement",
            "postalCodes": ["13001"],
            "zoneIds": ["other"],
        },
        {
            "name": "Marseille 13001",
            "type": "arrondissement",
            "postalCodes": "13001",
            "zoneIds": ["bad"],
        },
    ],
)
def test_wrong_or_city_wide_suggestion_cannot_resolve_arrondissement(
    session, suggestion, settings
):
    results = zone_responses(settings)
    results[0] = response([suggestion])  # Response to "Marseille 13001".
    session.get.side_effect = results

    with pytest.raises(BieniciCollectionError):
        bi_get_marseille_zones(session, settings)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        [{"name": "Lyon", "zoneIds": ["other"]}],
        {"suggestions": []},
        [None],
        [{"name": "Marseille 1er", "postalCodes": ["13001"], "zoneIds": []}],
        [{"name": "Marseille 1er", "postalCodes": ["13001"], "zoneIds": "zone-13"}],
        [{"name": "Marseille 1er", "postalCodes": ["13001"], "zoneIds": [" "]}],
    ],
)
def test_rejects_missing_or_malformed_zones(session, payload, settings):
    session.get.return_value = response(payload)
    with pytest.raises(BieniciCollectionError):
        bi_get_marseille_zones(session, settings)


def test_partial_zone_discovery_is_an_error(session, settings):
    failure = requests.HTTPError("503")
    failed_response = response(None)
    failed_response.raise_for_status.side_effect = failure
    session.get.side_effect = [*zone_responses(settings)[:6], failed_response]

    with pytest.raises(BieniciCollectionError) as caught:
        fetch_bienici(settings, session=session)

    assert caught.value.__cause__ is failure
    assert all(
        request.args[0] == settings.suggest_url
        for request in session.get.call_args_list
    )


def test_pagination_through_short_page_until_explicit_empty_page(
    session, offline, settings
):
    settings = replace(
        settings,
        max_results=4,
        page_size=2,
        ads_timeout=3,
        page_delay=0.75,
        filter_type="buy",
        property_types=("loft", "flat"),
        on_the_market=False,
    )
    ads = [{"id": "a"}, {"id": "b"}, {"id": "c"}]
    session.get.side_effect = [
        response({"realEstateAds": ads[:2]}),
        response({"realEstateAds": ads[2:]}),
        response({"realEstateAds": []}),
    ]

    assert bi_fetch_raw_ads(session, ["z"], settings) == ads
    for request, (offset, size) in zip(
        session.get.call_args_list, [(0, 2), (2, 2), (3, 1)], strict=True
    ):
        assert request.args == (settings.ads_url,)
        assert request.kwargs["timeout"] == 3
        assert json.loads(request.kwargs["params"]["filters"]) == {
            "size": size,
            "from": offset,
            "filterType": "buy",
            "propertyType": ["loft", "flat"],
            "zoneIdsByTypes": {"zoneIds": ["z"]},
            "onTheMarket": [False],
        }
    offline.assert_any_call(settings.page_delay)


def test_hard_cap_when_server_sends_too_many_results(session, settings):
    settings = replace(settings, max_results=3, page_size=2, page_delay=0)
    ads = [{"id": i} for i in range(5)]
    session.get.side_effect = [
        response({"realEstateAds": ads[:2]}),
        response({"realEstateAds": ads[2:]}),
    ]

    assert bi_fetch_raw_ads(session, ["z"], settings) == ads[:3]
    sizes = [
        json.loads(request.kwargs["params"]["filters"])["size"]
        for request in session.get.call_args_list
    ]
    assert sizes == [2, 1]


@pytest.mark.parametrize(
    "payload",
    [[], {}, {"realEstateAds": None}, {"realEstateAds": {}}, {"realEstateAds": [None]}],
)
def test_malformed_page_is_never_an_end_of_pagination(session, payload, settings):
    session.get.side_effect = [
        response({"realEstateAds": [{"id": "a"}]}),
        response(payload),
    ]
    with pytest.raises(BieniciCollectionError):
        bi_fetch_raw_ads(session, ["z"], replace(settings, page_size=1, max_results=2))


@pytest.mark.parametrize("failure_kind", ["http", "connection", "timeout", "json"])
def test_listing_failures_preserve_cause(session, failure_kind, settings):
    page = response(None)
    session.get.return_value = page
    if failure_kind == "http":
        failure = requests.HTTPError("403")
        page.raise_for_status.side_effect = failure
    elif failure_kind == "json":
        failure = json.JSONDecodeError("Invalid JSON", "", 0)
        page.json.side_effect = failure
    else:
        failure = (
            requests.Timeout()
            if failure_kind == "timeout"
            else requests.ConnectionError()
        )
        session.get.side_effect = failure

    with pytest.raises(BieniciCollectionError) as caught:
        bi_fetch_raw_ads(session, ["z"], settings)

    assert caught.value.__cause__ is failure


def test_public_collection_returns_dataframe_without_writing_files(
    session, tmp_path, monkeypatch, settings
):
    monkeypatch.chdir(tmp_path)
    save = Mock(side_effect=AssertionError("Collector attempted to export a CSV"))
    monkeypatch.setattr(pd.DataFrame, "to_csv", save)
    session.get.side_effect = [
        *zone_responses(settings),
        response(
            {"realEstateAds": [{"id": "ad-1", "title": "First"}, {"title": "No ID"}]}
        ),
        response({"realEstateAds": [{"id": "ad-1", "title": "Duplicate"}]}),
    ]

    frame = fetch_bienici(
        replace(settings, page_size=2, max_results=3), session=session
    )

    assert isinstance(frame, pd.DataFrame)
    assert frame.columns.tolist() == list(EXPECTED_ROW)
    assert frame["title"].tolist() == ["First", "No ID"]
    assert list(tmp_path.iterdir()) == []
    save.assert_not_called()
    session.close.assert_not_called()


def test_public_collection_closes_its_own_session_on_failure(monkeypatch, settings):
    close = Mock()
    monkeypatch.setattr(requests.Session, "get", Mock(return_value=response([])))
    monkeypatch.setattr(requests.Session, "close", close)

    with pytest.raises(BieniciCollectionError):
        fetch_bienici(settings)

    close.assert_called_once()


def test_public_collection_requires_explicit_settings(session):
    with pytest.raises(TypeError):
        fetch_bienici(session=session)
    session.get.assert_not_called()


@pytest.mark.parametrize(
    "ads", [[], [{}], [{"description": "<p> </p>"}], [{"title": "Valid"}, {}]]
)
def test_public_collection_requires_usable_listings(session, ads, settings):
    session.get.side_effect = [
        *zone_responses(settings),
        response({"realEstateAds": ads}),
    ]
    with pytest.raises(BieniciCollectionError):
        fetch_bienici(replace(settings, max_results=max(1, len(ads))), session=session)


def test_public_collection_rejects_failure_after_successful_page(session, settings):
    failure = requests.Timeout("second page timed out")
    session.get.side_effect = [
        *zone_responses(settings),
        response({"realEstateAds": [{"id": "a"}]}),
        failure,
    ]
    with pytest.raises(BieniciCollectionError) as caught:
        fetch_bienici(replace(settings, page_size=1, max_results=2), session=session)

    assert caught.value.__cause__ is failure
