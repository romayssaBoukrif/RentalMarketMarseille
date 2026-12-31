"""Offline checks for the market filters and the Streamlit entry point."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from rentalmarketmarseille.kpis import (
    DEFAULT_MIN_GROUP_SIZE,
    DPE_ORDER,
    PROPERTY_TYPE_ORDER,
    ZONE_ORDER,
    compute_dpe_fg_share,
    compute_headline_kpis,
    summarize_by_arrondissement,
    summarize_by_portal,
    summarize_by_property_type,
    summarize_by_zone,
    summarize_dpe_distribution,
)

ENTRY_POINT = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def overview(monkeypatch):
    monkeypatch.syspath_prepend(str(ENTRY_POINT.parent))
    import market_overview

    return market_overview


@pytest.fixture
def listings():
    return pd.DataFrame(
        {
            "source_site": ["bienici", "pap", "paruvendu", "bienici", "pap", "bienici"],
            "urban_zone": [
                ZONE_ORDER[2],
                ZONE_ORDER[2],
                ZONE_ORDER[0],
                ZONE_ORDER[0],
                ZONE_ORDER[2],
                None,
            ],
            "arrondissement": [1, 1, 8, 8, 4, None],
            "property_type_label": [
                PROPERTY_TYPE_ORDER[0],
                "T2",
                "T3",
                "T2",
                "T2",
                None,
            ],
            "surface_m2": [20.0, 30.0, 50.0, 40.0, 35.0, 60.0],
            "price_total_eur": [400, 600, 1000, 800, 700, 900],
            "price_per_m2": [20, 20, 20, 20, 20, 15],
            "is_furnished_binary": [1, 0, None, 1, None, 0],
            "dpe_class": ["F", "A", None, "G", "invalid", "B"],
        },
        index=[10, 20, 30, 40, 50, 60],
    )


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({}, [10, 20, 30, 40, 50, 60]),
        ({"sources": ["pap"]}, [20, 50]),
        ({"zones": [ZONE_ORDER[0]]}, [30, 40]),
        ({"arrondissements": [1, 4]}, [10, 20, 50]),
        ({"property_types": ["T2"]}, [20, 40, 50]),
        ({"surface_range": (30, 40)}, [20, 40, 50]),
        ({"surface_range": (35, 35)}, [50]),
        ({"furnishing": "furnished"}, [10, 40]),
        ({"furnishing": "unfurnished"}, [20, 60]),
        ({"furnishing": "unknown"}, [30, 50]),
        (
            {
                "property_types": ["Unknown"],
                "arrondissements": ["Unknown"],
                "zones": ["Unknown"],
            },
            [60],
        ),
        ({"sources": []}, []),
        ({"sources": ["pap"], "arrondissements": [8]}, []),
    ],
)
def test_independent_filter_selections(overview, listings, filters, expected):
    original = listings.copy(deep=True)
    result = overview.filter_listings(listings, **filters)
    assert result.index.tolist() == expected
    result["price_total_eur"] = 0
    pd.testing.assert_frame_equal(listings, original)


def test_combined_filters_drive_headlines_and_sample_flags(overview, listings):
    selected = overview.filter_listings(
        listings,
        sources=["bienici", "pap"],
        zones=[ZONE_ORDER[2]],
        arrondissements=[1],
        property_types=["Studio / T1", "T2"],
        surface_range=(20, 30),
        furnishing="all",
    )
    stats = compute_headline_kpis(selected)
    assert stats.listing_count == 2
    assert stats.median_rent_eur == 500
    assert stats.median_surface_m2 == 25
    assert stats.median_price_per_m2 == 20
    assert compute_dpe_fg_share(selected)["fg_share_of_known_pct"] == 50
    groups = summarize_by_arrondissement(selected)
    assert groups["listing_count"].tolist() == [2] + [0] * 15
    assert not groups["meets_min_sample"].any()
    assert overview.filter_listings(pd.DataFrame()).empty


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.syspath_prepend(str(ENTRY_POINT.parent))
    published = tmp_path / "published"
    published.mkdir()

    def start(frame, **overrides):
        parquet = published / "marseille_analysis_ready.parquet"
        frame.to_parquet(parquet, index=False)
        metadata = {
            "run_id": "test-run",
            "status": "success",
            "mode": "scheduled",
            "published_at": "2026-12-05T05:17:00+00:00",
            "dataset_fingerprint": hashlib.sha256(parquet.read_bytes()).hexdigest(),
            "sources": {
                "pap": {"mode": "frozen", "row_count": 2},
                "bienici": {"mode": "live", "row_count": 3},
            },
        }
        metadata.update(overrides)
        (published / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        app = AppTest.from_file(str(ENTRY_POINT), default_timeout=30).run()
        assert not app.exception
        return app

    return start


def test_overview_updates_and_resets_without_reloading(
    dashboard, listings, monkeypatch
):
    app = dashboard(listings)
    assert not app.error
    assert len(app.get("plotly_chart")) == 2
    assert [card.label for card in app.metric] == [
        "Advertisements",
        "Median rent / month",
        "Median rent / m²",
        "Median surface",
        "DPE :orange[F] / :red[G] share",
    ]
    assert not app.sidebar.number_input
    assert all(
        "budget" not in column.lower() and "afford" not in column.lower()
        for table in app.dataframe
        for column in table.value.columns
    )
    assert [card.value for card in app.metric] == [
        "6",
        "750.00 €",
        "20.00 €",
        "37.5 m²",
        "50.0%",
    ]
    assert any(
        "DPE F/G: 2 of 4 eligible" in caption.value and "33.3%" in caption.value
        for caption in app.caption
    )
    assert any("fewer than" in warning.value for warning in app.warning)
    assert any(
        "snapshot" in caption.value and "dwelling" in caption.value
        for caption in app.caption
    )
    assert [item.value for item in app.sidebar.markdown] == [
        "**Dataset:** Published  \n**Data mode:** Scheduled  \n**Published:** 05 Dec 2026"
    ]
    assert [item.value for item in app.sidebar.caption] == ["Location", "Property"]
    monkeypatch.setattr(
        pd, "read_parquet", lambda *args, **kwargs: pytest.fail("Cache miss")
    )
    app.sidebar.multiselect(key="market_source_site").select("pap").run()
    assert not app.exception
    assert [card.value for card in app.metric] == [
        "2",
        "650.00 €",
        "20.00 €",
        "32.5 m²",
        "0.0%",
    ]
    assert app.dataframe[0].value["Ads"].sum() == 2
    assert app.dataframe[0].value["Rent (\u20ac/month)"].isna().all()
    assert app.dataframe[0].proto.placeholder == "N/A"
    portals = summarize_by_portal(listings.loc[listings["source_site"] == "pap"])
    assert portals["listing_count"].tolist() == [0, 2, 0]
    assert not portals["meets_min_sample"].any()
    assert portals["share_of_listings_pct"].tolist() == [0, 100, 0]
    assert any("Small selection" in warning.value for warning in app.warning)
    app.sidebar.multiselect(key="market_arrondissement").select(8).run()
    assert not app.exception
    assert app.metric[0].value == "0"
    assert all(card.value == "N/A" for card in app.metric[1:])
    assert "No advertisements match" in app.info[0].value
    assert not app.get("plotly_chart")
    app.sidebar.button(key="reset_filters").click().run()
    assert not app.exception
    assert app.metric[0].value == "6"
    assert app.metric[-1].value == "50.0%"


def test_filtered_charts_and_tables_use_the_same_eligible_ads(
    overview, dashboard, listings
):
    listings.loc[40, ["price_total_eur", "price_per_m2"]] = [880, 22]
    sample = pd.concat([listings] * DEFAULT_MIN_GROUP_SIZE, ignore_index=True)
    app = dashboard(sample)
    app.sidebar.multiselect(key="market_source_site").select("bienici")
    app.sidebar.multiselect(key="market_urban_zone").select(ZONE_ORDER[0])
    app.sidebar.multiselect(key="market_arrondissement").select(8)
    app.sidebar.multiselect(key="market_property_type_label").select("T2")
    app.sidebar.slider[0].set_range(35.0, 40.0)
    app.sidebar.selectbox[0].select("Furnished")
    with patch.object(
        overview.st, "plotly_chart", wraps=overview.st.plotly_chart
    ) as charts:
        app.run()
    assert not app.exception
    assert [card.value for card in app.metric] == [
        str(DEFAULT_MIN_GROUP_SIZE),
        "880.00 €",
        "22.00 €",
        "40.0 m²",
        "100.0%",
    ]
    assert len(app.dataframe) == 1
    for table in app.dataframe:
        rows = table.value
        assert rows["Ads"].sum() == DEFAULT_MIN_GROUP_SIZE
        observed = rows.loc[rows["Ads"] > 0]
        assert observed["Rent (€/month)"].tolist() == [880]
        assert observed["Price (€/m²)"].tolist() == [22]

    figures = {call.kwargs["key"]: call.args[0] for call in charts.call_args_list}
    assert set(figures) == {"market_chart_surface_band", "market_furnishing_zones"}
    rents, prices = figures["market_chart_surface_band"].data
    index = list(rents.x).index("25-40")
    assert sum(rents.customdata) == rents.customdata[index] == DEFAULT_MIN_GROUP_SIZE
    assert rents.y[index] == 880 and prices.y[index] == 22
    assert all(pd.isna(v) for i, v in enumerate(rents.y) if i != index)
    sizes_no, sizes_yes, prices_no, prices_yes = figures["market_furnishing_zones"].data
    assert sizes_yes.x[0] == 40 and prices_yes.x[0] == 22
    assert sizes_yes.customdata[0] == DEFAULT_MIN_GROUP_SIZE
    assert all(pd.isna(v) for v in (*sizes_no.x, *prices_no.x))

    selected = sample.loc[sample["price_total_eur"].eq(880)]
    for summary in (
        summarize_by_arrondissement(selected),
        summarize_by_zone(selected),
        summarize_by_property_type(selected),
        summarize_by_portal(selected),
        summarize_dpe_distribution(selected)[0],
    ):
        assert summary["listing_count"].sum() == DEFAULT_MIN_GROUP_SIZE
        assert summary.loc[summary["meets_min_sample"], "median_rent_eur"].tolist() == [
            880
        ]
        assert summary.loc[
            summary["meets_min_sample"], "median_price_per_m2"
        ].tolist() == [22]
    assert tuple(summarize_dpe_distribution(selected)[0]["dpe_grade"]) == DPE_ORDER


def test_ineligible_ad_does_not_inflate_counts_or_dpe_denominator(dashboard, listings):
    listings.loc[10, "price_total_eur"] = 0
    app = dashboard(listings)
    assert app.metric[0].value == "5"
    assert app.metric[-1].value == "33.3%"
    assert any("DPE F/G: 1 of 3 eligible" in item.value for item in app.caption)
    assert app.dataframe[-1].value["Ads"].sum() == 5


def test_unknown_furnishing_and_no_known_grades(dashboard, listings):
    app = dashboard(listings)
    app.sidebar.selectbox[0].select("Unknown").run()
    assert not app.exception
    assert app.metric[0].value == "2"
    assert app.metric[-1].value == "N/A"
    assert any("100.0%" in caption.value for caption in app.caption)
    app.sidebar.slider[0].set_range(35.0, 35.0).run()
    assert not app.exception
    assert app.metric[0].value == "1"


def test_minimum_sample_and_single_surface(dashboard, listings):
    sample = pd.concat([listings.iloc[[0]]] * DEFAULT_MIN_GROUP_SIZE, ignore_index=True)
    app = dashboard(sample)
    assert not app.sidebar.slider
    assert app.dataframe[-1].value.loc[0, "Rent (€/month)"] == 400
    assert app.dataframe[-1].value.loc[0, "Sample"] == "Sufficient"


@pytest.mark.parametrize(
    ("mode", "sources", "expected"),
    [
        ("frozen", {}, "Frozen"),
        ("live", {}, "Live"),
        ("scheduled", {"pap": {"mode": "frozen"}}, "Scheduled"),
        ("scheduled", {}, "Scheduled"),
    ],
)
def test_sidebar_publication_summary(dashboard, listings, mode, sources, expected):
    app = dashboard(
        listings.iloc[:0],
        mode=mode,
        sources=sources,
        published_at=None,
        finished_at="2026-06-15T12:30:00Z",
    )
    assert app.sidebar.markdown[0].value == (
        f"**Dataset:** Published  \n**Data mode:** {expected}  \n**Completed:** 15 Jun 2026"
    )


def test_empty_publication(dashboard, listings):
    app = dashboard(listings.iloc[:0])
    assert "no advertisements" in app.info[0].value
    assert not app.get("plotly_chart")


def test_missing_categories_are_selectable_and_counted(dashboard, listings):
    app = dashboard(listings)
    app.sidebar.multiselect(key="market_urban_zone").select("Unknown")
    app.sidebar.multiselect(key="market_property_type_label").select("Unknown").run()
    assert not app.exception
    assert app.metric[0].value == "1"
    assert app.dataframe[0].value["Ads"].sum() == 1
    assert all(
        widget.value == ["Unknown"]
        for widget in app.sidebar.multiselect
        if widget.key in ("market_urban_zone", "market_property_type_label")
    )
    assert any("Unknown furnishing" in item.value for item in app.caption)


def test_fingerprint_mismatch_stops_before_rendering(dashboard, listings, tmp_path):
    app = dashboard(listings)
    metadata_file = tmp_path / "published" / "metadata.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    metadata["dataset_fingerprint"] = "0" * 64
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
    app.run()
    assert not app.exception
    assert "fingerprint" in app.error[0].value.lower()
    assert not app.metric and not app.get("plotly_chart")
