"""Offline rental budget checks using the same publication fixture as the market view."""

from unittest.mock import patch

import pandas as pd
import pytest
import streamlit as st
from test_market_overview import dashboard as dashboard  # noqa: PLC0414 - Shared pytest fixture.

from rentalmarketmarseille.kpis import (
    DEFAULT_MIN_GROUP_SIZE,
    PROPERTY_TYPE_ORDER,
    ZONE_ORDER,
    ZONE_SHORT_LABELS,
)


@pytest.fixture
def listings():
    studio, t2, t3, t4 = PROPERTY_TYPE_ORDER
    south, east = ZONE_ORDER[:2]
    return pd.DataFrame(
        {
            "price_total_eur": [800, 600, 700, 1100, 900, 450, None, 750, 600],
            "property_type_label": [studio, t2, t2, t2, t4, t3, t2, None, t3],
            "urban_zone": [south, south, south, south, east, east, south, south, None],
            "is_furnished_binary": [1, 0, None, 1, 0, 1, 0, None, None],
            "deposit_eur": [0, 600, 700, 2200, 900, 900, None, 2250, 1800],
            "agency_fees_eur": [0, 0, None, 0, 0, 0, 0, 0, 0],
            "upfront_move_in_cost_eur": [
                800,
                1200,
                None,
                3300,
                1800,
                1350,
                None,
                3000,
                2400,
            ],
            "surface_m2": 40.0,
            "price_per_m2": 20.0,
            "source_site": "pap",
            "arrondissement": 8,
            "dpe_class": "D",
        },
        index=range(10, 19),
    )


def run_with_charts(app):
    with patch.object(st, "plotly_chart", wraps=st.plotly_chart) as charts:
        app.run()
    assert not app.exception and not app.error
    return {call.kwargs["key"]: call.args[0] for call in charts.call_args_list}


def open_rental(app):
    app.sidebar.button(key="nav_Rental Affordability").click()
    return run_with_charts(app)


def test_navigation_budget_boundary_and_cache(dashboard, listings, monkeypatch):
    app = dashboard(listings)
    assert [button.label for button in app.sidebar.button[:3]] == [
        "Market Overview",
        "Rental Affordability",
        "Adjusted Rental Prices",
    ]
    assert app.title[0].value == "Market Overview"
    assert not app.sidebar.radio
    assert len(app.get("plotly_chart")) == 2 and len(app.metric) == 5
    assert not app.sidebar.slider
    monkeypatch.setattr(
        pd, "read_parquet", lambda *args, **kwargs: pytest.fail("Dataset reloaded")
    )
    charts = open_rental(app)
    assert not app.sidebar.multiselect and not app.dataframe
    assert list(charts) == ["rental_zones", "rental_move_in"]
    slider = app.sidebar.slider(key="rental_budget")
    assert (slider.min, slider.max, slider.step, slider.value) == (400, 2000, 50, 800)
    assert app.sidebar.selectbox(key="rental_property_type").options == [
        "All",
        *PROPERTY_TYPE_ORDER,
    ]
    assert app.sidebar.selectbox(key="rental_furnishing").options == [
        "All",
        "Furnished",
        "Unfurnished",
    ]
    zones = charts["rental_zones"]
    assert zones.data[0].x[0] == 25
    assert list(zones.data[0].customdata[0]) == [1, 4]
    assert zones.data[-1].text[0] == "75.0%"
    slider.set_value(750)
    updated = run_with_charts(app)["rental_zones"]
    assert updated.data[0].x[0] == 0
    assert updated.data[-1].text[0] == "50.0%"
    assert list(updated.data[0].customdata[0]) == [0, 4]
    app.sidebar.button(key="reset_filters").click().run()
    assert app.sidebar.slider(key="rental_budget").value == 800
    app.sidebar.button(key="nav_Market Overview").click().run()
    assert not app.exception and len(app.get("plotly_chart")) == 2
    assert app.metric[0].value == "8"
    assert all(widget.key != "rental_budget" for widget in app.sidebar.slider)


def test_zone_composition_and_empty_zones(dashboard, listings):
    chart = open_rental(dashboard(listings))["rental_zones"]
    *bars, labels = chart.data
    assert [bar.name for bar in bars] == [*PROPERTY_TYPE_ORDER, "Over budget"]
    assert list(bars[0].y) == [ZONE_SHORT_LABELS[zone] for zone in ZONE_ORDER]
    assert chart.layout.barmode == "stack" and chart.layout.barnorm == "percent"
    assert all(bar.orientation == "h" for bar in bars)
    # Two affordable T2s among four zone ads, although two of the three T2s fit.
    assert bars[1].x[0] == 50
    assert list(bars[1].customdata[0]) == [2, 4]
    assert [bar.x[0] for bar in bars] == [25, 50, 0, 0, 25]
    assert [bar.x[1] for bar in bars] == [0, 0, 50, 0, 50]
    for index in (0, 1):
        assert sum(bar.x[index] for bar in bars) == pytest.approx(100)
    for index in (2, 3, 4):
        assert all(bar.x[index] is None for bar in bars)
        assert labels.text[index] == "N/A"
    assert "Share of zone" in bars[1].hovertemplate
    assert all("customdata[1]" in bar.hovertemplate for bar in bars)


@pytest.mark.parametrize(
    ("kind", "status", "eligible", "affordable", "label"),
    [
        ("All", "All", 4, 3, "75.0%"),
        ("All", "Furnished", 2, 1, "50.0%"),
        ("All", "Unfurnished", 1, 1, "100.0%"),
        ("T2", "All", 3, 2, "66.7%"),
        ("T2", "Furnished", 1, 0, "0.0%"),
        ("T2", "Unfurnished", 1, 1, "100.0%"),
        ("T4+", "Furnished", 0, 0, "N/A"),
    ],
)
def test_filters_change_zone_denominators(
    dashboard, listings, kind, status, eligible, affordable, label
):
    app = dashboard(listings)
    open_rental(app)
    app.sidebar.selectbox(key="rental_property_type").select(kind)
    app.sidebar.selectbox(key="rental_furnishing").select(status)
    figure = run_with_charts(app)["rental_zones"]
    *bars, totals = figure.data
    assert bars[0].customdata[0][1] == eligible
    assert sum(bar.customdata[0][0] for bar in bars[:-1]) == affordable
    assert totals.text[0] == label
    if not eligible:
        assert all(value == "N/A" for value in totals.text)
        assert any("No eligible" in item.value for item in app.info)


def test_move_in_population_and_per_listing_medians_are_independent(
    dashboard, listings
):
    frame = pd.concat([listings] * DEFAULT_MIN_GROUP_SIZE, ignore_index=True)
    before = frame.copy(deep=True)
    app = dashboard(frame)
    charts = open_rental(app)
    costs = charts["rental_move_in"]
    bar = costs.data[0]
    # Furnished ratios are 1, 3 and 3. Median cost / median rent would give 1.6875.
    assert list(bar.x) == [2, 3]
    assert list(bar.y) == ["Unfurnished (n=10)", "Furnished (n=15)"]
    assert list(bar.customdata) == [1500, 1350]
    assert "€1,350.00" in costs.layout.annotations[1].text
    assert any(
        "10 incomplete" in item.value and "10 complete ads with unknown" in item.value
        for item in app.caption
    )
    assert any(
        "unknown zone or property type: 10" in item.value for item in app.caption
    )
    app.sidebar.slider[0].set_value(400)
    app.sidebar.selectbox(key="rental_property_type").select("T4+")
    app.sidebar.selectbox(key="rental_furnishing").select("Furnished")
    filtered = run_with_charts(app)
    assert all(value == "N/A" for value in filtered["rental_zones"].data[-1].text)
    assert filtered["rental_move_in"].to_json() == costs.to_json()
    pd.testing.assert_frame_equal(frame, before)


def test_known_zero_fees_and_missing_costs(dashboard, listings):
    sample = pd.concat(
        [listings.loc[[10, 12]]] * DEFAULT_MIN_GROUP_SIZE, ignore_index=True
    )
    app = dashboard(sample)
    costs = open_rental(app)["rental_move_in"]
    assert list(costs.data[0].x) == [None, 1.0]
    assert costs.data[0].customdata[1] == 800
    assert costs.layout.annotations[0].text == "N/A"
    assert any("5 incomplete" in item.value for item in app.caption)


def test_small_groups_and_no_affordable_ads(dashboard, listings):
    app = dashboard(listings.loc[[13]])
    charts = open_rental(app)
    assert charts["rental_zones"].data[-1].text[0] == "0.0%"
    assert charts["rental_zones"].data[-2].x[0] == 100
    costs = charts["rental_move_in"]
    assert list(costs.data[0].x) == [None, None]
    assert [label.text for label in costs.layout.annotations] == ["N/A", "Small sample"]
    assert any("at least" in item.value for item in app.caption)


def test_no_complete_costs_and_empty_snapshot(dashboard, listings):
    app = dashboard(listings.loc[[12, 16]])
    charts = open_rental(app)
    assert list(charts) == ["rental_zones"]
    assert any("2 incomplete" in item.value for item in app.caption)
    assert any("no complete" in item.value for item in app.info)
    app = dashboard(listings.iloc[:0])
    assert not open_rental(app)
    assert any("no advertisements" in item.value for item in app.info)
