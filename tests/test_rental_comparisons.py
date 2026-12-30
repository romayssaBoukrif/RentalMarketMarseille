"""Offline notebook regressions for descriptive and adjusted rental comparisons."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from test_market_overview import dashboard as dashboard  # noqa: PLC0414 - Shared pytest fixture.

from rentalmarketmarseille.kpis import (
    DEFAULT_MIN_GROUP_SIZE,
    PROPERTY_TYPE_ORDER,
    SURFACE_BAND_LABELS,
    ZONE_ORDER,
    compare_furnished_by_zone,
    compute_adjusted_rent_gap,
    fit_adjusted_zone_ancova,
    fit_zone_ancova_model,
    summarize_by_surface_band,
)


@pytest.fixture(scope="module")
def snapshot():
    rng = np.random.default_rng(48)
    rows = []
    for zone_index, zone in enumerate(ZONE_ORDER):
        for kind, center in zip(PROPERTY_TYPE_ORDER, (23, 40, 65, 90), strict=True):
            for flag in (0, 1):
                for grade in ("C", "D"):
                    for delta in (-10, -5, 0, 5, 10):
                        area = center + delta
                        rent = 650 * np.exp(
                            (0.55 + 0.04 * zone_index) * np.log(area / 40)
                            + 0.08 * zone_index
                            + 0.05 * flag
                            + 0.03 * (grade == "D")
                            + rng.normal(0, 0.04)
                        )
                        rows.append(
                            {
                                "urban_zone": zone,
                                "property_type_label": kind,
                                "surface_m2": area,
                                "is_furnished_binary": flag,
                                "dpe_class": grade,
                                "price_total_eur": rent,
                                "price_per_m2": rent / area,
                                "source_site": "bienici",
                                "arrondissement": 8,
                                "upfront_move_in_cost_eur": 2 * rent,
                            }
                        )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def fitted(snapshot):
    return fit_zone_ancova_model(snapshot)


def test_surface_medians_and_notebook_boundaries(overview_module):
    sample = pd.DataFrame(
        {
            "surface_m2": [20, 25, 30, 40, 60, 80, 90],
            "price_total_eur": [400, 750, 600, 1000, 900, 1200, 1350],
            "price_per_m2": [20, 30, 20, 25, 15, 15, 15],
        }
    )
    sample = pd.concat([sample] * DEFAULT_MIN_GROUP_SIZE, ignore_index=True)
    bands = summarize_by_surface_band(sample)
    assert tuple(bands["surface_band"]) == SURFACE_BAND_LABELS
    expected = [n * DEFAULT_MIN_GROUP_SIZE for n in (2, 2, 1, 1, 1)]
    assert bands["listing_count"].tolist() == expected
    rent, per_m2 = overview_module.surface_figure(bands).data
    assert list(rent.y) == [575, 800, 900, 1200, 1350]
    assert list(per_m2.y) == [25, 22.5, 15, 15, 15]
    assert list(rent.customdata) == list(per_m2.customdata) == expected


@pytest.fixture
def overview_module(monkeypatch):
    from test_market_overview import ENTRY_POINT

    monkeypatch.syspath_prepend(str(ENTRY_POINT.parent))
    import market_overview

    return market_overview


def test_dumbbells_preserve_medians_missing_cells_and_sample_flags(overview_module):
    df = pd.DataFrame(
        {
            "urban_zone": [ZONE_ORDER[0]] * 5 + [ZONE_ORDER[1]],
            "is_furnished_binary": [0, 0, 1, 1, None, 1],
            "surface_m2": [35, 45, 20, 30, 150, 25],
            "price_per_m2": [14, 16, 20, 28, 8, 24],
            "price_total_eur": [490, 720, 400, 840, 1200, 600],
        }
    )
    before = df.copy(deep=True)
    summary = compare_furnished_by_zone(df)
    figure = overview_module.furnishing_figure(summary)
    plain, furnished, plain_price, furnished_price = figure.data
    assert (plain.x[0], furnished.x[0]) == (40, 25)
    assert (plain_price.x[0], furnished_price.x[0]) == (15, 24)
    assert (plain.customdata[0], furnished.customdata[0]) == (2, 2)
    assert pd.isna(plain.x[1]) and furnished.x[1] == 25
    assert len(figure.layout.shapes) == 2
    assert plain.marker.symbol[0] == "circle-open"
    assert "N/A" in figure.layout.yaxis.ticktext[1]
    assert plain.marker.color == plain_price.marker.color
    assert furnished.marker.color == furnished_price.marker.color
    pd.testing.assert_frame_equal(df, before)


def test_legacy_and_reused_fit_predictions_are_equivalent(snapshot, fitted):
    direct, stats = fit_adjusted_zone_ancova(snapshot)
    reused, diagnostics = fit_adjusted_zone_ancova(fitted)
    pd.testing.assert_frame_equal(direct, reused)
    assert stats == diagnostics and stats["complete_cases"] == len(snapshot)
    assert reused["urban_zone"].tolist() == list(ZONE_ORDER)
    assert reused["exact_profile_support"].tolist() == [5] * 5
    assert reused["ci_95_lower_eur"].between(0, reused["adjusted_rent_eur"]).all()
    assert reused["ci_95_upper_eur"].ge(reused["adjusted_rent_eur"]).all()


def test_surface_contrast_uses_joint_hc3_covariance_and_notebook_grid(fitted, snapshot):
    first, second = ZONE_ORDER[1], ZONE_ORDER[0]
    gap = compute_adjusted_rent_gap(
        fitted, zone_a=first, zone_b=second, property_type_label="T2"
    )
    expected = snapshot.loc[snapshot.property_type_label.eq("T2"), "surface_m2"]
    low, high = expected.quantile([0.1, 0.9])
    np.testing.assert_allclose(gap.surface_m2, np.linspace(max(10, low), high, 45))
    assert fitted.model.cov_type == "HC3"
    assert (gap["ci_95_lower_pct"] < gap["gap_pct"]).all()
    assert (gap["ci_95_upper_pct"] > gap["gap_pct"]).all()
    # Compare against a model t-test of two observed design rows at the same surface.
    cases = fitted.complete
    match = (
        cases["property_type_label"].eq("T2")
        & cases["surface_m2"].eq(40)
        & cases["is_furnished_binary"].eq(1)
        & cases["dpe_class"].eq("C")
    )
    a, b = [
        np.flatnonzero(match & cases["urban_zone"].eq(z))[0] for z in (first, second)
    ]
    design = fitted.model.model.exog
    test = fitted.model.t_test(design[a] - design[b])
    row = gap.iloc[22]
    assert row["surface_m2"] == 40
    assert row["gap_pct"] == pytest.approx(100 * np.expm1(test.effect.item()))
    assert row["gap_pct"] > 0
    np.testing.assert_allclose(
        [row["ci_95_lower_pct"], row["ci_95_upper_pct"]],
        100 * np.expm1(test.conf_int()[0]),
    )


def test_reversing_zones_inverts_ratio_and_interval_bounds(fitted):
    first, second = ZONE_ORDER[0], ZONE_ORDER[-1]
    forward = compute_adjusted_rent_gap(fitted, zone_a=first, zone_b=second)
    reverse = compute_adjusted_rent_gap(fitted, zone_a=second, zone_b=first)
    for field, inverse in (
        ("gap_pct", "gap_pct"),
        ("ci_95_lower_pct", "ci_95_upper_pct"),
        ("ci_95_upper_pct", "ci_95_lower_pct"),
    ):
        np.testing.assert_allclose(
            (1 + forward[field] / 100) * (1 + reverse[inverse] / 100), 1
        )


def test_insufficient_cases_unknown_levels_and_absent_zones(snapshot, fitted):
    sparse = snapshot.copy()
    sparse.loc[sparse.index[10:], "dpe_class"] = None
    with pytest.raises(ValueError, match="Insufficient"):
        fit_adjusted_zone_ancova(sparse)
    for kwargs in (
        {"property_type_label": "villa"},
        {"dpe_class": "G"},
        {"is_furnished": 2},
        {"surface_m2": np.inf},
    ):
        with pytest.raises(ValueError):
            fit_adjusted_zone_ancova(fitted, **kwargs)
    with pytest.raises(ValueError, match="different"):
        compute_adjusted_rent_gap(fitted, zone_a=ZONE_ORDER[0], zone_b=ZONE_ORDER[0])
    subset = snapshot.loc[snapshot.urban_zone.ne(ZONE_ORDER[0])]
    fit = fit_zone_ancova_model(subset)
    assert len(fit_adjusted_zone_ancova(fit)[0]) == 4
    with pytest.raises(ValueError, match="zone"):
        compute_adjusted_rent_gap(fit, zone_a=ZONE_ORDER[0], zone_b=ZONE_ORDER[1])


def test_non_finite_model_output_is_rejected(fitted):
    with patch.object(fitted.model, "get_prediction") as predict:
        predict.return_value.summary_frame.return_value = pd.DataFrame(
            {"mean": [999.0], "mean_ci_lower": [3.0], "mean_ci_upper": [1000.0]}
        )
        with pytest.raises(ValueError, match="finite"):
            fit_adjusted_zone_ancova(fitted)
    with (
        patch.object(
            fitted.model, "cov_params", return_value=fitted.model.cov_params() * np.nan
        ),
        pytest.raises(ValueError, match="finite"),
    ):
        compute_adjusted_rent_gap(fitted, zone_a=ZONE_ORDER[0], zone_b=ZONE_ORDER[1])


def test_all_five_figures_and_interactive_modes(dashboard, snapshot, monkeypatch):
    app = dashboard(snapshot)
    assert not app.exception and len(app.metric) == 5
    assert len(app.get("plotly_chart")) == 2
    monkeypatch.setattr(
        pd, "read_parquet", lambda *args, **kwargs: pytest.fail("Dataset reloaded")
    )
    app.sidebar.button(key="nav_Rental Affordability").click().run()
    assert not app.exception and len(app.get("plotly_chart")) == 2
    import rental_comparisons as comparisons

    comparisons._snapshot_model.clear()
    app.sidebar.button(key="nav_Adjusted Rental Prices").click()
    with (
        patch.object(
            comparisons, "fit_zone_ancova_model", wraps=fit_zone_ancova_model
        ) as fit,
        patch.object(st, "plotly_chart", wraps=st.plotly_chart) as chart,
    ):
        app.run()
        assert not app.exception and not app.error
        assert len(app.selectbox[0].options) == 5
        bars = chart.call_args.args[0].data[0]
        assert len(bars.x) == 5 and len(bars.error_x.array) == 5
        assert all(point[2] == 5 for point in bars.customdata)
        app.selectbox[0].select(app.selectbox[0].options[-1]).run()
        assert not app.exception
        assert list(chart.call_args.args[0].data[0].x) != list(bars.x)
        app.radio(key="adjusted_mode").set_value("Rent gap by surface").run()
        assert not app.exception
        upper, lower, line = chart.call_args.args[0].data
        assert lower.fill == "tonexty" and len(line.x) == 45
        assert all(
            lo <= val <= hi
            for lo, val, hi in zip(lower.y, line.y, upper.y, strict=True)
        )
        app.selectbox[1].select(ZONE_ORDER[1])
        app.selectbox[2].select(ZONE_ORDER[2]).run()
        assert not app.exception
        assert list(chart.call_args.args[0].data[-1].y) != list(line.y)
        app.selectbox[2].select(ZONE_ORDER[1]).run()
        assert not app.exception and "different" in app.info[0].value
        assert not app.get("plotly_chart")
        app.sidebar.button(key="reset_filters").click().run()
        assert app.radio(key="adjusted_mode").value == "Compare five zones"
        assert not app.sidebar.selectbox
        assert app.selectbox[0].value == app.selectbox[0].options[0]
        fit.assert_called_once()
    app.sidebar.button(key="nav_Market Overview").click().run()
    assert not app.exception and len(app.metric) == 5


def test_unavailable_model_keeps_navigation_usable(dashboard, snapshot):
    app = dashboard(snapshot.iloc[:10])
    app.sidebar.button(key="nav_Adjusted Rental Prices").click().run()
    assert not app.exception and "Insufficient" in app.info[0].value
    assert not app.get("plotly_chart")
