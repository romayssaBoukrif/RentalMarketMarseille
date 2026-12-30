"""Adjusted monthly rent comparisons for a published Marseille snapshot."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from chart_style import BLUE, GREY, show_chart
from sidebar import filter_header

from rentalmarketmarseille.kpis import (
    DEFAULT_MIN_GROUP_SIZE,
    ZONE_ORDER,
    ZONE_SHORT_LABELS,
    ZoneAncova,
    compute_adjusted_rent_gap,
    fit_adjusted_zone_ancova,
    fit_zone_ancova_model,
)

PROFILES = {
    "Studio / T1 · 23 m² · Furnished · DPE C": ("Studio / T1", 23, 1, "C"),
    "T2 · 40 m² · Furnished · DPE D": ("T2", 40, 1, "D"),
    "T2 · 40 m² · Unfurnished · DPE C": ("T2", 40, 0, "C"),
    "T3 · 65 m² · Unfurnished · DPE C": ("T3", 65, 0, "C"),
    "T4+ · 90 m² · Furnished · DPE D": ("T4+", 90, 1, "D"),
}
ZONE_COLORS = (BLUE, "#db9355", "#43a19a", "#9881ad", "#6589c3")


@st.cache_resource(max_entries=2, show_spinner="Fitting the adjusted rent model...")
def _snapshot_model(cache_key: str, _df: pd.DataFrame) -> ZoneAncova:
    """Reuse the fit across controls for the same verified publication."""
    return fit_zone_ancova_model(_df)


def rent_figure(estimates: pd.DataFrame) -> go.Figure:
    rent = estimates["adjusted_rent_eur"]
    lower, upper = estimates["ci_95_lower_eur"], estimates["ci_95_upper_eur"]
    support = estimates["exact_profile_support"]
    colors = dict(zip(ZONE_ORDER, ZONE_COLORS, strict=True))
    figure = go.Figure(
        go.Bar(
            x=rent.tolist(),
            y=estimates["zone_short"].tolist(),
            orientation="h",
            marker_color=estimates["urban_zone"].map(colors).tolist(),
            error_x={
                "type": "data",
                "symmetric": False,
                "array": (upper - rent).tolist(),
                "arrayminus": (rent - lower).tolist(),
                "color": "#E4F0F5" if st.context.theme.type == "dark" else "#102E43",
                "thickness": 2.5,
                "width": 5,
            },
            customdata=list(zip(lower, upper, support, strict=True)),
            hovertemplate=(
                "<b>%{y}</b><br>Adjusted rent: €%{x:,.2f}/month"
                "<br>95% CI: €%{customdata[0]:,.2f} – €%{customdata[1]:,.2f}"
                "<br>Matching ads: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    for zone, value, n in zip(estimates["zone_short"], rent, support, strict=True):
        figure.add_annotation(
            x=1,
            xref="paper",
            xanchor="left",
            xshift=8,
            y=zone,
            text=f"<b>€{value:,.0f}</b> · n={n:,}",
            showarrow=False,
        )
    figure.update_layout(
        height=365,
        showlegend=False,
        margin={"l": 0, "r": 116, "t": 10, "b": 0},
        xaxis={
            "range": [0, float(upper.max()) * 1.04],
            "title": "Estimated rent (€/month)",
        },
        yaxis={"autorange": "reversed"},
    )
    return figure


def gap_figure(gap: pd.DataFrame, first: str, second: str) -> go.Figure:
    sizes = gap["surface_m2"].tolist()
    lower, upper = gap["ci_95_lower_pct"].tolist(), gap["ci_95_upper_pct"].tolist()
    figure = go.Figure()
    figure.add_scatter(
        x=sizes, y=upper, mode="lines", line_width=0, showlegend=False, hoverinfo="skip"
    )
    figure.add_scatter(
        x=sizes,
        y=lower,
        mode="lines",
        line_width=0,
        fill="tonexty",
        fillcolor="rgba(50,127,179,0.20)",
        name="95% confidence interval",
        hoverinfo="skip",
    )
    figure.add_scatter(
        x=sizes,
        y=gap["gap_pct"].tolist(),
        mode="lines",
        line={"color": BLUE, "width": 3},
        customdata=list(zip(lower, upper, strict=True)),
        name="Adjusted rent gap",
        hovertemplate=(
            "Surface: %{x:.1f} m²<br>Adjusted gap: %{y:+.1f}%"
            "<br>95% CI: %{customdata[0]:+.1f}% to %{customdata[1]:+.1f}%<extra></extra>"
        ),
    )
    figure.add_hline(y=0, line_dash="dash", line_color=GREY)
    figure.update_layout(
        height=395,
        title={"text": f"{first} relative to {second}", "font_size": 16},
        xaxis_title="Surface (m²)",
        yaxis_title="Adjusted rent gap (%)",
        yaxis_ticksuffix="%",
        legend={
            "orientation": "h",
            "y": -0.21,
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "top",
        },
        margin={"l": 0, "r": 15, "t": 46, "b": 0},
    )
    return figure


def render_rental_comparisons(df: pd.DataFrame, cache_key: str) -> None:
    filter_header(
        "Comparison", ("adjusted_mode", "adjusted_profile", "first_zone", "second_zone")
    )
    mode = st.sidebar.radio(
        "Comparison",
        ("Compare five zones", "Rent gap by surface"),
        label_visibility="collapsed",
        key="adjusted_mode",
    )
    profile = st.selectbox("Property profile", tuple(PROFILES), key="adjusted_profile")
    kind, surface, furnished, grade = PROFILES[profile]
    if mode == "Rent gap by surface":
        st.caption(
            "The curve varies surface while keeping type, furnishing and DPE fixed."
        )
    try:
        fit = _snapshot_model(cache_key, df)
        if mode == "Compare five zones":
            estimates, diagnostics = fit_adjusted_zone_ancova(
                fit,
                property_type_label=kind,
                surface_m2=surface,
                is_furnished=furnished,
                dpe_class=grade,
            )
            show_chart(rent_figure(estimates), "adjusted_rents")
            st.caption(
                f"95% confidence intervals · {diagnostics['complete_cases']:,} complete ads. "
                "Each n counts exact matches on type, furnishing and DPE across all surfaces."
            )
            missing = [ZONE_SHORT_LABELS[z] for z in ZONE_ORDER if z not in fit.zones]
            if missing:
                st.info(f"Unavailable zones: {', '.join(missing)}.")
            if estimates["exact_profile_support"].lt(DEFAULT_MIN_GROUP_SIZE).any():
                st.warning(
                    f"Estimates with fewer than {DEFAULT_MIN_GROUP_SIZE} matching ads rely heavily on the model."
                )
        else:
            a = st.sidebar.selectbox(
                "First zone",
                ZONE_ORDER,
                format_func=ZONE_SHORT_LABELS.get,
                key="first_zone",
            )
            b = st.sidebar.selectbox(
                "Second zone",
                ZONE_ORDER,
                index=len(ZONE_ORDER) - 1,
                format_func=ZONE_SHORT_LABELS.get,
                key="second_zone",
            )
            gap = compute_adjusted_rent_gap(
                fit,
                zone_a=a,
                zone_b=b,
                property_type_label=kind,
                is_furnished=furnished,
                dpe_class=grade,
            )
            show_chart(
                gap_figure(gap, ZONE_SHORT_LABELS[a], ZONE_SHORT_LABELS[b]),
                "adjusted_gap",
            )
            st.caption(
                "Positive values mean the first zone costs more than the second. "
                "Surface varies from the 10th percentile (minimum 10 m²) to the 90th for this type. "
                "The shaded band shows pointwise 95% confidence intervals."
            )
        st.caption(
            "The model adjusts for surface, zone, property type, furnishing and DPE. "
            "These estimates describe associations in this snapshot."
        )
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
        st.info(f"Adjusted comparison unavailable. {error}")
