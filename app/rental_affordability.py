"""Rental budget composition and independent upfront move-in costs."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from chart_style import BLUE, FURNISHING_COLORS, GREY, TEAL, show_chart
from sidebar import filter_header

from rentalmarketmarseille.kpis import (
    DEFAULT_MIN_GROUP_SIZE,
    DEFAULT_RENTAL_BUDGET_EUR,
    PROPERTY_TYPE_ORDER,
    FurnishingFilter,
    compute_affordability,
    compute_budget_affordability_by_zone,
    summarize_upfront_move_in_costs,
)

TYPE_COLORS = (TEAL, BLUE, "#D08035", "#8F74B7")


def budget_figure(zones: pd.DataFrame) -> go.Figure:
    """Stack the KPI shares, normalizing any rounding differences in Plotly."""
    figure = go.Figure()
    names = zones["zone_short"].tolist()
    totals = zones["eligible_zone_count"].tolist()
    segments = [
        (label, f"affordable_{slug}", color)
        for label, slug, color in zip(
            PROPERTY_TYPE_ORDER,
            ("studio_t1", "t2", "t3", "t4_plus"),
            TYPE_COLORS,
            strict=True,
        )
    ]
    segments.append(("Over budget", "over_budget", GREY))
    for label, field, color in segments:
        counts = zones[f"{field}_count"].tolist()
        shares = zones[f"{field}_pct"].tolist()
        figure.add_bar(
            name=label,
            y=names,
            x=[share if n else None for share, n in zip(shares, totals, strict=True)],
            orientation="h",
            marker_color=color,
            customdata=list(zip(counts, totals, strict=True)),
            hovertemplate=(
                f"<b>%{{y}} · {label}</b><br>"
                "%{customdata[0]} of %{customdata[1]} eligible ads"
                "<br>Share of zone: %{x:.1f}%<extra></extra>"
            ),
        )

    figure.add_scatter(
        x=[102] * len(names),
        y=names,
        mode="text",
        textposition="middle right",
        cliponaxis=False,
        text=[
            f"{rate:.1f}%" if n else "N/A"
            for rate, n in zip(zones["affordability_pct"], totals, strict=True)
        ],
        showlegend=False,
        hoverinfo="skip",
    )
    figure.update_layout(
        barmode="stack",
        barnorm="percent",
        height=395,
        legend={
            "orientation": "h",
            "y": 1.02,
            "yanchor": "bottom",
            "x": 0.5,
            "xanchor": "center",
        },
        xaxis={
            "range": [0, 103],
            "tickvals": [0, 25, 50, 75, 100],
            "ticksuffix": "%",
            "title": "Share of eligible ads in each zone",
        },
        yaxis={"categoryorder": "array", "categoryarray": names[::-1]},
        margin={"l": 0, "r": 48, "t": 68, "b": 0},
    )
    return figure


def _budget_section(df: pd.DataFrame) -> None:
    filter_header(
        "Rent filters", ("rental_budget", "rental_furnishing", "rental_property_type")
    )
    budget = st.sidebar.slider(
        "Monthly budget",
        format="€%d",
        min_value=400,
        max_value=2000,
        value=int(DEFAULT_RENTAL_BUDGET_EUR),
        step=50,
        key="rental_budget",
    )
    status = st.sidebar.selectbox(
        "Furnishing", ("All", "Furnished", "Unfurnished"), key="rental_furnishing"
    )
    kind = st.sidebar.selectbox(
        "Property type", ("All", *PROPERTY_TYPE_ORDER), key="rental_property_type"
    )
    furnishing: FurnishingFilter = status.lower()
    selected = df if kind == "All" else df.loc[df["property_type_label"].eq(kind)]
    zones = compute_budget_affordability_by_zone(
        selected, budget_eur=budget, furnishing=furnishing
    )
    stats = compute_affordability(selected, budget_eur=budget, furnishing=furnishing)
    excluded = stats.eligible_count - int(zones["eligible_zone_count"].sum())

    st.subheader(f"Rent up to €{budget:,} per month")
    if stats.eligible_count:
        st.caption(
            f"{stats.affordable_count:,} of {stats.eligible_count:,} eligible ads are within budget "
            f"({stats.affordability_pct:.1f}%). "
            + (
                f"Excluded from the chart for unknown zone or property type: {excluded:,}."
                if excluded
                else ""
            )
        )
    else:
        st.info("No eligible ads match these filters. Affordability is N/A.")
    if not zones["eligible_zone_count"].any() and stats.eligible_count:
        st.info("This selection has no ads with both a known zone and property type.")
    show_chart(budget_figure(zones), "rental_zones")
    st.caption(
        "The right-hand percentage combines all affordable types. Select a type for its own rate. "
        "N/A means no eligible ads. “All” includes unknown furnishing."
    )


def move_in_figure(groups: pd.DataFrame) -> go.Figure:
    """Show the median of individual cost-to-rent ratios for each furnishing group."""
    counts = groups["eligible_complete_count"].tolist()
    labels = [
        f"{status} (n={n:,})"
        for status, n in zip(groups["furnishing_status"], counts, strict=True)
    ]
    figure = go.Figure()
    values = []
    costs = []
    for label, row in zip(labels, groups.itertuples(index=False), strict=True):
        months = row.median_rent_months if row.meets_min_sample else None
        values.append(months)
        costs.append(row.median_upfront_eur if row.meets_min_sample else None)
        if row.meets_min_sample:
            text = f"{months:.2f} months · €{row.median_upfront_eur:,.2f}"
        else:
            text = "Small sample" if row.eligible_complete_count else "N/A"
        figure.add_annotation(
            x=1,
            xref="paper",
            y=label,
            text=text,
            xanchor="right",
            yshift=28,
            showarrow=False,
        )
    figure.add_bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=FURNISHING_COLORS,
        customdata=costs,
        hovertemplate=(
            "<b>%{y}</b><br>Median upfront cost: €%{customdata:,.2f}"
            "<br>Median rent equivalent: %{x:.2f} months<extra></extra>"
        ),
    )
    figure.update_layout(
        height=218,
        bargap=0.56,
        xaxis={"title": "Median upfront cost in months of rent", "rangemode": "tozero"},
        yaxis={"autorange": "reversed", "type": "category"},
        margin={"l": 0, "t": 24, "r": 12, "b": 0},
    )
    return figure


def _move_in_section(df: pd.DataFrame) -> None:
    st.subheader("Upfront move-in costs")
    st.caption(
        "First month’s rent, deposit and agency fees across the full snapshot. "
        "Known zero fees count. Rent filters apply only to the chart above."
    )
    overall, groups = summarize_upfront_move_in_costs(df)
    complete = int(groups["eligible_complete_count"].sum())
    unknown = overall["eligible_complete_count"] - complete
    st.caption(
        f"{complete:,} complete ads with known furnishing. "
        f"Excluded: {overall['excluded_missing_count']:,} incomplete cases and "
        f"{unknown:,} complete ads with unknown furnishing."
    )
    if not complete:
        st.info("N/A — no complete move-in costs with known furnishing status.")
        return
    if not groups["meets_min_sample"].all():
        st.caption(
            f"Medians require at least {DEFAULT_MIN_GROUP_SIZE} complete ads per group."
        )
    show_chart(move_in_figure(groups), "rental_move_in")


def render_rental_affordability(df: pd.DataFrame) -> None:
    """Apply the rent controls only to the budget comparison."""
    if df.empty:
        st.info("This snapshot contains no advertisements.")
        return
    with st.container(border=True, gap="xsmall"):
        _budget_section(df)
    with st.container(border=True, gap="xsmall"):
        _move_in_section(df)
