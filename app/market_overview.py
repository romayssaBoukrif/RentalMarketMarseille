"""Filters and visual comparisons for one published rental snapshot."""

from collections.abc import Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from chart_style import BLUE, FURNISHING_COLORS, GREY, TEAL, show_chart
from plotly.subplots import make_subplots
from sidebar import filter_header

from rentalmarketmarseille.kpis import (
    DEFAULT_MIN_GROUP_SIZE,
    PROPERTY_TYPE_ORDER,
    ZONE_ORDER,
    ZONE_SHORT_LABELS,
    _valid_core_listings,
    compare_furnished_by_zone,
    compute_dpe_fg_share,
    compute_headline_kpis,
    summarize_by_surface_band,
)

PORTAL_LABELS = {"bienici": "Bienici", "pap": "PAP", "paruvendu": "ParuVendu"}
UNKNOWN = "Unknown"
FILTER_KEYS = (
    "source_site",
    "urban_zone",
    "arrondissement",
    "property_type_label",
    "surface_m2",
    "furnishing",
)


def filter_listings(
    df: pd.DataFrame,
    *,
    sources: Sequence[str] | None = None,
    zones: Sequence[str] | None = None,
    arrondissements: Sequence[int | str] | None = None,
    property_types: Sequence[str] | None = None,
    surface_range: tuple[float, float] | None = None,
    furnishing: str = "all",
) -> pd.DataFrame:
    """Intersect selections. None includes all values and an empty list selects none."""
    if df.empty:
        return df.copy()
    mask = pd.Series(True, index=df.index)
    for column, selected in (
        ("source_site", sources),
        ("urban_zone", zones),
        ("arrondissement", arrondissements),
        ("property_type_label", property_types),
    ):
        if selected is not None:
            values = df[column]
            mask &= values.isin(selected) | (values.isna() & (UNKNOWN in selected))
    if surface_range is not None:
        mask &= df["surface_m2"].between(*surface_range)
    if furnishing != "all":
        flag = pd.to_numeric(df["is_furnished_binary"], errors="coerce")
        if furnishing == "unknown":
            mask &= ~flag.isin([0, 1])
        elif furnishing in ("furnished", "unfurnished"):
            mask &= flag.eq(1 if furnishing == "furnished" else 0)
        else:
            raise ValueError(f"Unknown furnishing status: {furnishing}")
    return df.loc[mask].copy()


def _sidebar(df: pd.DataFrame) -> pd.DataFrame:
    filter_header("Filters", tuple(f"market_{key}" for key in FILTER_KEYS))

    def select(column, title, categories, labels=None):
        values = df[column]
        options = [value for value in categories if values.eq(value).any()]
        if values.isna().any():
            options.append(UNKNOWN)
        return (
            st.sidebar.multiselect(
                title,
                options,
                format_func=lambda value: (labels or {}).get(value, str(value)),
                key=f"market_{column}",
                placeholder="All",
            )
            or None
        )

    sources = select("source_site", "Source", PORTAL_LABELS, PORTAL_LABELS)
    st.sidebar.caption("Location")
    zones = select("urban_zone", "Urban zone", ZONE_ORDER, ZONE_SHORT_LABELS)
    districts = select(
        "arrondissement",
        "Arrondissement",
        sorted(int(value) for value in df["arrondissement"].dropna().unique()),
    )
    st.sidebar.caption("Property")
    types = select("property_type_label", "Property type", PROPERTY_TYPE_ORDER)
    low, high = float(df["surface_m2"].min()), float(df["surface_m2"].max())
    if low < high:
        surfaces = st.sidebar.slider(
            "Surface (m²)", low, high, (low, high), step=0.01, key="market_surface_m2"
        )
    else:
        surfaces = (low, high)
        st.sidebar.caption(f"Surface (m²): {low:g} for all listings.")
    furnishing = st.sidebar.selectbox(
        "Furnishing status",
        ("All", "Furnished", "Unfurnished", "Unknown"),
        key="market_furnishing",
    )
    return filter_listings(
        df,
        sources=sources,
        zones=zones,
        arrondissements=districts,
        property_types=types,
        surface_range=surfaces,
        furnishing=furnishing.lower(),
    )


def _format(value, unit="", digits=1):
    return "N/A" if pd.isna(value) else f"{value:,.{digits}f}{unit}"


def _headlines(df: pd.DataFrame) -> None:
    stats = compute_headline_kpis(df)
    dpe = compute_dpe_fg_share(df)
    with st.container(horizontal=True):
        st.metric("Advertisements", f"{stats.listing_count:,}", border=True)
        st.metric(
            "Median rent / month", _format(stats.median_rent_eur, " €", 2), border=True
        )
        st.metric(
            "Median rent / m²", _format(stats.median_price_per_m2, " €", 2), border=True
        )
        st.metric(
            "Median surface", _format(stats.median_surface_m2, " m²"), border=True
        )
        st.metric(
            "DPE :orange[F] / :red[G] share",
            _format(dpe["fg_share_of_known_pct"], "%"),
            border=True,
        )
    st.caption(
        f"DPE F/G: {dpe['fg_count']:,} of {dpe['known_dpe_count']:,} eligible ads with a valid A–G grade. "
        f"Missing or unknown: {dpe['missing_dpe_count']:,} "
        f"({_format(dpe['missing_dpe_share_pct'], '%')} of all eligible ads)."
    )
    if 0 < stats.listing_count < DEFAULT_MIN_GROUP_SIZE:
        st.warning(
            "Small selection. Treat headline medians and percentages with caution."
        )
    elif dpe["known_dpe_count"] and not dpe["meets_min_sample"]:
        st.warning(
            f"The F/G share is based on fewer than {DEFAULT_MIN_GROUP_SIZE} known grades."
        )


def surface_figure(summary: pd.DataFrame) -> go.Figure:
    """Compare both medians using the same ordered bands and listing counts."""
    figure = make_subplots(rows=1, cols=2, horizontal_spacing=0.14)
    labels = summary["surface_band"].tolist()
    counts = summary["listing_count"].tolist()
    for col, (field, title, color) in enumerate(
        [
            ("median_rent_eur", "Median rent (€/month)", BLUE),
            ("median_price_per_m2", "Median price (€/m²)", TEAL),
        ],
        start=1,
    ):
        figure.add_scatter(
            x=labels,
            y=summary[field].where(summary["meets_min_sample"]).tolist(),
            mode="lines+markers",
            marker={"size": 9, "color": color},
            line={"color": color, "width": 3},
            customdata=counts,
            hovertemplate=f"<b>%{{x}} m²</b><br>{title}: %{{y:,.2f}}<br>Ads: %{{customdata:,}}<extra></extra>",
            row=1,
            col=col,
        )
        figure.update_yaxes(title_text=title, row=1, col=col)
    figure.update_xaxes(
        type="category",
        title_text="Surface (m²)",
        autotickangles=[0, -55, -75],
        tickmode="array",
        tickvals=labels,
        ticktext=[
            f"{label} · n={n:,}" for label, n in zip(labels, counts, strict=True)
        ],
    )
    figure.update_layout(
        height=335, margin={"l": 0, "r": 14, "t": 12, "b": 0}, showlegend=False
    )
    return figure


def furnishing_figure(summary: pd.DataFrame) -> go.Figure:
    """Join the two medians only where both furnishing groups have observations."""
    figure = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.10)
    labels = summary["zone_short"].tolist()
    for col, (field, title) in enumerate(
        [
            ("median_surface_{}_m2", "Median surface (m²)"),
            ("median_price_per_m2_{}", "Median price (€/m²)"),
        ],
        start=1,
    ):
        for label, left, right in zip(
            labels,
            summary[field.format("unfurnished")],
            summary[field.format("furnished")],
            strict=True,
        ):
            if pd.notna(left) and pd.notna(right):
                figure.add_shape(
                    type="line",
                    x0=left,
                    x1=right,
                    y0=label,
                    y1=label,
                    line={"color": GREY, "width": 3},
                    layer="below",
                    row=1,
                    col=col,
                )
        for status, color in zip(
            ("Unfurnished", "Furnished"), FURNISHING_COLORS, strict=True
        ):
            counts = summary[f"n_{status.lower()}"]
            figure.add_scatter(
                y=labels,
                x=summary[field.format(status.lower())].tolist(),
                name=status,
                mode="markers",
                legendgroup=status,
                showlegend=col == 1,
                marker={
                    "color": color,
                    "size": 12,
                    "symbol": [
                        "circle-open" if n < DEFAULT_MIN_GROUP_SIZE else "circle"
                        for n in counts
                    ],
                },
                customdata=counts.tolist(),
                hovertemplate=f"<b>%{{y}} · {status}</b><br>{title}: %{{x:.2f}}<br>Ads: %{{customdata:,}}<extra></extra>",
                row=1,
                col=col,
            )
        figure.update_xaxes(title_text=title, row=1, col=col)

    def sample(n):
        if not n:
            return "N/A (0)"
        return f"{n:,}*" if n < DEFAULT_MIN_GROUP_SIZE else f"{n:,}"

    ticks = [
        f"{name}<br>{sample(n0)} / {sample(n1)}"
        for name, n0, n1 in zip(
            labels, summary["n_unfurnished"], summary["n_furnished"], strict=True
        )
    ]
    figure.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=labels[::-1],
        tickmode="array",
        tickvals=labels,
        ticktext=ticks,
    )
    figure.update_layout(
        height=350,
        margin={"t": 42, "l": 0, "r": 12, "b": 0},
        legend={
            "orientation": "h",
            "y": 1.03,
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "bottom",
        },
    )
    return figure


def _summary_table(summary: pd.DataFrame) -> None:
    dimensions = {"surface_band": "Surface band (m²)", "listing_count": "Ads"}
    statistics = {
        "median_rent_eur": "Rent (€/month)",
        "median_price_per_m2": "Price (€/m²)",
        "median_surface_m2": "Surface (m²)",
        "iqr_rent_eur": "Rent IQR (€/month)",
        "iqr_price_per_m2": "Price IQR (€/m²)",
    }
    table = summary[[key for key in dimensions if key in summary]].copy()
    table["Sample"] = summary["meets_min_sample"].map(
        {True: "Sufficient", False: "Small"}
    )
    table.loc[summary["listing_count"].eq(0), "Sample"] = "No ads"
    for field in statistics:
        if field in summary:
            table[field] = summary[field].where(summary["meets_min_sample"])
    st.dataframe(
        table.rename(columns=dimensions | statistics),
        placeholder="N/A",
        width="stretch",
        hide_index=True,
    )


def render_market_overview(df: pd.DataFrame) -> None:
    """Render a single filtered snapshot using the shared KPI definitions."""
    if df.empty:
        st.info("This snapshot contains no advertisements.")
        return
    eligible = _valid_core_listings(df)
    if eligible.empty:
        st.info("This snapshot contains no eligible advertisements.")
        return
    filtered = _sidebar(eligible)
    _headlines(filtered)
    if filtered.empty:
        st.info(
            "No advertisements match these filters. Change a selection or reset filters."
        )
        return

    with st.container(border=True, gap="xsmall"):
        st.subheader("Rent by surface")
        bands = summarize_by_surface_band(filtered)
        st.caption(
            f"n = ads per surface band. Medians require at least {DEFAULT_MIN_GROUP_SIZE} ads."
        )
        if not bands["meets_min_sample"].any():
            st.info(
                "Too few ads in each band to compare medians. Counts are shown below."
            )
        show_chart(surface_figure(bands), "market_chart_surface_band")
        with st.expander("Surface band details"):
            _summary_table(bands)

    with st.container(border=True, gap="xsmall"):
        st.subheader("Furnished and unfurnished rentals by zone")
        comparison = compare_furnished_by_zone(filtered)
        st.caption(
            f"Ads per zone: unfurnished / furnished. Open markers (*) indicate fewer than "
            f"{DEFAULT_MIN_GROUP_SIZE} ads. N/A means no observations. Unknown furnishing is excluded."
        )
        if comparison[["n_unfurnished", "n_furnished"]].to_numpy().any():
            show_chart(furnishing_figure(comparison), "market_furnishing_zones")
            st.caption("Differences may also reflect location and property mix.")
        else:
            st.info("Furnishing status is unavailable for the selected zones.")
