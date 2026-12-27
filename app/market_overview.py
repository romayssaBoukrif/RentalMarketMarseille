"""Filters and visual comparisons for one published rental snapshot."""

from collections.abc import Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from rentalmarketmarseille.kpis import (
    DEFAULT_MIN_GROUP_SIZE,
    DPE_ORDER,
    PROPERTY_TYPE_ORDER,
    ZONE_ORDER,
    ZONE_SHORT_LABELS,
    _valid_core_listings,
    compute_dpe_fg_share,
    compute_headline_kpis,
    summarize_by_arrondissement,
    summarize_by_group,
    summarize_by_portal,
    summarize_by_property_type,
    summarize_by_surface_band,
    summarize_by_zone,
    summarize_dpe_by_furnishing,
    summarize_dpe_distribution,
    summarize_zone_by_property_type,
)

PORTAL_LABELS = {"bienici": "Bienici", "pap": "PAP", "paruvendu": "ParuVendu"}
DPE_COLORS = dict(
    zip(
        DPE_ORDER,
        ("#00865D", "#49A843", "#A2C735", "#F2D346", "#EE992E", "#DF592C", "#BC2938"),
        strict=True,
    )
)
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


def _reset_filters() -> None:
    for key in FILTER_KEYS:
        st.session_state.pop(f"market_{key}", None)


def _sidebar(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Market filters")
    st.sidebar.button("Reset filters", on_click=_reset_filters)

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
    zones = select("urban_zone", "Urban zone", ZONE_ORDER, ZONE_SHORT_LABELS)
    districts = select(
        "arrondissement",
        "Arrondissement",
        sorted(int(value) for value in df["arrondissement"].dropna().unique()),
    )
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
    with st.container(border=True):
        count, rent, price = st.columns(3)
        count.metric("Advertisements", f"{stats.listing_count:,}")
        rent.metric("Median rent", _format(stats.median_rent_eur, " €/month", 2))
        price.metric(
            "Median price / m²", _format(stats.median_price_per_m2, " €/m²", 2)
        )
        surface, fg = st.columns(2)
        surface.metric("Median surface", _format(stats.median_surface_m2, " m²"))
        fg.metric("DPE F/G (known)", _format(dpe["fg_share_of_known_pct"], "%"))
        st.caption(
            f"DPE F/G: {dpe['fg_count']:,} of {dpe['known_dpe_count']:,} eligible advertisements with a valid A–G grade. "
            f"Missing or unknown grades: {dpe['missing_dpe_count']:,} "
            f"({_format(dpe['missing_dpe_share_pct'], '%')} of all eligible advertisements)."
        )
    if 0 < stats.listing_count < DEFAULT_MIN_GROUP_SIZE:
        st.warning(
            "Small selection. Treat headline medians and percentages with caution."
        )
    elif dpe["known_dpe_count"] and not dpe["meets_min_sample"]:
        st.warning(
            f"The F/G share is based on fewer than {DEFAULT_MIN_GROUP_SIZE} known grades."
        )


def _comparison_chart(summary: pd.DataFrame, column: str, title: str) -> None:
    labels = summary[column].astype(str).tolist()
    counts = summary["listing_count"].tolist()
    colors = (
        [DPE_COLORS[grade] for grade in labels] if column == "dpe_grade" else "#1f6f8b"
    )
    metrics = [("listing_count", "Advertisements", ",d")]
    if summary["meets_min_sample"].any():
        metrics.extend(
            [
                ("median_rent_eur", "Median rent (€/month)", ",.2f"),
                ("median_price_per_m2", "Median price (€/m²)", ".2f"),
            ]
        )
    figure = make_subplots(
        rows=1, cols=len(metrics), shared_yaxes=True, horizontal_spacing=0.06
    )
    for index, (field, label, fmt) in enumerate(metrics, start=1):
        values = summary[field]
        if field != "listing_count":
            values = values.where(summary["meets_min_sample"])
        figure.add_trace(
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color=colors,
                customdata=counts,
                text=counts if field == "listing_count" else None,
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    f"<b>%{{y}}</b><br>{label}: %{{x:{fmt}}}"
                    + ("<br>Advertisements: %{customdata}" if index > 1 else "")
                    + "<extra></extra>"
                ),
            ),
            row=1,
            col=index,
        )
        figure.update_xaxes(title_text=label, rangemode="tozero", row=1, col=index)
    figure.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=labels,
        autorange="reversed",
    )
    figure.update_layout(
        height=max(245, 34 * len(labels) + 70),
        margin={"l": 0, "r": 28, "t": 12, "b": 0},
        showlegend=False,
    )
    st.subheader(title)
    st.plotly_chart(figure, width="stretch", key=f"market_chart_{column}")


def _summary_table(summary: pd.DataFrame) -> None:
    dimensions = {
        "source_site": "Source",
        "urban_zone": "Urban zone",
        "arrondissement": "Arrondissement",
        "property_type_label": "Property type",
        "surface_band": "Surface band (m²)",
        "dpe_grade": "DPE",
        "furnishing_status": "Furnishing",
        "listing_count": "Ads",
        "share_of_listings_pct": "Share (%)",
        "share_of_graded_pct": "Known grades (%)",
        "share_of_zone_pct": "Zone share (%)",
        "share_of_dpe_grade_pct": "Grade share (%)",
    }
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


def _compare(df, column, title, summarize):
    summary = summarize(df)
    if column in df and df[column].isna().any():
        missing = df.loc[df[column].isna()].assign(**{column: UNKNOWN})
        unknown = summarize_by_group(missing, column, categories=(UNKNOWN,))
        summary = pd.concat([summary, unknown], ignore_index=True)
    if column == "urban_zone":
        summary[column] = summary[column].replace(ZONE_SHORT_LABELS)
    if column == "arrondissement":
        summary[column] = summary[column].astype(str)
    _comparison_chart(summary, column, title)
    with st.expander(f"{title} details"):
        _summary_table(summary)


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

    st.caption(
        f"Groups with fewer than {DEFAULT_MIN_GROUP_SIZE} advertisements show counts and shares only. "
        "Price and surface comparisons use medians."
    )
    geography, properties, energy, sources = st.tabs(
        ["Geography", "Properties", "Energy performance", "Sources"]
    )
    with geography:
        _compare(
            filtered,
            "arrondissement",
            "Arrondissements",
            summarize_by_arrondissement,
        )
        _compare(filtered, "urban_zone", "Urban zones", summarize_by_zone)
        with st.expander("Urban zone by property type"):
            cross = summarize_zone_by_property_type(filtered)
            cross["urban_zone"] = cross["zone_short"]
            st.caption(
                "This table includes advertisements with both a known zone and property type."
            )
            _summary_table(cross)

    with properties:
        _compare(
            filtered,
            "property_type_label",
            "Property types",
            summarize_by_property_type,
        )
        _compare(
            filtered,
            "surface_band",
            "Surface bands",
            summarize_by_surface_band,
        )

    with energy:
        grades, _ = summarize_dpe_distribution(filtered)
        _comparison_chart(grades, "dpe_grade", "Energy performance (DPE)")
        _summary_table(grades)
        with st.expander("DPE grade by furnishing status"):
            cross, excluded = summarize_dpe_by_furnishing(filtered)
            st.caption(
                f"Excluded {excluded:,} ads with missing DPE or unknown furnishing status."
            )
            _summary_table(cross)

    with sources:
        portals = summarize_by_portal(filtered)
        portals["source_site"] = portals["source_site"].map(PORTAL_LABELS)
        _comparison_chart(portals, "source_site", "Listing portals")
        _summary_table(portals)
