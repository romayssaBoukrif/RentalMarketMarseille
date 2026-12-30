"""Shared Plotly presentation for the observatory's native Streamlit themes."""

import plotly.graph_objects as go
import streamlit as st

BLUE = "#327FB3"
TEAL = "#108780"
FURNISHING_COLORS = (BLUE, "#CC6B1F")
GREY = "#8294A1"


def show_chart(figure: go.Figure, key: str) -> None:
    """Keep the text, axes and hover panel in sync with Streamlit's theme."""
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_size=13,
        hoverlabel={"font_size": 14, "namelength": -1},
        legend_font_size=13,
    )
    figure.update_xaxes(automargin=True, title_standoff=12, tickfont_size=12)
    figure.update_yaxes(automargin=True, title_standoff=12, tickfont_size=12)
    st.plotly_chart(
        figure,
        width="stretch",
        theme="streamlit",
        key=key,
        config={"displaylogo": False, "responsive": True},
    )
