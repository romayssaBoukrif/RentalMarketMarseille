"""Shared controls for the active view."""

import streamlit as st


def _reset(keys: tuple[str, ...]) -> None:
    for key in keys:
        st.session_state.pop(key, None)


def filter_header(title: str, keys: tuple[str, ...]) -> None:
    with st.sidebar.container(horizontal=True, vertical_alignment="center"):
        st.subheader(title, width="stretch")
        st.button(
            "Reset",
            icon=":material/restart_alt:",
            key="reset_filters",
            on_click=_reset,
            args=(keys,),
        )
