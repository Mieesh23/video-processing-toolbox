"""Reusable sidebar helpers."""

from __future__ import annotations

import streamlit as st


def render_sidebar_header() -> None:
    st.sidebar.title("Toolbox Controls")
    st.sidebar.caption("Local demo interface for the video processing repo.")
