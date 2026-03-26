"""Reusable status rendering helper."""

from __future__ import annotations

import streamlit as st


def show_status(title: str, message: str, kind: str = "info") -> None:
    if kind == "success":
        st.success(f"{title}: {message}")
    elif kind == "warning":
        st.warning(f"{title}: {message}")
    elif kind == "error":
        st.error(f"{title}: {message}")
    else:
        st.info(f"{title}: {message}")
