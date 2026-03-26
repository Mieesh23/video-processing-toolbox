"""Simple comparison UI helper."""

from __future__ import annotations

import streamlit as st


def render_video_comparison(left_title: str, left_path: str, right_title: str, right_path: str) -> None:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader(left_title)
        if left_path:
            st.video(left_path)
    with col2:
        st.subheader(right_title)
        if right_path:
            st.video(right_path)
