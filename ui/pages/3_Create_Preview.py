from __future__ import annotations

import os

import streamlit as st

from app.config import OUTPUT_DIR, PREVIEW_DIR
from core.preview_ops import build_preview_clip
from ui.components.sidebar import render_sidebar_header
from ui.components.status_box import show_status

st.title("Create Preview")
render_sidebar_header()

available_outputs = [f for f in os.listdir(OUTPUT_DIR) if f.lower().endswith((".mp4", ".mov", ".m4v", ".avi", ".mkv"))]
if not available_outputs:
    st.warning("No output videos found in data/output. Run the main pipeline first.")
else:
    selected = st.selectbox("Select processed video", available_outputs)
    duration = st.slider("Segment duration per preview section", min_value=2, max_value=20, value=5)
    if st.button("Generate preview", use_container_width=True):
        input_video = str(OUTPUT_DIR / selected)
        output_video = str(PREVIEW_DIR / f"preview_{selected}")
        try:
            build_preview_clip(input_video, output_video, segment_duration_seconds=duration)
            show_status("Preview", f"Preview created at {output_video}", kind="success")
            st.video(output_video)
        except Exception as exc:
            show_status("Preview error", str(exc), kind="error")
            st.exception(exc)
