"""Landing page for the Streamlit interface."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Video Processing Toolbox",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🎬 Video Processing Toolbox")
st.caption(
    "A local toolbox for neural style transfer, audio transformation, watermarking, previews, thumbnails, and custom style-model training."
)

st.markdown(
    """
### What this app can do
- Stylize videos with feed-forward neural style transfer
- Change playback speed, audio pitch, and volume
- Overlay watermarks
- Generate preview clips
- Create before/after thumbnails
- Train custom `.pth` style models

Use the pages in the sidebar to explore each workflow.
"""
)
