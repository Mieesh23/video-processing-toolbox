from __future__ import annotations

import os

import streamlit as st

from app.config import INPUT_DIR, OUTPUT_DIR, THUMBNAIL_DIR
from core.thumbnail_ops import create_side_by_side_thumbnail
from ui.components.sidebar import render_sidebar_header
from ui.components.status_box import show_status

st.title("Create Thumbnail")
render_sidebar_header()

input_videos = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith((".mp4", ".mov", ".m4v", ".avi", ".mkv"))]
output_videos = [f for f in os.listdir(OUTPUT_DIR) if f.lower().endswith((".mp4", ".mov", ".m4v", ".avi", ".mkv"))]

if not input_videos or not output_videos:
    st.warning("You need at least one input video and one processed output video.")
else:
    original_video = st.selectbox("Original video", input_videos)
    processed_video = st.selectbox("Processed video", output_videos)
    timestamp = st.text_input("Timestamp (mm:ss or hh:mm:ss)", value="00:05")
    overlay_text = st.text_input("Optional overlay text", value="Before / After")

    if st.button("Create thumbnail", use_container_width=True):
        output_image = str(THUMBNAIL_DIR / f"thumbnail_{os.path.splitext(processed_video)[0]}.png")
        try:
            create_side_by_side_thumbnail(
                original_video_path=str(INPUT_DIR / original_video),
                processed_video_path=str(OUTPUT_DIR / processed_video),
                timestamp=timestamp,
                output_image_path=output_image,
                overlay_text=overlay_text,
            )
            show_status("Thumbnail", f"Thumbnail saved to {output_image}", kind="success")
            st.image(output_image)
        except Exception as exc:
            show_status("Thumbnail error", str(exc), kind="error")
            st.exception(exc)
