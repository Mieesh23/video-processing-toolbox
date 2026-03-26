from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from app.config import DEFAULT_STYLE_MODEL_REGISTRY, INPUT_DIR, OUTPUT_DIR, PREVIEW_DIR, DEFAULT_WATERMARK_PATH
from app.pipeline import render_full_video_pipeline
from ui.components.comparison_view import render_video_comparison
from ui.components.sidebar import render_sidebar_header
from ui.components.status_box import show_status

st.title("Process Video")
render_sidebar_header()

input_mode = st.radio("Input source", ["Use local video", "Upload video"], horizontal=True)
selected_video_path: str | None = None

if input_mode == "Use local video":
    local_videos = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith((".mp4", ".mov", ".m4v", ".avi", ".mkv"))]
    if local_videos:
        selected_name = st.selectbox("Select a local input video", local_videos)
        selected_video_path = str(INPUT_DIR / selected_name)
    else:
        st.warning("No local videos found in data/input.")
else:
    uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "m4v", "avi", "mkv"])
    if uploaded is not None:
        temp_path = INPUT_DIR / uploaded.name
        with open(temp_path, "wb") as handle:
            handle.write(uploaded.read())
        selected_video_path = str(temp_path)
        show_status("Upload", f"Saved uploaded file to {temp_path}", kind="success")

style_name = st.selectbox("Style model", list(DEFAULT_STYLE_MODEL_REGISTRY.keys()))
flip_mode = st.selectbox("Flip mode", ["none", "horizontal", "vertical", "both"])
audio_mode = st.selectbox("Audio mode", ["keep_original", "pitch_shift", "mute"])
pitch_shift = st.slider("Pitch shift (semitones)", min_value=-12, max_value=12, value=2)
volume_gain = st.slider("Volume gain (dB)", min_value=-20.0, max_value=20.0, value=0.0, step=0.5)
playback_speed = st.slider("Playback speed", min_value=0.25, max_value=3.0, value=1.0, step=0.05)
add_watermark = st.checkbox("Add watermark", value=False)
watermark_path = st.text_input("Watermark PNG path", value=str(DEFAULT_WATERMARK_PATH))
compress_output = st.checkbox("Compress final video", value=True)
create_preview = st.checkbox("Create preview clip", value=True)

run_button = st.button("Run pipeline", use_container_width=True)

if run_button:
    if not selected_video_path:
        show_status("Validation", "Please select or upload a video first.", kind="error")
    else:
        with st.spinner("Running full video pipeline. This may take a while for longer videos."):
            try:
                result = render_full_video_pipeline(
                    input_video_path=selected_video_path,
                    style_name=style_name,
                    flip_mode=flip_mode,
                    audio_mode=audio_mode,
                    pitch_shift_semitones=float(pitch_shift),
                    volume_gain_db=float(volume_gain),
                    add_watermark=add_watermark,
                    watermark_path=watermark_path,
                    compress_output=compress_output,
                    playback_speed=float(playback_speed),
                    create_preview=create_preview,
                )
                show_status("Pipeline", "Video processing completed successfully.", kind="success")
                st.json(result)

                final_output = result["final_video_path"]
                preview_output = result["preview_video_path"]

                render_video_comparison(
                    left_title="Input video",
                    left_path=selected_video_path,
                    right_title="Processed video",
                    right_path=final_output,
                )

                if preview_output and Path(preview_output).exists():
                    st.subheader("Preview clip")
                    st.video(preview_output)

                st.subheader("Output folders")
                st.write(f"Main outputs: `{OUTPUT_DIR}`")
                st.write(f"Preview outputs: `{PREVIEW_DIR}`")
            except Exception as exc:
                show_status("Pipeline error", str(exc), kind="error")
                st.exception(exc)
