"""Thumbnail creation helpers for before/after comparisons."""

from __future__ import annotations

from pathlib import Path

from moviepy.editor import VideoFileClip
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

from core.debug import log_info


def parse_timestamp(timestamp: str) -> float:
    parts = [int(piece) for piece in timestamp.split(":")]
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + part
    return float(seconds)


def create_side_by_side_thumbnail(
    original_video_path: str,
    processed_video_path: str,
    timestamp: str,
    output_image_path: str,
    mirror_original: bool = True,
    overlay_text: str | None = None,
    font_path: str | None = None,
) -> None:
    """Create a side-by-side thumbnail from two videos at the same timestamp."""
    if not Path(original_video_path).exists():
        raise FileNotFoundError(f"Original video not found: {original_video_path}")
    if not Path(processed_video_path).exists():
        raise FileNotFoundError(f"Processed video not found: {processed_video_path}")

    t = parse_timestamp(timestamp)
    with VideoFileClip(original_video_path) as original_clip, VideoFileClip(processed_video_path) as processed_clip:
        original_frame = Image.fromarray(original_clip.get_frame(t))
        processed_frame = Image.fromarray(processed_clip.get_frame(t))

    if mirror_original:
        original_frame = ImageOps.mirror(original_frame)

    target_height = min(original_frame.height, processed_frame.height)
    original_resized = original_frame.resize(
        (int(original_frame.width * target_height / original_frame.height), target_height),
        resample=Image.LANCZOS,
    )
    processed_resized = processed_frame.resize(
        (int(processed_frame.width * target_height / processed_frame.height), target_height),
        resample=Image.LANCZOS,
    )

    combined = Image.new("RGB", (original_resized.width + processed_resized.width, target_height))
    combined.paste(original_resized, (0, 0))
    combined.paste(processed_resized, (original_resized.width, 0))

    combined = ImageEnhance.Contrast(combined).enhance(1.05)
    combined = ImageEnhance.Color(combined).enhance(1.10)

    if overlay_text:
        draw = ImageDraw.Draw(combined)
        try:
            font = ImageFont.truetype(font_path, 54) if font_path else ImageFont.load_default()
        except Exception:
            font = ImageFont.load_default()
        draw.text((30, 30), overlay_text, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))

    Path(output_image_path).parent.mkdir(parents=True, exist_ok=True)
    combined.save(output_image_path)
    log_info(f"Thumbnail written to: {output_image_path}")
