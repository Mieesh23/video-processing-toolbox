"""Watermark generation and overlay helpers."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from core.debug import log_info
from core.ffmpeg_utils import ffmpeg_command, run_subprocess


def create_text_watermark(
    text: str,
    output_image_path: str,
    font_path: str | None = None,
    font_size: int = 48,
    padding: int = 24,
) -> None:
    """Create a transparent text watermark PNG."""
    try:
        font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    dummy = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    canvas = Image.new("RGBA", (text_width + 2 * padding, text_height + 2 * padding), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    for dx in (-2, -1, 1, 2):
        for dy in (-2, -1, 1, 2):
            draw.text((padding + dx, padding + dy), text, font=font, fill=(0, 0, 0, 160))
    draw.text((padding, padding), text, font=font, fill=(255, 255, 255, 220))

    Path(output_image_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_image_path)
    log_info(f"Created text watermark image: {output_image_path}")


def overlay_watermark_on_video(
    input_video: str,
    output_video: str,
    watermark_image: str,
    position: str = "bottom-right",
    margin: int = 20,
) -> None:
    """Overlay a PNG watermark onto a video."""
    if not Path(input_video).exists():
        raise FileNotFoundError(f"Cannot watermark missing video: {input_video}")
    if not Path(watermark_image).exists():
        raise FileNotFoundError(f"Cannot watermark video because watermark image is missing: {watermark_image}")

    positions = {
        "bottom-right": f"main_w-overlay_w-{margin}:main_h-overlay_h-{margin}",
        "bottom-left": f"{margin}:main_h-overlay_h-{margin}",
        "top-right": f"main_w-overlay_w-{margin}:{margin}",
        "top-left": f"{margin}:{margin}",
    }
    if position not in positions:
        raise ValueError(f"Unsupported watermark position: {position}")

    cmd = ffmpeg_command(
        "-y",
        "-i",
        input_video,
        "-i",
        watermark_image,
        "-filter_complex",
        f"overlay={positions[position]}",
        "-codec:a",
        "copy",
        output_video,
    )
    run_subprocess(cmd, quiet=True)
    log_info(f"Watermark overlay completed: {output_video}")
