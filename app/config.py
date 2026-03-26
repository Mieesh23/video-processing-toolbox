"""Project configuration and path helpers."""

from __future__ import annotations

import shutil
from pathlib import Path

from app.constants import DEFAULT_VIDEO_CRF, DEFAULT_VIDEO_PRESET

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
DATA_DIR = PROJECT_ROOT / "data"

INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"
PREVIEW_DIR = DATA_DIR / "previews"
THUMBNAIL_DIR = DATA_DIR / "thumbnails"
TMP_DIR = DATA_DIR / "tmp"

STYLE_MODEL_DIR = ASSETS_DIR / "styles"
STYLE_IMAGE_DIR = ASSETS_DIR / "style_images"
FONT_DIR = ASSETS_DIR / "fonts"
WATERMARK_DIR = ASSETS_DIR / "watermarks"

FFMPEG_BIN = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE_BIN = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"

DEFAULT_STYLE_MODEL_REGISTRY = {
    "mosaic": str(STYLE_MODEL_DIR / "mosaic.pth"),
    "wave": str(STYLE_MODEL_DIR / "wave.pth"),
    "custom_style": str(STYLE_MODEL_DIR / "custom_style.pth"),
}

DEFAULT_FONT_PATH = FONT_DIR / "demo_font.ttf"
DEFAULT_WATERMARK_PATH = WATERMARK_DIR / "demo_logo.png"
DEFAULT_OUTPUT_CRF = DEFAULT_VIDEO_CRF
DEFAULT_OUTPUT_PRESET = DEFAULT_VIDEO_PRESET


def ensure_project_directories() -> None:
    """Create all commonly used directories if they do not exist yet."""
    for path in [
        INPUT_DIR,
        OUTPUT_DIR,
        PREVIEW_DIR,
        THUMBNAIL_DIR,
        TMP_DIR,
        STYLE_MODEL_DIR,
        STYLE_IMAGE_DIR,
        FONT_DIR,
        WATERMARK_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
