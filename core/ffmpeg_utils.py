"""Utility functions around FFmpeg and FFprobe calls."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from app.config import FFMPEG_BIN, FFPROBE_BIN
from core.debug import log_error, log_info


def run_subprocess(command: list[str], quiet: bool = False) -> subprocess.CompletedProcess:
    """Run a subprocess and surface readable debug information if it fails."""
    log_info(f"Running command: {' '.join(command)}")
    result = subprocess.run(
        command,
        capture_output=quiet,
        text=True,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip() if result.stderr else "<no stderr output>"
        log_error(f"Command failed with exit code {result.returncode}: {stderr}")
        raise RuntimeError(stderr)
    return result


def ffmpeg_command(*args: str) -> list[str]:
    return [FFMPEG_BIN, *args]


def ffprobe_stream_info(video_path: str) -> dict:
    """Read stream metadata using ffprobe."""
    if not Path(video_path).exists():
        raise FileNotFoundError(f"Cannot probe missing media file: {video_path}")

    cmd = [
        FFPROBE_BIN,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        video_path,
    ]
    result = run_subprocess(cmd, quiet=True)
    return json.loads(result.stdout)
