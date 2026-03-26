"""General-purpose video transformations."""

from __future__ import annotations

from pathlib import Path

from core.debug import log_info
from core.ffmpeg_utils import ffmpeg_command, run_subprocess


def flip_video_stream(input_video_path: str, output_video_path: str, flip_mode: str) -> None:
    """Flip a video using FFmpeg filters."""
    if not Path(input_video_path).exists():
        raise FileNotFoundError(f"Cannot flip missing video: {input_video_path}")

    filter_map = {
        "horizontal": "hflip",
        "vertical": "vflip",
        "both": "hflip,vflip",
    }
    if flip_mode not in filter_map:
        raise ValueError(f"Unsupported flip mode: {flip_mode}")

    cmd = ffmpeg_command(
        "-y",
        "-i",
        input_video_path,
        "-vf",
        filter_map[flip_mode],
        "-c:a",
        "copy",
        output_video_path,
    )
    run_subprocess(cmd, quiet=True)
    log_info(f"Flip transformation complete: {output_video_path}")


def speed_up_or_slow_down_video(input_video_path: str, output_video_path: str, speed_factor: float) -> None:
    """Adjust playback speed for both audio and video."""
    if not Path(input_video_path).exists():
        raise FileNotFoundError(f"Cannot change speed of missing video: {input_video_path}")
    if speed_factor <= 0:
        raise ValueError("Speed factor must be positive.")

    video_filter = f"setpts={1.0 / speed_factor:.8f}*PTS"
    audio_filter = _build_atempo_chain(speed_factor)

    cmd = ffmpeg_command(
        "-y",
        "-i",
        input_video_path,
        "-filter:v",
        video_filter,
        "-filter:a",
        audio_filter,
        output_video_path,
    )
    run_subprocess(cmd, quiet=True)
    log_info(f"Speed transformation complete: {output_video_path}")


def _build_atempo_chain(speed_factor: float) -> str:
    """FFmpeg's atempo supports 0.5-2.0 per stage, so chain it if needed."""
    parts: list[str] = []
    remaining = speed_factor
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        parts.append("atempo=0.5")
        remaining /= 0.5
    parts.append(f"atempo={remaining:.8f}")
    return ",".join(parts)
