"""Helpers for generating short preview clips."""

from __future__ import annotations

from pathlib import Path

from core.debug import log_info
from core.ffmpeg_utils import ffmpeg_command, ffprobe_stream_info, run_subprocess


def build_preview_clip(
    input_video_path: str,
    output_video_path: str,
    segment_duration_seconds: int = 5,
) -> None:
    """Build a short teaser from the start, middle, and end of a video."""
    if not Path(input_video_path).exists():
        raise FileNotFoundError(f"Cannot build preview from missing video: {input_video_path}")

    metadata = ffprobe_stream_info(input_video_path)
    duration = float(metadata.get("format", {}).get("duration", 0.0))
    if duration <= segment_duration_seconds * 3:
        log_info("Input video is short. Creating a simple preview from the first segment only.")
        cmd = ffmpeg_command(
            "-y",
            "-i",
            input_video_path,
            "-t",
            str(segment_duration_seconds),
            output_video_path,
        )
        run_subprocess(cmd, quiet=True)
        return

    start_a = 0
    start_b = max((duration / 2.0) - (segment_duration_seconds / 2.0), 0)
    start_c = max(duration - segment_duration_seconds, 0)

    filter_complex = (
        f"[0:v]trim=start={start_a}:end={start_a + segment_duration_seconds},setpts=PTS-STARTPTS[v0];"
        f"[0:a]atrim=start={start_a}:end={start_a + segment_duration_seconds},asetpts=PTS-STARTPTS[a0];"
        f"[0:v]trim=start={start_b}:end={start_b + segment_duration_seconds},setpts=PTS-STARTPTS[v1];"
        f"[0:a]atrim=start={start_b}:end={start_b + segment_duration_seconds},asetpts=PTS-STARTPTS[a1];"
        f"[0:v]trim=start={start_c}:end={start_c + segment_duration_seconds},setpts=PTS-STARTPTS[v2];"
        f"[0:a]atrim=start={start_c}:end={start_c + segment_duration_seconds},asetpts=PTS-STARTPTS[a2];"
        "[v0][a0][v1][a1][v2][a2]concat=n=3:v=1:a=1[outv][outa]"
    )

    cmd = ffmpeg_command(
        "-y",
        "-i",
        input_video_path,
        "-filter_complex",
        filter_complex,
        "-map",
        "[outv]",
        "-map",
        "[outa]",
        output_video_path,
    )
    run_subprocess(cmd, quiet=True)
    log_info(f"Preview clip generated at: {output_video_path}")
