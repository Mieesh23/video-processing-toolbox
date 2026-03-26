"""Video reading, frame extraction, rebuilding, and compression helpers."""

from __future__ import annotations

import os
from pathlib import Path

import cv2

from app.config import FFMPEG_BIN
from core.debug import log_info, log_warn
from core.ffmpeg_utils import ffmpeg_command, ffprobe_stream_info, run_subprocess
from core.file_ops import clear_dir, purge_non_numbered_images


def verify_ffmpeg_available() -> None:
    """Check that FFmpeg is callable before the pipeline starts."""
    run_subprocess([FFMPEG_BIN, "-version"], quiet=True)
    log_info("FFmpeg is available.")


def extract_video_frames(video_path: str, output_dir: str) -> dict[str, float]:
    """Extract frames with FFmpeg and return basic timing metadata."""
    clear_dir(output_dir)
    if not Path(video_path).exists():
        raise FileNotFoundError(f"Cannot extract frames because video does not exist: {video_path}")

    output_pattern = str(Path(output_dir) / "%08d.png")
    cmd = ffmpeg_command("-y", "-i", video_path, "-vsync", "0", output_pattern)
    run_subprocess(cmd, quiet=True)
    purge_non_numbered_images(output_dir)

    metadata = ffprobe_stream_info(video_path)
    fps = 25.0
    duration = 0.0
    for stream in metadata.get("streams", []):
        if stream.get("codec_type") == "video":
            rate = stream.get("r_frame_rate", "25/1")
            if "/" in rate:
                num, den = rate.split("/")
                fps = float(num) / max(float(den), 1.0)
            duration = float(stream.get("duration", metadata.get("format", {}).get("duration", 0.0)))
            break

    log_info(f"Frame extraction completed. FPS={fps:.3f}, duration≈{duration:.2f}s")
    return {"fps": fps, "duration": duration}


def assemble_video_from_frames(frames_dir: str, output_video_path: str, fps: float) -> None:
    """Rebuild a silent video from numbered image frames."""
    frames_dir_path = Path(frames_dir)
    frame_paths = sorted(frames_dir_path.glob("*.png"))
    if not frame_paths:
        frame_paths = sorted(frames_dir_path.glob("*.jpg"))
    if not frame_paths:
        raise RuntimeError(f"No frames available for video assembly in {frames_dir}")

    first_frame = cv2.imread(str(frame_paths[0]))
    if first_frame is None:
        raise RuntimeError(f"Could not read the first frame: {frame_paths[0]}")

    height, width = first_frame.shape[:2]
    writer = cv2.VideoWriter(
        output_video_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for: {output_video_path}")

    written_frames = 0
    for frame_path in frame_paths:
        frame = cv2.imread(str(frame_path))
        if frame is None:
            log_warn(f"Skipping unreadable frame during assembly: {frame_path.name}")
            continue
        if frame.shape[:2] != (height, width):
            log_warn(f"Resizing mismatched frame {frame_path.name} to {width}x{height}")
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        writer.write(frame)
        written_frames += 1

    writer.release()
    log_info(f"Video assembly completed. Wrote {written_frames} frames to {output_video_path}")


def compress_video_stream(input_video_path: str, output_video_path: str, crf: int = 28, preset: str = "medium") -> None:
    """Compress a video with H.264 while keeping audio in AAC."""
    if not Path(input_video_path).exists():
        raise FileNotFoundError(f"Cannot compress missing video: {input_video_path}")

    cmd = ffmpeg_command(
        "-y",
        "-i",
        input_video_path,
        "-vcodec",
        "libx264",
        "-crf",
        str(crf),
        "-preset",
        preset,
        "-acodec",
        "aac",
        "-b:a",
        "192k",
        output_video_path,
    )
    run_subprocess(cmd, quiet=True)
    before = os.path.getsize(input_video_path)
    after = os.path.getsize(output_video_path)
    log_info(f"Compression completed. Size changed from {before} bytes to {after} bytes.")
