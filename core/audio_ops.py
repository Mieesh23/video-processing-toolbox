"""Audio merge and transformation helpers."""

from __future__ import annotations

from pathlib import Path

from app.constants import DEFAULT_AUDIO_BITRATE
from core.debug import log_info
from core.ffmpeg_utils import ffmpeg_command, run_subprocess


def merge_original_audio(source_video_with_audio: str, target_video_without_audio: str, output_video_path: str) -> None:
    """Take the video stream from the target and the audio stream from the source."""
    if not Path(source_video_with_audio).exists():
        raise FileNotFoundError(f"Missing audio source video: {source_video_with_audio}")
    if not Path(target_video_without_audio).exists():
        raise FileNotFoundError(f"Missing silent target video: {target_video_without_audio}")

    cmd = ffmpeg_command(
        "-y",
        "-i",
        target_video_without_audio,
        "-i",
        source_video_with_audio,
        "-c:v",
        "copy",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-shortest",
        output_video_path,
    )
    run_subprocess(cmd, quiet=True)
    log_info(f"Merged original audio into stylized video: {output_video_path}")


def shift_audio_pitch(
    source_video_with_audio: str,
    target_video_without_audio: str,
    output_video_path: str,
    semitones: float,
) -> None:
    """Pitch-shift the source audio and mux it onto the target video."""
    if not Path(source_video_with_audio).exists():
        raise FileNotFoundError(f"Missing audio source video: {source_video_with_audio}")
    if not Path(target_video_without_audio).exists():
        raise FileNotFoundError(f"Missing target video: {target_video_without_audio}")

    pitch_factor = 2 ** (semitones / 12.0)
    audio_chain = (
        f"asetrate=sample_rate*{pitch_factor:.9f},"
        f"aresample=sample_rate,"
        f"atempo={1.0 / pitch_factor:.9f}"
    )

    cmd = ffmpeg_command(
        "-y",
        "-i",
        target_video_without_audio,
        "-i",
        source_video_with_audio,
        "-filter_complex",
        f"[1:a]{audio_chain}[shifted]",
        "-map",
        "0:v:0",
        "-map",
        "[shifted]",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        DEFAULT_AUDIO_BITRATE,
        "-shortest",
        output_video_path,
    )
    run_subprocess(cmd, quiet=True)
    log_info(f"Pitch-shifted audio merged into video: {output_video_path}")


def apply_volume_gain(input_video_path: str, output_video_path: str, volume_gain_db: float) -> None:
    """Adjust volume while copying the video stream unchanged."""
    if not Path(input_video_path).exists():
        raise FileNotFoundError(f"Cannot adjust volume of missing video: {input_video_path}")

    cmd = ffmpeg_command(
        "-y",
        "-i",
        input_video_path,
        "-filter:a",
        f"volume={volume_gain_db}dB",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        DEFAULT_AUDIO_BITRATE,
        output_video_path,
    )
    run_subprocess(cmd, quiet=True)
    log_info(f"Applied volume gain of {volume_gain_db} dB: {output_video_path}")
