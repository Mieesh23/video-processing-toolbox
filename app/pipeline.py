"""High-level orchestration for the full video processing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import (
    DEFAULT_OUTPUT_CRF,
    DEFAULT_OUTPUT_PRESET,
    DEFAULT_STYLE_MODEL_REGISTRY,
    OUTPUT_DIR,
    PREVIEW_DIR,
    TMP_DIR,
    ensure_project_directories,
)
from core.audio_ops import apply_volume_gain, merge_original_audio, shift_audio_pitch
from core.debug import log_error, log_info, log_warn
from core.file_ops import make_clean_workspace, safe_stem
from core.frame_ops import list_numbered_frames
from core.preview_ops import build_preview_clip
from core.transforms import flip_video_stream, speed_up_or_slow_down_video
from core.video_io import assemble_video_from_frames, extract_video_frames, verify_ffmpeg_available
from core.watermark_ops import overlay_watermark_on_video
from style.inference import resolve_best_device, run_style_inference


def render_full_video_pipeline(
    input_video_path: str,
    style_name: str,
    flip_mode: str = "none",
    audio_mode: str = "keep_original",
    pitch_shift_semitones: float = 0.0,
    volume_gain_db: float = 0.0,
    add_watermark: bool = False,
    watermark_path: str | None = None,
    compress_output: bool = True,
    playback_speed: float = 1.0,
    style_registry: dict[str, str] | None = None,
    create_preview: bool = True,
) -> dict[str, Any]:
    """Run the full processing pipeline and return generated file paths.

    The function is intentionally verbose and defensive so that debugging is easier
    when something breaks on a local machine.
    """
    ensure_project_directories()
    verify_ffmpeg_available()

    style_registry = style_registry or DEFAULT_STYLE_MODEL_REGISTRY
    if style_name not in style_registry:
        raise ValueError(f"Unknown style '{style_name}'. Available styles: {list(style_registry.keys())}")

    model_path = style_registry[style_name]
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Style model does not exist: {model_path}. Put the weight file into assets/styles/."
        )

    input_path = Path(input_video_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input video does not exist: {input_video_path}")

    log_info("Starting full video processing pipeline.")
    log_info(f"Input video: {input_path}")
    log_info(f"Selected style: {style_name}")

    video_id = safe_stem(input_path.name)
    workspace = make_clean_workspace(TMP_DIR / video_id)

    source_video = input_path
    prepared_video = workspace / "prepared_input.mp4"
    frame_buffer = workspace / "frames"
    stylized_frame_buffer = workspace / "stylized_frames"
    silent_stylized_video = workspace / f"{video_id}_{style_name}_silent.mp4"
    final_video = OUTPUT_DIR / f"{video_id}_{style_name}.mp4"
    preview_video = PREVIEW_DIR / f"{video_id}_{style_name}_preview.mp4"

    if flip_mode != "none":
        log_info(f"Applying flip mode '{flip_mode}' before frame extraction.")
        flip_video_stream(str(source_video), str(prepared_video), flip_mode=flip_mode)
        source_video = prepared_video
    else:
        log_info("No flip requested. Using original input stream as-is.")

    if playback_speed != 1.0:
        speed_adjusted = workspace / "speed_adjusted.mp4"
        log_info(f"Applying playback speed factor: {playback_speed}")
        speed_up_or_slow_down_video(str(source_video), str(speed_adjusted), speed_factor=playback_speed)
        source_video = speed_adjusted
    else:
        log_info("Playback speed remains unchanged.")

    frame_meta = extract_video_frames(str(source_video), str(frame_buffer))
    frame_list = list_numbered_frames(frame_buffer)
    if not frame_list:
        raise RuntimeError("Frame extraction finished, but no frames were found in the frame buffer.")

    device = resolve_best_device()
    run_style_inference(
        model_path=model_path,
        input_dir=str(frame_buffer),
        output_dir=str(stylized_frame_buffer),
        device=device,
        batch_size=4,
    )

    stylized_frames = list_numbered_frames(stylized_frame_buffer)
    if not stylized_frames:
        raise RuntimeError("Style inference finished, but no stylized frames were produced.")

    assemble_video_from_frames(
        frames_dir=str(stylized_frame_buffer),
        output_video_path=str(silent_stylized_video),
        fps=frame_meta["fps"],
    )

    current_video = silent_stylized_video

    if audio_mode == "keep_original":
        with_audio = workspace / "with_audio.mp4"
        log_info("Merging original audio into stylized video.")
        merge_original_audio(str(input_path), str(current_video), str(with_audio))
        current_video = with_audio
    elif audio_mode == "pitch_shift":
        pitched = workspace / "with_pitch.mp4"
        log_info(f"Applying pitch shift with {pitch_shift_semitones} semitones.")
        shift_audio_pitch(
            source_video_with_audio=str(input_path),
            target_video_without_audio=str(current_video),
            output_video_path=str(pitched),
            semitones=pitch_shift_semitones,
        )
        current_video = pitched
    elif audio_mode == "mute":
        log_warn("Mute mode selected. Final video will stay without audio.")
    else:
        raise ValueError(f"Unsupported audio mode: {audio_mode}")

    if volume_gain_db != 0.0 and audio_mode != "mute":
        louder_or_quieter = workspace / "adjusted_volume.mp4"
        log_info(f"Applying volume gain of {volume_gain_db} dB.")
        apply_volume_gain(str(current_video), str(louder_or_quieter), volume_gain_db=volume_gain_db)
        current_video = louder_or_quieter
    else:
        log_info("No volume change requested or video is muted.")

    if add_watermark:
        if not watermark_path:
            log_warn("Watermark enabled but no watermark path provided. Skipping watermark step.")
        else:
            watermarked = workspace / "watermarked.mp4"
            log_info(f"Overlaying watermark from: {watermark_path}")
            overlay_watermark_on_video(
                input_video=str(current_video),
                output_video=str(watermarked),
                watermark_image=str(watermark_path),
                position="bottom-right",
            )
            current_video = watermarked
    else:
        log_info("No watermark requested.")

    if compress_output:
        from core.video_io import compress_video_stream

        log_info("Compressing final output for a smaller file size.")
        compress_video_stream(
            input_video_path=str(current_video),
            output_video_path=str(final_video),
            crf=DEFAULT_OUTPUT_CRF,
            preset=DEFAULT_OUTPUT_PRESET,
        )
    else:
        log_info("Compression disabled. Copying current output as final result.")
        final_video.write_bytes(Path(current_video).read_bytes())

    preview_exists = False
    if create_preview:
        try:
            build_preview_clip(
                input_video_path=str(final_video),
                output_video_path=str(preview_video),
                segment_duration_seconds=5,
            )
            preview_exists = preview_video.exists()
        except Exception as exc:
            log_warn(f"Preview generation failed, but the main pipeline succeeded: {exc}")
    else:
        log_info("Preview generation disabled by configuration.")

    log_info("Pipeline finished successfully.")
    return {
        "final_video_path": str(final_video),
        "preview_video_path": str(preview_video if preview_exists else ""),
        "workspace_dir": str(workspace),
        "frame_count": len(frame_list),
        "fps": frame_meta["fps"],
        "style_name": style_name,
        "device": str(device),
    }
