"""CLI entrypoint for the toolbox."""

from __future__ import annotations

import argparse
import json

from app.pipeline import render_full_video_pipeline
from core.debug import log_error, log_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Video Processing Toolbox CLI")
    parser.add_argument("--input", required=True, help="Path to the input video")
    parser.add_argument("--style", required=True, help="Style key from the registry")
    parser.add_argument("--flip", default="none", choices=["none", "horizontal", "vertical", "both"])
    parser.add_argument(
        "--audio-mode",
        default="keep_original",
        choices=["keep_original", "pitch_shift", "mute"],
    )
    parser.add_argument("--pitch", type=float, default=0.0, help="Pitch shift in semitones")
    parser.add_argument("--volume", type=float, default=0.0, help="Volume gain in decibels")
    parser.add_argument("--watermark", action="store_true", help="Enable watermark overlay")
    parser.add_argument("--watermark-path", default=None, help="Path to watermark PNG")
    parser.add_argument("--no-compress", action="store_true", help="Disable final compression")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed factor")
    parser.add_argument("--no-preview", action="store_true", help="Disable preview generation")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        result = render_full_video_pipeline(
            input_video_path=args.input,
            style_name=args.style,
            flip_mode=args.flip,
            audio_mode=args.audio_mode,
            pitch_shift_semitones=args.pitch,
            volume_gain_db=args.volume,
            add_watermark=args.watermark,
            watermark_path=args.watermark_path,
            compress_output=not args.no_compress,
            playback_speed=args.speed,
            create_preview=not args.no_preview,
        )
        log_info("CLI pipeline execution completed successfully.")
        print(json.dumps(result, indent=2))
    except Exception as exc:
        log_error(f"Pipeline failed: {exc}")
        raise


if __name__ == "__main__":
    main()
