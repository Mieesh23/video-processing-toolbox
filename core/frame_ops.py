"""Frame-specific helpers."""

from __future__ import annotations

import re
from pathlib import Path

from core.debug import log_info, log_warn


NUMBERED_FRAME_PATTERN = re.compile(r"^\d+\.(png|jpg|jpeg)$", re.IGNORECASE)


def list_numbered_frames(directory: str | Path) -> list[Path]:
    directory = Path(directory)
    if not directory.exists():
        log_warn(f"Frame directory does not exist: {directory}")
        return []

    valid_files = [
        path for path in directory.iterdir() if path.is_file() and NUMBERED_FRAME_PATTERN.match(path.name)
    ]
    valid_files.sort(key=lambda item: int(item.stem))
    log_info(f"Found {len(valid_files)} numbered frames in {directory}")
    return valid_files
