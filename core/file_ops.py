"""Filesystem helpers used throughout the project."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from core.debug import log_info, log_warn


def safe_stem(filename: str) -> str:
    """Convert a filename into a filesystem-safe stem."""
    stem = Path(filename).stem.lower().strip()
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem)
    stem = re.sub(r"_+", "_", stem).strip("_")
    return stem or "video_item"


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def clear_dir(path: str | Path) -> Path:
    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_clean_workspace(path: str | Path) -> Path:
    workspace = clear_dir(path)
    log_info(f"Created fresh workspace: {workspace}")
    for subdir in [workspace / "frames", workspace / "stylized_frames"]:
        subdir.mkdir(parents=True, exist_ok=True)
        log_info(f"Prepared workspace subdirectory: {subdir}")
    return workspace


def copy_file(source: str | Path, target: str | Path) -> Path:
    source_path = Path(source)
    target_path = Path(target)
    if not source_path.exists():
        raise FileNotFoundError(f"Cannot copy a missing file: {source_path}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, target_path)
    log_info(f"Copied file from {source_path} to {target_path}")
    return target_path


def purge_non_numbered_images(directory: str | Path) -> None:
    """Delete files that do not follow a numbered frame pattern like 00000001.png."""
    directory = Path(directory)
    if not directory.exists():
        log_warn(f"Cannot purge odd files because directory does not exist: {directory}")
        return

    pattern = re.compile(r"^\d+\.(png|jpg|jpeg)$", re.IGNORECASE)
    for item in directory.iterdir():
        if item.is_file() and not pattern.match(item.name):
            log_warn(f"Removing non-numbered helper file from frame directory: {item.name}")
            item.unlink(missing_ok=True)
