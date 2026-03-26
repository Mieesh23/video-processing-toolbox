"""Simple timestamped logging helpers for local debugging."""

from __future__ import annotations

from datetime import datetime


def _stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log_info(message: str) -> None:
    print(f"[INFO  {_stamp()}] {message}")


def log_warn(message: str) -> None:
    print(f"[WARN  {_stamp()}] {message}")


def log_error(message: str) -> None:
    print(f"[ERROR {_stamp()}] {message}")
