"""Video and webcam ingestion — frame extraction and source management."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import cv2
import numpy as np


def iter_frames(source: str | int, max_frames: int | None = None) -> Generator[np.ndarray, None, None]:
    """Yield BGR frames from a video file path or webcam index.

    Args:
        source: Path to video file or integer webcam index (e.g. 0).
        max_frames: Stop after this many frames. None = read until end.

    Yields:
        BGR numpy arrays of shape (H, W, 3).
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {source}")

    count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield frame
            count += 1
            if max_frames is not None and count >= max_frames:
                break
    finally:
        cap.release()


def video_metadata(path: str | Path) -> dict:
    """Return basic metadata for a video file.

    Returns:
        Dict with keys: fps, frame_count, width, height, duration_s.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")

    meta = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    meta["duration_s"] = meta["frame_count"] / meta["fps"] if meta["fps"] > 0 else 0.0
    cap.release()
    return meta
