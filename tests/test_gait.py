"""Tests for gait cycle detection."""

import numpy as np
import pytest
from motionmd.pose import PoseFrame
from motionmd.gait import detect_gait_cycles


def make_frames(n: int, fps: float, ankle_y_left: np.ndarray, ankle_y_right: np.ndarray) -> list:
    """Build synthetic PoseFrame list with controlled ankle Y values."""
    frames = []
    left_idx = 27   # LEFT_ANKLE
    right_idx = 28  # RIGHT_ANKLE

    for i in range(n):
        lm = np.zeros((33, 4))
        lm[left_idx, 1] = ankle_y_left[i]
        lm[right_idx, 1] = ankle_y_right[i]
        frames.append(PoseFrame(
            frame_idx=i,
            timestamp_s=i / fps,
            landmarks=lm,
            detected=True,
        ))
    return frames


def test_detect_no_cycles_flat_signal():
    n, fps = 60, 30.0
    flat = np.ones(n) * 0.5
    summary = detect_gait_cycles(make_frames(n, fps, flat, flat), fps=fps)
    assert summary.stride_count == 0
    assert summary.cadence_steps_per_min == 0.0


def test_detect_cycles_sinusoidal():
    n, fps = 300, 30.0
    t = np.linspace(0, 4 * np.pi, n)
    # Two full oscillations per leg -> expect ~2 cycles per side
    ankle_y = 0.5 + 0.1 * np.sin(t)
    summary = detect_gait_cycles(make_frames(n, fps, ankle_y, ankle_y), fps=fps)
    assert summary.stride_count > 0
    assert summary.cadence_steps_per_min > 0


def test_empty_frames():
    summary = detect_gait_cycles([], fps=30.0)
    assert summary.stride_count == 0
