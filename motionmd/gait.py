"""Gait cycle detection — cadence, stride length, stance/swing phase."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks
from dataclasses import dataclass

from .pose import PoseFrame, landmark_index


@dataclass
class GaitCycle:
    """A single detected gait cycle (heel-strike to heel-strike)."""
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    side: str  # 'left' or 'right'

    @property
    def duration_s(self) -> float:
        return self.end_time_s - self.start_time_s


@dataclass
class GaitSummary:
    """Aggregate gait statistics for a full analysis session."""

    cycles: list[GaitCycle]
    cadence_steps_per_min: float
    mean_cycle_duration_s: float
    stride_count: int


def detect_gait_cycles(
    frames: List[PoseFrame],
    fps: float,
    min_prominence: float = 0.02,
) -> GaitSummary:
    """Detect gait cycles from a sequence of PoseFrames using vertical ankle motion.

    Heel-strike events are approximated as local minima in ankle Y-coordinate
    (image Y increases downward, so minima = highest point = foot lifted).

    Args:
        frames: Ordered list of PoseFrame objects.
        fps: Video frame rate (used for timing).
        min_prominence: Peak prominence threshold for scipy.signal.find_peaks.

    Returns:
        GaitSummary with detected cycles and aggregate metrics.
    """
    detected = [f for f in frames if f.detected]
    if len(detected) < 2:
        return GaitSummary(cycles=[], cadence_steps_per_min=0.0, mean_cycle_duration_s=0.0, stride_count=0)

    left_ankle_idx = landmark_index("LEFT_ANKLE")
    right_ankle_idx = landmark_index("RIGHT_ANKLE")

    left_y = np.array([f.landmarks[left_ankle_idx, 1] for f in detected])
    right_y = np.array([f.landmarks[right_ankle_idx, 1] for f in detected])
    timestamps = np.array([f.timestamp_s for f in detected])

    cycles: list[GaitCycle] = []
    for side, signal in [("left", left_y), ("right", right_y)]:
        # Invert: low Y in image = foot lifted = swing phase peak
        peaks, _ = find_peaks(-signal, prominence=min_prominence)
        for i in range(len(peaks) - 1):
            cycles.append(GaitCycle(
                start_frame=detected[peaks[i]].frame_idx,
                end_frame=detected[peaks[i + 1]].frame_idx,
                start_time_s=timestamps[peaks[i]],
                end_time_s=timestamps[peaks[i + 1]],
                side=side,
            ))

    cycles.sort(key=lambda c: c.start_time_s)
    durations = [c.duration_s for c in cycles]
    mean_dur = float(np.mean(durations)) if durations else 0.0
    cadence = (60.0 / mean_dur) if mean_dur > 0 else 0.0

    return GaitSummary(
        cycles=cycles,
        cadence_steps_per_min=cadence,
        mean_cycle_duration_s=mean_dur,
        stride_count=len(cycles),
    )
