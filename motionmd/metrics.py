"""Biomechanical metrics — joint angles, symmetry index, angular velocity."""

import numpy as np
from typing import List, Tuple

from .pose import PoseFrame, landmark_index


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute the angle (degrees) at joint B formed by points A-B-C.

    Args:
        a, b, c: (x, y) or (x, y, z) coordinate arrays.

    Returns:
        Angle in degrees [0, 180].
    """
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def compute_joint_angles(frame: PoseFrame) -> dict[str, float]:
    """Return key lower-body joint angles for a single PoseFrame.

    Returns:
        Dict mapping joint name to angle in degrees.
        Returns empty dict if pose not detected.
    """
    if not frame.detected:
        return {}

    lm = frame.landmarks[:, :3]  # x, y, z only

    def pts(*names: str) -> List[np.ndarray]:
        return [lm[landmark_index(n)] for n in names]

    joints = {
        "left_knee": ("LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE"),
        "right_knee": ("RIGHT_HIP", "RIGHT_KNEE", "RIGHT_ANKLE"),
        "left_hip": ("LEFT_SHOULDER", "LEFT_HIP", "LEFT_KNEE"),
        "right_hip": ("RIGHT_SHOULDER", "RIGHT_HIP", "RIGHT_KNEE"),
        "left_ankle": ("LEFT_KNEE", "LEFT_ANKLE", "LEFT_FOOT_INDEX"),
        "right_ankle": ("RIGHT_KNEE", "RIGHT_ANKLE", "RIGHT_FOOT_INDEX"),
    }

    return {name: joint_angle(*pts(*triplet)) for name, triplet in joints.items()}


def symmetry_index(left: float, right: float) -> float:
    """Robinson symmetry index between left and right limb values.

    SI = 100 * (right - left) / (0.5 * (left + right))
    Positive = right dominant, negative = left dominant.
    """
    mean = 0.5 * (abs(left) + abs(right))
    if mean < 1e-9:
        return 0.0
    return 100.0 * (right - left) / mean


def angular_velocity(angles: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Compute angular velocity (deg/s) from a time series of angles.

    Args:
        angles: 1-D array of joint angles in degrees.
        timestamps: Corresponding timestamps in seconds.

    Returns:
        1-D array of angular velocities (same length, padded with 0 at start).
    """
    dt = np.diff(timestamps)
    dtheta = np.diff(angles)
    velocity = np.where(dt > 1e-9, dtheta / dt, 0.0)
    return np.concatenate([[0.0], velocity])


def aggregate_metrics(angle_series: List[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Summarize joint angle statistics across a sequence of frames.

    Returns:
        Dict of joint_name -> {mean, std, min, max}.
    """
    from collections import defaultdict
    collected: dict[str, List[float]] = defaultdict(list)
    for frame_angles in angle_series:
        for joint, angle in frame_angles.items():
            collected[joint].append(angle)

    summary = {}
    for joint, values in collected.items():
        arr = np.array(values)
        summary[joint] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }
    return summary
