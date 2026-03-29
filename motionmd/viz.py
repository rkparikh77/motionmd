"""Visualization — skeleton overlay, joint angle plots, gait cycle charts."""

from __future__ import annotations

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from .pose import PoseFrame, POSE_CONNECTIONS
from .gait import GaitSummary


def draw_skeleton(frame: np.ndarray, pose: PoseFrame, thickness: int = 2) -> np.ndarray:
    """Draw pose skeleton on a BGR frame.

    Args:
        frame: BGR numpy array from OpenCV.
        pose: PoseFrame with detected landmarks.
        thickness: Line and circle thickness in pixels.

    Returns:
        Annotated BGR frame (copy, original unchanged).
    """
    annotated = frame.copy()
    if not pose.detected:
        return annotated

    h, w = frame.shape[:2]
    # Convert normalized [0,1] coords to pixel coords
    pts = (pose.landmarks[:, :2] * np.array([w, h])).astype(int)

    # Draw connections
    for start, end in POSE_CONNECTIONS:
        if pose.landmarks[start, 3] > 0.3 and pose.landmarks[end, 3] > 0.3:
            cv2.line(annotated, tuple(pts[start]), tuple(pts[end]), (0, 0, 255), thickness)

    # Draw joints
    for i, (x, y) in enumerate(pts):
        if pose.landmarks[i, 3] > 0.3:
            cv2.circle(annotated, (x, y), 4, (0, 255, 0), -1)

    return annotated


def plot_joint_angles(
    timestamps: np.ndarray,
    angle_series: list[dict],
    joints: list[str] | None = None,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Plot joint angles over time.

    Args:
        timestamps: 1-D array of frame timestamps in seconds.
        angle_series: List of per-frame angle dicts from metrics.compute_joint_angles.
        joints: Joint names to plot. Defaults to knees and hips.
        save_path: If provided, save figure to this path.

    Returns:
        Matplotlib Figure.
    """
    if joints is None:
        joints = ["left_knee", "right_knee", "left_hip", "right_hip"]

    fig, axes = plt.subplots(len(joints), 1, figsize=(12, 3 * len(joints)), sharex=True)
    if len(joints) == 1:
        axes = [axes]

    for ax, joint in zip(axes, joints):
        values = [frame.get(joint, np.nan) for frame in angle_series]
        ax.plot(timestamps, values, label=joint)
        ax.set_ylabel("Angle (°)")
        ax.set_title(joint.replace("_", " ").title())
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Joint Angles Over Time", fontsize=14, fontweight="bold")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_gait_summary(summary: GaitSummary, save_path: str | Path | None = None) -> plt.Figure:
    """Bar chart of cycle durations per stride, coloured by side.

    Args:
        summary: GaitSummary from gait.detect_gait_cycles.
        save_path: If provided, save figure to this path.

    Returns:
        Matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(10, 4))

    colors = {"left": "#4C72B0", "right": "#DD8452"}
    for i, cycle in enumerate(summary.cycles):
        ax.bar(i, cycle.duration_s, color=colors[cycle.side], alpha=0.8,
               label=cycle.side if i < 2 else "")

    ax.set_xlabel("Stride #")
    ax.set_ylabel("Duration (s)")
    ax.set_title(
        f"Gait Cycles — Cadence: {summary.cadence_steps_per_min:.1f} steps/min  |  "
        f"Strides: {summary.stride_count}"
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    ax.legend(handles, list(colors.keys()))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
