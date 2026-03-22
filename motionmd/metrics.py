"""Biomechanical metrics — joint angles, gait events, and clinical parameters.

Landmark DataFrame format (produced by pose_frames_to_df):
    Columns: frame, timestamp_s, detected,
             {joint}_x, {joint}_y, {joint}_z, {joint}_vis
    where {joint} is a lowercase landmark name, e.g. left_heel, right_knee.
    x, y are normalized [0, 1]; z is relative depth.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


# ── Existing helpers (kept for backward compatibility) ────────────────────────

def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle (degrees) at vertex B in the triangle A-B-C.

    Formula: theta = arccos(dot(BA, BC) / (|BA| * |BC|))

    Reference: Winter, D.A. Biomechanics and Motor Control of Human Movement,
    4th ed., 2009, Chapter 3 (Kinematics).

    Args:
        a, b, c: (x, y) or (x, y, z) coordinate arrays.

    Returns:
        Angle in degrees [0, 180].
    """
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def compute_joint_angles(frame) -> dict[str, float]:
    """Return lower-body joint angles for a single PoseFrame object.

    Returns empty dict if pose not detected. Used in the per-frame
    streaming pipeline in analyze_video.py.
    """
    from .pose import landmark_index

    if not frame.detected:
        return {}

    lm = frame.landmarks[:, :3]

    def pts(*names: str) -> list[np.ndarray]:
        return [lm[landmark_index(n)] for n in names]

    joints = {
        "left_knee":  ("LEFT_HIP",      "LEFT_KNEE",  "LEFT_ANKLE"),
        "right_knee": ("RIGHT_HIP",     "RIGHT_KNEE", "RIGHT_ANKLE"),
        "left_hip":   ("LEFT_SHOULDER", "LEFT_HIP",   "LEFT_KNEE"),
        "right_hip":  ("RIGHT_SHOULDER","RIGHT_HIP",  "RIGHT_KNEE"),
        "left_ankle": ("LEFT_KNEE",     "LEFT_ANKLE", "LEFT_FOOT_INDEX"),
        "right_ankle":("RIGHT_KNEE",    "RIGHT_ANKLE","RIGHT_FOOT_INDEX"),
    }
    return {name: joint_angle(*pts(*triplet)) for name, triplet in joints.items()}


def symmetry_index(left: float, right: float) -> float:
    """Robinson symmetry index (%).

    SI = 100 * (right - left) / (0.5 * (|left| + |right|))
    Positive = right dominant; negative = left dominant.
    """
    mean = 0.5 * (abs(left) + abs(right))
    if mean < 1e-9:
        return 0.0
    return 100.0 * (right - left) / mean


def angular_velocity(angles: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Angular velocity (deg/s) from a time series of angles.

    Returns array of same length, with 0 prepended for the first frame.
    """
    dt = np.diff(timestamps)
    dtheta = np.diff(angles)
    velocity = np.where(dt > 1e-9, dtheta / dt, 0.0)
    return np.concatenate([[0.0], velocity])


def aggregate_metrics(angle_series: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Summarize joint angle statistics across a sequence of frames.

    Returns:
        Dict of joint_name -> {mean, std, min, max}.
    """
    collected: dict[str, list[float]] = defaultdict(list)
    for frame_angles in angle_series:
        for joint, angle in frame_angles.items():
            collected[joint].append(angle)

    return {
        joint: {
            "mean": float(np.mean(vals)),
            "std":  float(np.std(vals)),
            "min":  float(np.min(vals)),
            "max":  float(np.max(vals)),
        }
        for joint, vals in collected.items()
    }


# ── DataFrame converter ───────────────────────────────────────────────────────

def pose_frames_to_df(pose_frames: list) -> pd.DataFrame:
    """Convert a list of PoseFrame objects to a landmarks DataFrame.

    Column naming: {landmark_name_lower}_{x|y|z|vis}
    e.g. left_heel_x, right_knee_y, nose_z.

    Non-detected frames have NaN for all landmark columns.
    """
    from .pose import LANDMARK_INDEX

    rows = []
    for pf in pose_frames:
        row: dict = {
            "frame":       pf.frame_idx,
            "timestamp_s": pf.timestamp_s,
            "detected":    pf.detected,
        }
        for name, idx in LANDMARK_INDEX.items():
            prefix = name.lower()
            if pf.detected:
                row[f"{prefix}_x"]   = float(pf.landmarks[idx, 0])
                row[f"{prefix}_y"]   = float(pf.landmarks[idx, 1])
                row[f"{prefix}_z"]   = float(pf.landmarks[idx, 2])
                row[f"{prefix}_vis"] = float(pf.landmarks[idx, 3])
            else:
                row[f"{prefix}_x"]   = np.nan
                row[f"{prefix}_y"]   = np.nan
                row[f"{prefix}_z"]   = np.nan
                row[f"{prefix}_vis"] = np.nan
        rows.append(row)

    return pd.DataFrame(rows)


# ── Clinical gait metrics ─────────────────────────────────────────────────────

def detect_heel_strikes(
    landmarks_df: pd.DataFrame,
    min_prominence: float = 0.02,
    min_distance_frames: int = 5,
) -> list[tuple[int, str]]:
    """Detect heel strike events from heel landmark trajectories.

    Definition: a heel strike is the frame at which the heel reaches its
    lowest point (maximum Y in image coordinates, where Y increases downward).
    Physiologically this corresponds to the moment the heel contacts the ground,
    which begins the stance phase of the gait cycle.

    Implementation: local maxima of heel_y signal with minimum prominence
    filter to reject noise. Equivalent to detecting frames where vertical
    heel velocity reverses from downward (+Y) to upward (-Y).

    Reference: Perry, J. & Burnfield, J.M. Gait Analysis: Normal and
    Pathological Function, 2nd ed., 2010, Chapter 1.

    Args:
        landmarks_df: DataFrame from pose_frames_to_df.
        min_prominence: Minimum peak prominence in normalized [0,1] units.
        min_distance_frames: Minimum frames between consecutive strikes.

    Returns:
        List of (frame_index, side) tuples sorted by frame, where side
        is "left" or "right".
    """
    from scipy.signal import find_peaks

    df = landmarks_df[landmarks_df["detected"]].copy()
    if df.empty:
        return []

    strikes: list[tuple[int, str]] = []
    for side, col in [("left", "left_heel_y"), ("right", "right_heel_y")]:
        if col not in df.columns:
            continue

        heel_y = df[col].values
        frames = df["frame"].values

        peaks, _ = find_peaks(
            heel_y,
            prominence=min_prominence,
            distance=min_distance_frames,
        )
        for p in peaks:
            strikes.append((int(frames[p]), side))

    strikes.sort(key=lambda x: x[0])
    return strikes


def compute_cadence(
    heel_strikes: list[tuple[int, str]],
    fps: float,
) -> float:
    """Compute walking cadence in steps per minute.

    Formula:
        cadence = (N_steps / T_total) * 60
        T_total  = (frame_last - frame_first) / fps

    Reference: Winter, D.A. Biomechanics and Motor Control of Human Movement,
    4th ed., 2009, p. 79.

    Args:
        heel_strikes: Output of detect_heel_strikes.
        fps: Video frame rate in Hz.

    Returns:
        Steps per minute, or 0.0 if fewer than 2 strikes detected.
    """
    if len(heel_strikes) < 2:
        return 0.0

    frames = [f for f, _ in heel_strikes]
    total_time_s = (max(frames) - min(frames)) / fps
    if total_time_s <= 0:
        return 0.0

    # N strikes define N-1 step intervals; cadence = step_rate × 60
    return ((len(heel_strikes) - 1) / total_time_s) * 60.0


def compute_stride_length(
    heel_strikes: list[tuple[int, str]],
    landmarks_df: pd.DataFrame,
    video_height_px: int,
    subject_height_m: float = 1.75,
) -> dict[str, float]:
    """Estimate stride length per side in metres.

    Pixel-to-metre calibration:
        Leg length (hip-to-ankle) ≈ 0.53 × subject_height_m  (Winter 2009, Table 4.1).
        Measured from the frame with minimum total ankle velocity (most static posture).
        Square pixels assumed; video_height_px used to scale both axes.

        m_per_px = (0.53 × subject_height_m) / hip_ankle_distance_px

    Stride length (per side):
        Horizontal (forward-axis) displacement between consecutive
        ipsilateral heel strikes, converted from pixels to metres.

        stride_length = |heel_x[i+1] - heel_x[i]| × video_height_px × m_per_px

    Asymmetry index (Robinson 1987):
        AI = |L - R| / ((L + R) / 2) × 100  [%]

    Reference: Winter, D.A. Biomechanics and Motor Control of Human Movement,
    4th ed., 2009, Table 4.1 (segment length ratios).
    Robinson, R.O. et al. (1987) Limb length discrepancy. Clinical Orthopaedics.

    Args:
        heel_strikes: Output of detect_heel_strikes.
        landmarks_df: DataFrame from pose_frames_to_df.
        video_height_px: Frame height in pixels (used for normalised→pixel scaling).
        subject_height_m: Subject standing height in metres.

    Returns:
        Dict with keys: left_mean (m), right_mean (m), asymmetry_index (%).
    """
    empty = {"left_mean": 0.0, "right_mean": 0.0, "asymmetry_index": 0.0}

    df = landmarks_df[landmarks_df["detected"]].copy()
    if df.empty or len(heel_strikes) < 4:
        return empty

    df = df.set_index("frame")

    # ── Calibration: find the most static frame ──────────────────────────────
    la_y = df["left_ankle_y"].values
    ra_y = df["right_ankle_y"].values
    total_vel = np.abs(np.diff(la_y, prepend=la_y[0])) + np.abs(np.diff(ra_y, prepend=ra_y[0]))
    cal_frame = df.index[int(np.argmin(total_vel))]

    # Hip-to-ankle distance in pixels (left side; square-pixel assumption)
    hip_x   = df.loc[cal_frame, "left_hip_x"]   * video_height_px
    hip_y   = df.loc[cal_frame, "left_hip_y"]   * video_height_px
    ankle_x = df.loc[cal_frame, "left_ankle_x"] * video_height_px
    ankle_y = df.loc[cal_frame, "left_ankle_y"] * video_height_px

    hip_ankle_px = float(np.hypot(hip_x - ankle_x, hip_y - ankle_y))
    if hip_ankle_px < 1e-6:
        return empty

    leg_length_m = 0.53 * subject_height_m
    m_per_px = leg_length_m / hip_ankle_px

    # ── Stride length per side ───────────────────────────────────────────────
    def _side_lengths(side: str) -> list[float]:
        side_frames = [f for f, s in heel_strikes if s == side]
        col = f"{side}_heel_x"
        lengths = []
        for i in range(len(side_frames) - 1):
            f0, f1 = side_frames[i], side_frames[i + 1]
            if f0 in df.index and f1 in df.index:
                dx_norm = abs(float(df.loc[f1, col]) - float(df.loc[f0, col]))
                lengths.append(dx_norm * video_height_px * m_per_px)
        return lengths

    left_l  = _side_lengths("left")
    right_l = _side_lengths("right")

    left_mean  = float(np.mean(left_l))  if left_l  else 0.0
    right_mean = float(np.mean(right_l)) if right_l else 0.0

    denom = (left_mean + right_mean) / 2.0
    ai = abs(left_mean - right_mean) / denom * 100.0 if denom > 1e-6 else 0.0

    return {"left_mean": left_mean, "right_mean": right_mean, "asymmetry_index": ai}


def compute_step_width(
    heel_strikes: list[tuple[int, str]],
    landmarks_df: pd.DataFrame,
) -> float:
    """Compute mean step width in normalised [0, 1] units.

    Step width is the mediolateral distance between the left and right heel,
    measured at each heel strike event as the instantaneous X separation
    between both heels in the image frame.

    Formula:
        width_i = |left_heel_x[frame_i] - right_heel_x[frame_i]|
        step_width = mean(width_i)   across all detected heel-strike frames

    This corresponds to the frontal-plane separation between feet and works
    best when the camera has a frontal or 3/4 view of the subject. Returns
    normalised [0, 1] units; multiply by video_width_px to convert to pixels.

    Reference: Perry, J. & Burnfield, J.M. Gait Analysis: Normal and
    Pathological Function, 2nd ed., 2010, p. 431.

    Args:
        heel_strikes: Output of detect_heel_strikes (sorted by frame).
        landmarks_df: DataFrame from pose_frames_to_df.

    Returns:
        Mean step width in normalised coordinate units. 0.0 if insufficient data.
    """
    df = landmarks_df[landmarks_df["detected"]].set_index("frame")

    widths: list[float] = []
    for frame, _ in heel_strikes:
        if frame not in df.index:
            continue
        lx = float(df.loc[frame, "left_heel_x"])
        rx = float(df.loc[frame, "right_heel_x"])
        widths.append(abs(lx - rx))

    return float(np.mean(widths)) if widths else 0.0


def compute_hip_knee_angles(landmarks_df: pd.DataFrame) -> pd.DataFrame:
    """Compute hip and knee flexion/extension angles for every frame.

    Hip angle  — angle at the hip joint formed by shoulder → hip → knee.
    Knee angle — angle at the knee joint formed by hip → knee → ankle.

    Formula for angle at vertex B:
        u = A - B,  v = C - B
        theta = arccos(dot(u, v) / (|u| * |v|))   [degrees]

    Using x-y image plane only (z ignored) for robustness against MediaPipe
    depth estimation noise.

    Reference: Winter, D.A. Biomechanics and Motor Control of Human Movement,
    4th ed., 2009, Chapter 3 (Kinematics), pp. 55-68.

    Args:
        landmarks_df: DataFrame from pose_frames_to_df (all frames, inc. undetected).

    Returns:
        DataFrame with columns:
            frame, left_hip_angle, right_hip_angle,
            left_knee_angle, right_knee_angle.
        Undetected frames have NaN angles.
    """
    df = landmarks_df.copy()

    def _angle_at_vertex(
        ax: np.ndarray, ay: np.ndarray,
        bx: np.ndarray, by: np.ndarray,
        cx: np.ndarray, cy: np.ndarray,
    ) -> np.ndarray:
        u = np.stack([ax - bx, ay - by], axis=1)   # (N, 2)
        v = np.stack([cx - bx, cy - by], axis=1)
        dot   = np.einsum("ij,ij->i", u, v)
        norms = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9
        return np.degrees(np.arccos(np.clip(dot / norms, -1.0, 1.0)))

    result = pd.DataFrame({"frame": df["frame"].values})

    for side in ("left", "right"):
        result[f"{side}_hip_angle"] = np.where(
            df["detected"].values,
            _angle_at_vertex(
                df[f"{side}_shoulder_x"].values, df[f"{side}_shoulder_y"].values,
                df[f"{side}_hip_x"].values,      df[f"{side}_hip_y"].values,
                df[f"{side}_knee_x"].values,     df[f"{side}_knee_y"].values,
            ),
            np.nan,
        )
        result[f"{side}_knee_angle"] = np.where(
            df["detected"].values,
            _angle_at_vertex(
                df[f"{side}_hip_x"].values,    df[f"{side}_hip_y"].values,
                df[f"{side}_knee_x"].values,   df[f"{side}_knee_y"].values,
                df[f"{side}_ankle_x"].values,  df[f"{side}_ankle_y"].values,
            ),
            np.nan,
        )

    return result


# ── Report generation ─────────────────────────────────────────────────────────

def generate_report(metrics_dict: dict, output_dir: str | Path) -> None:
    """Save gait metrics to CSV, generate figures, and print a summary table.

    Expected keys in metrics_dict:
        cadence        (float)  — steps/min
        stride_length  (dict)   — {left_mean, right_mean, asymmetry_index}
        step_width     (float)  — normalised units
        heel_strikes   (list)   — output of detect_heel_strikes
        angles_df      (DataFrame | None) — output of compute_hip_knee_angles
        fps            (float)  — video frame rate

    Outputs written:
        {output_dir}/gait_metrics.csv
        {output_dir}/figures/hip_knee_angles.png
        {output_dir}/figures/stride_length.png
        {output_dir}/figures/cadence.png

    Args:
        metrics_dict: Dict of computed metric values (see above).
        output_dir: Root output directory.
    """
    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    sl = metrics_dict["stride_length"]
    strikes = metrics_dict["heel_strikes"]

    # ── 1. CSV ────────────────────────────────────────────────────────────────
    rows = [
        {"metric": "cadence_steps_per_min",       "value": round(metrics_dict["cadence"], 3)},
        {"metric": "stride_length_left_m",         "value": round(sl["left_mean"], 4)},
        {"metric": "stride_length_right_m",        "value": round(sl["right_mean"], 4)},
        {"metric": "stride_length_asymmetry_pct",  "value": round(sl["asymmetry_index"], 2)},
        {"metric": "step_width_normalised",        "value": round(metrics_dict["step_width"], 4)},
        {"metric": "total_heel_strikes",           "value": len(strikes)},
    ]
    pd.DataFrame(rows).to_csv(output_dir / "gait_metrics.csv", index=False)

    # ── 2. Figures ────────────────────────────────────────────────────────────
    angles_df = metrics_dict.get("angles_df")
    fps       = float(metrics_dict.get("fps", 30.0))

    if angles_df is not None and not angles_df.empty:
        _plot_hip_knee_angles(angles_df, strikes, fps, figures_dir / "hip_knee_angles.png")
        _plot_cadence_rolling(strikes, fps, figures_dir / "cadence.png")

    _plot_stride_length(sl, figures_dir / "stride_length.png")

    # ── 3. Console summary ────────────────────────────────────────────────────
    _print_report_summary(metrics_dict)


# ── Private plot helpers ──────────────────────────────────────────────────────

def _plot_hip_knee_angles(
    angles_df: pd.DataFrame,
    heel_strikes: list[tuple[int, str]],
    fps: float,
    save_path: Path,
) -> None:
    """(a) Hip and knee angles — left vs right overlaid, with gait-cycle shading."""
    import matplotlib.pyplot as plt

    ts = angles_df["frame"].values / fps
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    for ax, joint, title in [
        (axes[0], "hip",  "Hip Flexion Angle"),
        (axes[1], "knee", "Knee Flexion Angle"),
    ]:
        ax.plot(ts, angles_df[f"left_{joint}_angle"],  label="Left",  color="#4C72B0", lw=1.5)
        ax.plot(ts, angles_df[f"right_{joint}_angle"], label="Right", color="#DD8452", lw=1.5)

        # Shade alternate gait cycles from left heel strikes
        left_frames = sorted(f for f, s in heel_strikes if s == "left")
        for i in range(0, len(left_frames) - 1, 2):
            ax.axvspan(left_frames[i] / fps, left_frames[i + 1] / fps,
                       alpha=0.08, color="blue")

        ax.set_ylabel("Angle (°)")
        ax.set_title(title)
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Hip & Knee Angles Over Gait Cycle", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_stride_length(sl: dict, save_path: Path) -> None:
    """(b) Stride length bar chart with asymmetry index annotated."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    bars = ax.bar(["Left", "Right"], [sl["left_mean"], sl["right_mean"]],
                  color=["#4C72B0", "#DD8452"], width=0.4, edgecolor="black")
    ax.set_ylabel("Stride Length (m)")
    ax.set_title("Stride Length by Side")
    ax.set_ylim(0, max(sl["left_mean"], sl["right_mean"]) * 1.3 + 0.01)

    for bar, val in zip(bars, [sl["left_mean"], sl["right_mean"]]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f} m", ha="center", va="bottom", fontsize=11)

    ax.annotate(
        f"Asymmetry Index: {sl['asymmetry_index']:.1f}%",
        xy=(0.5, 0.95), xycoords="axes fraction",
        ha="center", fontsize=11,
        bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="orange"),
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_cadence_rolling(
    heel_strikes: list[tuple[int, str]],
    fps: float,
    save_path: Path,
    window: int = 10,
) -> None:
    """(c) Rolling cadence over time using a sliding window of `window` strides."""
    import matplotlib.pyplot as plt

    if len(heel_strikes) < window + 1:
        return

    frames_all = [f for f, _ in heel_strikes]
    times, cadences = [], []

    for i in range(len(frames_all) - window):
        window_frames = frames_all[i : i + window + 1]
        duration_s = (window_frames[-1] - window_frames[0]) / fps
        if duration_s > 0:
            cad = (window / duration_s) * 60.0
            times.append(window_frames[window // 2] / fps)
            cadences.append(cad)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(times, cadences, color="#2ca02c", lw=2, marker="o", markersize=4)
    ax.axhline(np.mean(cadences), color="gray", linestyle="--", label=f"Mean: {np.mean(cadences):.1f} spm")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Cadence (steps/min)")
    ax.set_title(f"Rolling Cadence — {window}-stride window")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _print_report_summary(metrics_dict: dict) -> None:
    """Print formatted gait summary table to stdout."""
    sl = metrics_dict["stride_length"]
    w = 48
    print("\n" + "=" * w)
    print("  MotionMD — Clinical Gait Report")
    print("=" * w)
    print(f"  {'Cadence':<30} {metrics_dict['cadence']:>8.1f}  steps/min")
    print(f"  {'Heel strikes detected':<30} {len(metrics_dict['heel_strikes']):>8}")
    print(f"  {'Stride length — left':<30} {sl['left_mean']:>8.3f}  m")
    print(f"  {'Stride length — right':<30} {sl['right_mean']:>8.3f}  m")
    print(f"  {'Stride length asymmetry':<30} {sl['asymmetry_index']:>8.1f}  %")
    print(f"  {'Step width (normalised)':<30} {metrics_dict['step_width']:>8.4f}")
    print("=" * w + "\n")
