"""Unit tests for motionmd/metrics.py.

All tests use purely synthetic landmark DataFrames — no video or model required.

Synthetic walking scenario
--------------------------
fps            = 30.0
step_period    = 15 frames
n_frames       = 120        → frames 0-119

Heel Y signal (image Y increases downward; peaks = ground contact):
    left_heel_y  peaks at frames  30, 60, 90   (frame 0 skipped — edge effect)
    right_heel_y peaks at frames  15, 45, 75, 105

Cadence calculation:
    total heel strikes = 7  (3 left + 4 right)
    sorted: [15, 30, 45, 60, 75, 90, 105]
    T = (105 − 15) / 30 = 3.0 s,   N−1 = 6 intervals
    EXPECTED_CADENCE = (6 / 3.0) × 60 = 120.0 steps/min

Heel X (stride length, no clipping):
    x_rate = 0.003 normalised/frame
    left_heel_x  = 0.10 + 0.003 × frame
    right_heel_x = 0.15 + 0.003 × frame   ← 0.05 lateral offset
    max at frame 119: 0.10 + 0.357 = 0.457  (left)  — stays in [0,1]
                      0.15 + 0.357 = 0.507  (right) — stays in [0,1]

    Same-side strike spacing = 2 × step_period = 30 frames
    stride_x_norm = 0.003 × 30 = 0.09

Calibration geometry (video_height_px=480, subject_height_m=1.75):
    left_hip_y = 0.35,  left_ankle_y = 0.80  (constant, both at x=0.50)
    hip_ankle_px = 0.45 × 480 = 216 px
    leg_length_m = 0.53 × 1.75 = 0.9275 m
    m_per_px     = 0.9275 / 216 ≈ 0.004294 m/px
    EXPECTED_STRIDE_M = 0.09 × 480 × 0.004294 ≈ 0.1855 m

Step width (constant lateral offset):
    At any frame f: |left_heel_x − right_heel_x| = |0.10 − 0.15| = 0.05
    EXPECTED_STEP_WIDTH = 0.05
"""

import numpy as np
import pandas as pd
import pytest

from motionmd.metrics import (
    joint_angle,
    symmetry_index,
    angular_velocity,
    detect_heel_strikes,
    compute_cadence,
    compute_stride_length,
    compute_step_width,
    compute_hip_knee_angles,
)

# ── Scenario constants ────────────────────────────────────────────────────────

FPS          = 30.0
STEP_PERIOD  = 15          # frames per step
N_FRAMES     = 120
VID_H        = 480         # video_height_px
SUBJ_H       = 1.75        # subject_height_m
X_RATE       = 0.003       # normalised x advance per frame
LAT_OFFSET   = 0.05        # constant lateral offset between left/right heel X

_LEG_PX           = (0.80 - 0.35) * VID_H              # 216
_M_PER_PX         = (0.53 * SUBJ_H) / _LEG_PX          # ≈ 0.004294
_STRIDE_X_NORM    = 2 * STEP_PERIOD * X_RATE            # 0.09
EXPECTED_STRIDE_M = _STRIDE_X_NORM * VID_H * _M_PER_PX # ≈ 0.1855 m
EXPECTED_CADENCE  = 120.0                               # steps/min
EXPECTED_STEP_WIDTH = LAT_OFFSET                        # 0.05


# ── Synthetic data generator ──────────────────────────────────────────────────

def make_landmarks_df(
    n_frames: int = N_FRAMES,
    fps: float = FPS,
    step_period: int = STEP_PERIOD,
    x_rate: float = X_RATE,
    left_stride_scale: float = 1.0,
    right_stride_scale: float = 1.0,
) -> pd.DataFrame:
    """Generate a synthetic walking landmark DataFrame.

    Heel Y oscillates as a cosine so local maxima mark heel strikes.
    All other joints are static so calibration is deterministic.
    Heel X advances linearly, with a constant lateral offset between sides.

    Args:
        left_stride_scale:  Multiplier on left heel X advance rate (asymmetry tests).
        right_stride_scale: Multiplier on right heel X advance rate.
    """
    t = np.arange(n_frames, dtype=float)
    omega = 2 * np.pi / (2 * step_period)

    # Heel Y: cosine, peaks = ground contact (max Y in image coords)
    left_heel_y  = 0.625 + 0.225 * np.cos(omega * t)           # peaks: 0, 30, 60 …
    right_heel_y = 0.625 + 0.225 * np.cos(omega * t - np.pi)   # peaks: 15, 45, 75 …

    # Heel X: forward progress + constant lateral offset (no clip needed at x_rate=0.003)
    left_heel_x  = 0.10 + x_rate * left_stride_scale  * t
    right_heel_x = 0.15 + x_rate * right_stride_scale * t   # 0.05 lateral offset

    rows = []
    for i in range(n_frames):
        row = {
            "frame":       i,
            "timestamp_s": i / fps,
            "detected":    True,

            # Heels — dynamic
            "left_heel_x":  left_heel_x[i],
            "left_heel_y":  left_heel_y[i],
            "left_heel_z":  -0.05,
            "right_heel_x": right_heel_x[i],
            "right_heel_y": right_heel_y[i],
            "right_heel_z":  0.05,

            # Hips — static, calibration geometry
            "left_hip_x":  0.50, "left_hip_y":  0.35, "left_hip_z":  0.0,
            "right_hip_x": 0.50, "right_hip_y": 0.35, "right_hip_z": 0.0,

            # Knees — midway (vertically aligned → knee angle ≈ 180°)
            "left_knee_x":  0.50, "left_knee_y":  0.575, "left_knee_z":  0.0,
            "right_knee_x": 0.50, "right_knee_y": 0.575, "right_knee_z": 0.0,

            # Ankles — static (calibration; same X as hip → purely vertical)
            "left_ankle_x":  0.50, "left_ankle_y":  0.80, "left_ankle_z":  0.0,
            "right_ankle_x": 0.50, "right_ankle_y": 0.80, "right_ankle_z": 0.0,

            # Shoulders — for hip-angle computation
            "left_shoulder_x":  0.50, "left_shoulder_y": 0.15,
            "right_shoulder_x": 0.50, "right_shoulder_y": 0.15,
        }
        rows.append(row)

    return pd.DataFrame(rows)


# ── Existing helper tests (kept) ──────────────────────────────────────────────

def test_joint_angle_right_angle():
    a = np.array([0.0, 1.0])
    b = np.array([0.0, 0.0])
    c = np.array([1.0, 0.0])
    assert abs(joint_angle(a, b, c) - 90.0) < 1e-4


def test_joint_angle_straight():
    a = np.array([-1.0, 0.0])
    b = np.array([0.0, 0.0])
    c = np.array([1.0, 0.0])
    assert abs(joint_angle(a, b, c) - 180.0) < 1e-2


def test_symmetry_index_symmetric():
    assert abs(symmetry_index(10.0, 10.0)) < 1e-6


def test_symmetry_index_direction():
    assert symmetry_index(10.0, 20.0) > 0   # right dominant → positive


def test_angular_velocity_constant():
    angles     = np.array([0.0, 10.0, 20.0, 30.0])
    timestamps = np.array([0.0,  1.0,  2.0,  3.0])
    vel = angular_velocity(angles, timestamps)
    assert vel[0] == 0.0
    assert np.allclose(vel[1:], 10.0)


# ── detect_heel_strikes ───────────────────────────────────────────────────────

def test_detect_heel_strikes_returns_list_of_tuples():
    df = make_landmarks_df()
    strikes = detect_heel_strikes(df)
    assert isinstance(strikes, list)
    assert all(isinstance(s, tuple) and len(s) == 2 for s in strikes)


def test_detect_heel_strikes_sides():
    df = make_landmarks_df()
    strikes = detect_heel_strikes(df)
    sides = {s for _, s in strikes}
    assert "left"  in sides
    assert "right" in sides


def test_detect_heel_strikes_left_evenly_spaced():
    """Left strikes should be spaced ≈ 2×STEP_PERIOD apart (30 frames at fps=30)."""
    df = make_landmarks_df()
    strikes = detect_heel_strikes(df)
    left_frames = sorted(f for f, s in strikes if s == "left")
    assert len(left_frames) >= 2, "Expected at least 2 left heel strikes"
    gaps = [left_frames[i + 1] - left_frames[i] for i in range(len(left_frames) - 1)]
    for gap in gaps:
        assert abs(gap - 2 * STEP_PERIOD) <= 2, f"Left strike gap {gap} ≠ {2*STEP_PERIOD}"


def test_detect_heel_strikes_right_near_expected_frames():
    """Right peaks should appear at STEP_PERIOD, 3×STEP_PERIOD, …"""
    df = make_landmarks_df()
    strikes = detect_heel_strikes(df)
    right_frames = sorted(f for f, s in strikes if s == "right")
    expected = [STEP_PERIOD + i * 2 * STEP_PERIOD
                for i in range(N_FRAMES // (2 * STEP_PERIOD))]
    assert len(right_frames) >= len(expected) - 1
    for rf, ef in zip(right_frames, expected):
        assert abs(rf - ef) <= 2, f"Right heel strike at {rf}, expected near {ef}"


def test_detect_heel_strikes_empty_df():
    empty = pd.DataFrame(columns=["frame", "timestamp_s", "detected",
                                   "left_heel_y", "right_heel_y"])
    assert detect_heel_strikes(empty) == []


def test_detect_heel_strikes_no_detected_frames():
    df = make_landmarks_df()
    df["detected"] = False
    assert detect_heel_strikes(df) == []


# ── compute_cadence ───────────────────────────────────────────────────────────

def test_compute_cadence_known_value():
    """7 strikes over 3.0 s → 6 intervals → 120 steps/min."""
    df = make_landmarks_df()
    strikes = detect_heel_strikes(df)
    cadence = compute_cadence(strikes, FPS)
    assert abs(cadence - EXPECTED_CADENCE) / EXPECTED_CADENCE < 0.05, (
        f"Cadence {cadence:.1f} spm, expected ≈ {EXPECTED_CADENCE:.1f} spm"
    )


def test_compute_cadence_too_few_strikes():
    assert compute_cadence([], FPS) == 0.0
    assert compute_cadence([(10, "left")], FPS) == 0.0


def test_compute_cadence_two_strikes():
    # 30 frames apart at 30 fps = 1 interval of 1 s = 60 spm
    strikes = [(0, "left"), (30, "right")]
    cadence = compute_cadence(strikes, fps=30.0)
    assert abs(cadence - 60.0) < 1.0, f"Expected 60 spm, got {cadence:.1f}"


# ── compute_stride_length ─────────────────────────────────────────────────────

def test_compute_stride_length_returns_dict_keys():
    df = make_landmarks_df()
    strikes = detect_heel_strikes(df)
    result = compute_stride_length(strikes, df, VID_H, SUBJ_H)
    assert set(result) == {"left_mean", "right_mean", "asymmetry_index"}


def test_compute_stride_length_known_value():
    df = make_landmarks_df()
    strikes = detect_heel_strikes(df)
    result = compute_stride_length(strikes, df, VID_H, SUBJ_H)
    for side in ("left_mean", "right_mean"):
        assert abs(result[side] - EXPECTED_STRIDE_M) / EXPECTED_STRIDE_M < 0.10, (
            f"{side} = {result[side]:.4f} m, expected ≈ {EXPECTED_STRIDE_M:.4f} m"
        )


def test_compute_stride_length_symmetric_asymmetry_index():
    """Equal stride rates on both sides → asymmetry index ≈ 0."""
    df = make_landmarks_df(left_stride_scale=1.0, right_stride_scale=1.0)
    strikes = detect_heel_strikes(df)
    result = compute_stride_length(strikes, df, VID_H, SUBJ_H)
    assert result["asymmetry_index"] < 5.0, (
        f"Expected near-zero asymmetry, got {result['asymmetry_index']:.1f}%"
    )


def test_compute_stride_length_asymmetric():
    """Right side at 2× advance rate → right_mean > left_mean and AI > 10%."""
    df = make_landmarks_df(left_stride_scale=1.0, right_stride_scale=2.0)
    strikes = detect_heel_strikes(df)
    result = compute_stride_length(strikes, df, VID_H, SUBJ_H)
    assert result["right_mean"] > result["left_mean"], (
        f"Expected right > left; got L={result['left_mean']:.4f} R={result['right_mean']:.4f}"
    )
    assert result["asymmetry_index"] > 10.0


def test_compute_stride_length_insufficient_strikes():
    df = make_landmarks_df()
    result = compute_stride_length([], df, VID_H, SUBJ_H)
    assert result == {"left_mean": 0.0, "right_mean": 0.0, "asymmetry_index": 0.0}


# ── compute_step_width ────────────────────────────────────────────────────────

def test_compute_step_width_expected_value():
    """Step width = constant lateral offset between left and right heel X = 0.05."""
    df = make_landmarks_df()
    strikes = detect_heel_strikes(df)
    width = compute_step_width(strikes, df)
    assert abs(width - EXPECTED_STEP_WIDTH) < 0.01, (
        f"Expected step width ≈ {EXPECTED_STEP_WIDTH}, got {width:.4f}"
    )


def test_compute_step_width_positive():
    df = make_landmarks_df()
    strikes = detect_heel_strikes(df)
    assert compute_step_width(strikes, df) > 0.0


def test_compute_step_width_bounded():
    df = make_landmarks_df()
    strikes = detect_heel_strikes(df)
    width = compute_step_width(strikes, df)
    assert 0.0 <= width <= 1.0


def test_compute_step_width_no_strikes():
    df = make_landmarks_df()
    assert compute_step_width([], df) == 0.0


# ── compute_hip_knee_angles ───────────────────────────────────────────────────

def test_compute_hip_knee_angles_columns():
    df = make_landmarks_df()
    result = compute_hip_knee_angles(df)
    expected_cols = {
        "frame",
        "left_hip_angle", "right_hip_angle",
        "left_knee_angle", "right_knee_angle",
    }
    assert expected_cols.issubset(set(result.columns))


def test_compute_hip_knee_angles_row_count():
    df = make_landmarks_df()
    result = compute_hip_knee_angles(df)
    assert len(result) == N_FRAMES


def test_compute_hip_knee_angles_in_valid_range():
    """All detected-frame angles must lie in [0, 180] degrees."""
    df = make_landmarks_df()
    result = compute_hip_knee_angles(df)
    for col in ["left_hip_angle", "right_hip_angle", "left_knee_angle", "right_knee_angle"]:
        vals = result[col].dropna().values
        assert (vals >= 0).all() and (vals <= 180).all(), (
            f"{col} out of [0,180]: min={vals.min():.2f}, max={vals.max():.2f}"
        )


def test_compute_hip_knee_angles_straight_knee():
    """Synthetic data has hip/knee/ankle vertically aligned → knee angle ≈ 180°."""
    df = make_landmarks_df()
    result = compute_hip_knee_angles(df)
    knee_angles = result["left_knee_angle"].dropna().values
    assert np.mean(knee_angles) > 170.0, (
        f"Expected near-straight knee, mean = {np.mean(knee_angles):.1f}°"
    )


def test_compute_hip_knee_angles_undetected_frames_are_nan():
    df = make_landmarks_df()
    df.loc[0, "detected"] = False
    result = compute_hip_knee_angles(df)
    for col in ["left_hip_angle", "right_hip_angle", "left_knee_angle", "right_knee_angle"]:
        assert np.isnan(result.loc[0, col]), (
            f"Frame 0 {col} should be NaN for undetected frame"
        )
