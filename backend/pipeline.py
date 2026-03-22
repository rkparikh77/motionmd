"""Background processing pipeline — wraps motionmd analysis for the web backend."""

from __future__ import annotations

import base64
import io
import sys
import traceback
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")   # headless — must be set before any other matplotlib import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# motionmd lives one level up; added to sys.path in main.py
from motionmd.capture import iter_frames, video_metadata
from motionmd.pose import PoseEstimator
from motionmd.metrics import (
    compute_joint_angles,
    pose_frames_to_df,
    detect_heel_strikes,
    compute_cadence,
    compute_stride_length,
    compute_step_width,
    compute_hip_knee_angles,
    generate_report,
)


# ── Progress helper ───────────────────────────────────────────────────────────

def _set(jobs: dict, job_id: str, **kwargs: Any) -> None:
    """Merge kwargs into jobs[job_id] atomically (GIL-protected dict write)."""
    jobs[job_id].update(kwargs)


# ── Rolling cadence ───────────────────────────────────────────────────────────

def _rolling_cadence(
    heel_strikes: list[tuple[int, str]],
    fps: float,
    window: int = 10,
) -> list[dict]:
    if len(heel_strikes) < window + 1:
        return []
    frames_all = [f for f, _ in heel_strikes]
    result = []
    for i in range(len(frames_all) - window):
        w = frames_all[i : i + window + 1]
        dur = (w[-1] - w[0]) / fps
        if dur > 0:
            result.append({
                "time_s":  round(w[window // 2] / fps, 2),
                "cadence": round((window / dur) * 60.0, 1),
            })
    return result


# ── Angle data for recharts ───────────────────────────────────────────────────

def _sample_angles(angles_df: pd.DataFrame, fps: float, max_points: int = 500) -> list[dict]:
    step = max(1, len(angles_df) // max_points)
    sampled = angles_df.iloc[::step].copy()
    out = []
    cols = ["left_hip_angle", "right_hip_angle", "left_knee_angle", "right_knee_angle"]
    for _, row in sampled.iterrows():
        item: dict = {"time_s": round(float(row["frame"]) / fps, 3)}
        for col in cols:
            val = row.get(col)
            if pd.notna(val):
                item[col.replace("_angle", "")] = round(float(val), 1)
        out.append(item)
    return out


# ── Figure encoding ───────────────────────────────────────────────────────────

def _file_to_b64(path: Path) -> str | None:
    if not path.exists():
        return None
    data = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(
    video_path: Path,
    job_id: str,
    jobs: dict,
    subject_height: float = 1.75,
    patient_name: str = "Unknown",
) -> None:
    """Run the full MotionMD gait analysis pipeline for a web job.

    Updates jobs[job_id] with progress (0-100), status, results, and pdf_bytes.
    All exceptions are caught; on failure status is set to "failed".
    """
    job_dir = Path("/tmp/motionmd") / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        # ── Phase 1: video metadata (0 → 5 %) ────────────────────────────────
        _set(jobs, job_id, progress=2, message="Loading video metadata…")
        meta = video_metadata(video_path)
        fps = meta["fps"]
        n_frames = max(meta["frame_count"], 1)

        # ── Phase 2: pose extraction (5 → 85 %) ──────────────────────────────
        _set(jobs, job_id, progress=5, message="Extracting pose landmarks…")
        pose_frames: list = []
        angle_series: list = []

        with PoseEstimator() as estimator:
            for i, frame in enumerate(iter_frames(str(video_path))):
                ts = i / fps
                pose = estimator.process(frame, frame_idx=i, timestamp_s=ts)
                pose_frames.append(pose)
                angle_series.append(compute_joint_angles(pose))
                # Progress: 5 % + up to 80 % for pose extraction
                jobs[job_id]["progress"] = 5 + int(i / n_frames * 80)

        _set(jobs, job_id, progress=85, message="Computing clinical metrics…")

        # ── Phase 3: clinical metrics (85 → 93 %) ────────────────────────────
        landmarks_df   = pose_frames_to_df(pose_frames)
        heel_strikes   = detect_heel_strikes(landmarks_df)
        cadence        = compute_cadence(heel_strikes, fps)
        stride_length  = compute_stride_length(
            heel_strikes, landmarks_df,
            video_height_px=meta["height"],
            subject_height_m=subject_height,
        )
        step_width     = compute_step_width(heel_strikes, landmarks_df)
        angles_df      = compute_hip_knee_angles(landmarks_df)

        metrics_dict = {
            "cadence":       cadence,
            "stride_length": stride_length,
            "step_width":    step_width,
            "heel_strikes":  heel_strikes,
            "angles_df":     angles_df,
            "fps":           fps,
        }

        # ── Phase 4: figures (93 → 97 %) ─────────────────────────────────────
        _set(jobs, job_id, progress=93, message="Generating figures…")
        generate_report(metrics_dict, job_dir)   # writes figures/ subdir

        figures = {
            "hip_knee_angles": _file_to_b64(job_dir / "figures" / "hip_knee_angles.png"),
            "stride_length":   _file_to_b64(job_dir / "figures" / "stride_length.png"),
            "cadence":         _file_to_b64(job_dir / "figures" / "cadence.png"),
        }

        # ── Phase 5: PDF (97 → 100 %) ────────────────────────────────────────
        _set(jobs, job_id, progress=97, message="Generating PDF report…")
        from backend.report_generator import build_pdf
        pdf_bytes = build_pdf(
            patient_name=patient_name,
            metrics=metrics_dict,
            figures=figures,
        )

        # ── Store results ─────────────────────────────────────────────────────
        _set(jobs, job_id,
            status="complete",
            progress=100,
            message="Done.",
            pdf_bytes=pdf_bytes,
            results={
                "cadence":            round(cadence, 1),
                "stride_length":      {k: round(v, 4) for k, v in stride_length.items()},
                "step_width":         round(step_width, 4),
                "total_heel_strikes": len(heel_strikes),
                "angle_data":         _sample_angles(angles_df, fps),
                "cadence_rolling":    _rolling_cadence(heel_strikes, fps),
                "figures":            figures,
            },
        )

    except Exception:
        _set(jobs, job_id,
            status="failed",
            progress=0,
            message="Pipeline error.",
            error=traceback.format_exc(),
        )
