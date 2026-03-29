"""Benchmark MotionMD against ground-truth gait datasets.

Designed to run against PhysioNet or OpenCapBench exports.

Ground-truth CSV format (one file per dataset or per video):
    video_name, metric, ground_truth_value

    video_name  — filename (without extension) matching a .mp4 in --data-dir/videos/
    metric      — one of: cadence, stride_length_left_m, stride_length_right_m,
                          stride_length_asymmetry_pct, step_width_normalised
    ground_truth_value — float

Directory layout expected under --data-dir:
    <data-dir>/
      videos/          .mp4 files
      ground_truth.csv ground-truth CSV (or pass explicit path with --gt-csv)

Outputs (written to --results-dir, default: results/):
    benchmark_results.csv   — per-row comparison
    benchmark_summary.txt   — MAE + RMSE per metric printed to stdout and saved
"""

from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Suppress noisy mediapipe / TF logs.
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")

warnings.filterwarnings("ignore")

from motionmd.capture import video_metadata
from motionmd.pose import PoseEstimator
from motionmd.metrics import (
    pose_frames_to_df,
    detect_heel_strikes,
    compute_cadence,
    compute_stride_length,
    compute_step_width,
)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MotionMD — benchmark against labelled gait datasets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--data-dir", type=Path, required=True,
        help="Root dataset directory (must contain videos/ sub-folder)",
    )
    p.add_argument(
        "--gt-csv", type=Path, default=None,
        help="Path to ground-truth CSV (default: <data-dir>/ground_truth.csv)",
    )
    p.add_argument(
        "--results-dir", type=Path, default=Path("results"),
        help="Directory to write outputs (default: results/)",
    )
    p.add_argument(
        "--subject-height", type=float, default=1.75,
        help="Default subject height in metres when not in CSV (default: 1.75)",
    )
    p.add_argument(
        "--confidence", type=float, default=0.5,
        help="MediaPipe detection confidence threshold (default: 0.5)",
    )
    p.add_argument(
        "--max-videos", type=int, default=None,
        help="Process only the first N videos (useful for quick smoke tests)",
    )
    return p.parse_args()


# ── Pipeline runner ───────────────────────────────────────────────────────────

def run_motionmd(
    video_path: Path,
    subject_height_m: float,
    confidence: float,
) -> dict[str, float]:
    """Run the MotionMD pipeline on one video and return scalar metric dict.

    Returns:
        Dict with keys: cadence, stride_length_left_m, stride_length_right_m,
        stride_length_asymmetry_pct, step_width_normalised.
        All values are 0.0 on failure.
    """
    empty: dict[str, float] = {
        "cadence": 0.0,
        "stride_length_left_m": 0.0,
        "stride_length_right_m": 0.0,
        "stride_length_asymmetry_pct": 0.0,
        "step_width_normalised": 0.0,
    }

    try:
        meta = video_metadata(video_path)
        fps: float = meta["fps"]
        video_height_px: int = meta["height"]

        pose_frames = []
        with PoseEstimator(min_detection_confidence=confidence) as estimator:
            from motionmd.capture import iter_frames
            for i, frame in enumerate(iter_frames(str(video_path))):
                pose = estimator.process(frame, frame_idx=i, timestamp_s=i / fps)
                pose_frames.append(pose)

        landmarks_df = pose_frames_to_df(pose_frames)
        heel_strikes = detect_heel_strikes(landmarks_df)

        if len(heel_strikes) < 2:
            return empty

        cadence = compute_cadence(heel_strikes, fps)
        sl = compute_stride_length(
            heel_strikes, landmarks_df,
            video_height_px=video_height_px,
            subject_height_m=subject_height_m,
        )
        step_width = compute_step_width(heel_strikes, landmarks_df)

        return {
            "cadence": cadence,
            "stride_length_left_m": sl["left_mean"],
            "stride_length_right_m": sl["right_mean"],
            "stride_length_asymmetry_pct": sl["asymmetry_index"],
            "step_width_normalised": step_width,
        }

    except Exception as exc:  # noqa: BLE001
        print(f"    [WARN] pipeline failed for {video_path.name}: {exc}")
        return empty


# ── Statistics ────────────────────────────────────────────────────────────────

def _mae(errors: list[float]) -> float:
    return float(np.mean(np.abs(errors))) if errors else float("nan")


def _rmse(errors: list[float]) -> float:
    return float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan")


def summarise(results_df: pd.DataFrame) -> pd.DataFrame:
    """Compute MAE and RMSE per metric from a benchmark results DataFrame."""
    rows = []
    for metric, grp in results_df.groupby("metric"):
        errors = (grp["motionmd_value"] - grp["ground_truth_value"]).tolist()
        rows.append({
            "metric": metric,
            "n": len(grp),
            "mae": _mae(errors),
            "rmse": _rmse(errors),
        })
    return pd.DataFrame(rows).sort_values("metric").reset_index(drop=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # Resolve paths
    videos_dir = args.data_dir / "videos"
    gt_csv_path = args.gt_csv or args.data_dir / "ground_truth.csv"

    if not videos_dir.is_dir():
        print(f"Error: videos directory not found: {videos_dir}")
        sys.exit(1)
    if not gt_csv_path.is_file():
        print(f"Error: ground-truth CSV not found: {gt_csv_path}")
        sys.exit(1)

    args.results_dir.mkdir(parents=True, exist_ok=True)

    # Load ground truth
    gt = pd.read_csv(gt_csv_path)
    required_cols = {"video_name", "metric", "ground_truth_value"}
    if not required_cols.issubset(gt.columns):
        print(f"Error: ground_truth.csv must have columns: {required_cols}")
        print(f"  Found: {set(gt.columns)}")
        sys.exit(1)

    # Check for optional per-video subject_height column
    has_height_col = "subject_height_m" in gt.columns

    # Unique videos to process
    unique_videos: list[str] = sorted(gt["video_name"].unique().tolist())
    if args.max_videos:
        unique_videos = unique_videos[: args.max_videos]

    print(f"MotionMD Benchmark")
    print(f"  Dataset   : {args.data_dir}")
    print(f"  Videos    : {len(unique_videos)}")
    print(f"  GT file   : {gt_csv_path}")
    print(f"  Results → : {args.results_dir}")
    print()

    result_rows: list[dict] = []

    for vid_idx, video_name in enumerate(unique_videos, start=1):
        # Find video file (accept common extensions)
        video_path: Path | None = None
        for ext in (".mp4", ".avi", ".mov", ".mkv"):
            candidate = videos_dir / f"{video_name}{ext}"
            if candidate.exists():
                video_path = candidate
                break

        if video_path is None:
            print(f"[{vid_idx}/{len(unique_videos)}] SKIP {video_name} — video file not found")
            continue

        print(f"[{vid_idx}/{len(unique_videos)}] {video_name}", end=" … ", flush=True)

        # Subject height: prefer per-video column in GT CSV if available
        if has_height_col:
            h_vals = gt.loc[gt["video_name"] == video_name, "subject_height_m"].dropna()
            subject_height_m = float(h_vals.iloc[0]) if not h_vals.empty else args.subject_height
        else:
            subject_height_m = args.subject_height

        estimates = run_motionmd(video_path, subject_height_m, args.confidence)
        print("done")

        # Match estimates against ground-truth rows for this video
        video_gt = gt[gt["video_name"] == video_name]
        for _, gt_row in video_gt.iterrows():
            metric = str(gt_row["metric"])
            gt_value = float(gt_row["ground_truth_value"])
            motionmd_value = estimates.get(metric, float("nan"))

            if math.isnan(motionmd_value) or gt_value == 0:
                error_pct = float("nan")
            else:
                error_pct = abs(motionmd_value - gt_value) / abs(gt_value) * 100.0

            result_rows.append({
                "subject_id": video_name,
                "metric": metric,
                "motionmd_value": round(motionmd_value, 4),
                "ground_truth_value": round(gt_value, 4),
                "error_pct": round(error_pct, 2) if not math.isnan(error_pct) else float("nan"),
            })

    if not result_rows:
        print("\nNo results produced — check that video files exist and names match the CSV.")
        sys.exit(1)

    # Save detailed results
    results_df = pd.DataFrame(result_rows)
    results_csv = args.results_dir / "benchmark_results.csv"
    results_df.to_csv(results_csv, index=False)
    print(f"\nResults → {results_csv}  ({len(results_df)} rows)\n")

    # Summary table
    summary_df = summarise(results_df)
    col_w = max(len(m) for m in summary_df["metric"]) + 2

    header = f"  {'Metric':<{col_w}}  {'N':>4}  {'MAE':>10}  {'RMSE':>10}"
    separator = "  " + "-" * (len(header) - 2)
    lines = ["\nBenchmark Summary", separator, header, separator]

    for _, row in summary_df.iterrows():
        lines.append(
            f"  {row['metric']:<{col_w}}  {int(row['n']):>4}"
            f"  {row['mae']:>10.4f}  {row['rmse']:>10.4f}"
        )
    lines.append(separator)
    report_text = "\n".join(lines) + "\n"

    print(report_text)

    summary_path = args.results_dir / "benchmark_summary.txt"
    summary_path.write_text(report_text)
    print(f"Summary → {summary_path}")


if __name__ == "__main__":
    main()
