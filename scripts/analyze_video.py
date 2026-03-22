"""CLI: Run the full MotionMD pipeline on a video file.

Usage:
    conda activate motionmd
    python scripts/analyze_video.py data/raw/walk.mp4 --output outputs/walk
    python scripts/analyze_video.py data/raw/walk.mp4 --output outputs/walk --subject-height 1.68
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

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
    aggregate_metrics,
)
from motionmd.report import export_angles_csv, export_gait_json, print_summary
from motionmd.gait import detect_gait_cycles
from motionmd.viz import draw_skeleton, plot_joint_angles, plot_gait_summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MotionMD — Gait Analysis Pipeline")
    p.add_argument("video", type=Path, help="Path to input video file")
    p.add_argument("--output", type=Path, default=Path("outputs/analysis"),
                   help="Output directory (default: outputs/analysis)")
    p.add_argument("--no-video", action="store_true",
                   help="Skip annotated video export")
    p.add_argument("--confidence", type=float, default=0.5,
                   help="MediaPipe detection confidence (default: 0.5)")
    p.add_argument("--subject-height", type=float, default=1.75,
                   help="Subject standing height in metres (default: 1.75)")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.video.exists():
        print(f"Error: video file not found: {args.video}")
        sys.exit(1)

    args.output.mkdir(parents=True, exist_ok=True)
    meta = video_metadata(args.video)
    fps = meta["fps"]
    print(
        f"Video : {args.video.name}  |  "
        f"{meta['width']}×{meta['height']}  |  "
        f"{fps:.1f} fps  |  {meta['duration_s']:.1f} s"
    )

    pose_frames = []
    angle_series = []
    timestamps = []

    # Optional annotated video writer
    writer = None
    if not args.no_video:
        out_video = args.output / (args.video.stem + "_annotated.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(out_video), fourcc, fps, (meta["width"], meta["height"])
        )

    # ── Phase 1: Pose extraction ──────────────────────────────────────────────
    print("Phase 1/3 — Extracting pose landmarks …")
    with PoseEstimator(min_detection_confidence=args.confidence) as estimator:
        for i, frame in enumerate(iter_frames(str(args.video))):
            ts = i / fps
            pose = estimator.process(frame, frame_idx=i, timestamp_s=ts)
            pose_frames.append(pose)
            angle_series.append(compute_joint_angles(pose))
            timestamps.append(ts)

            if writer:
                annotated = draw_skeleton(frame, pose)
                writer.write(annotated)

            if i % 100 == 0:
                print(f"  frame {i}/{meta['frame_count']}", end="\r")

    print(f"  {meta['frame_count']}/{meta['frame_count']} frames processed.  ")

    if writer:
        writer.release()
        print(f"  Annotated video → {out_video}")

    # ── Phase 2: Clinical gait metrics ────────────────────────────────────────
    print("Phase 2/3 — Computing clinical gait metrics …")

    landmarks_df = pose_frames_to_df(pose_frames)

    heel_strikes  = detect_heel_strikes(landmarks_df)
    cadence       = compute_cadence(heel_strikes, fps)
    stride_length = compute_stride_length(
        heel_strikes, landmarks_df,
        video_height_px=meta["height"],
        subject_height_m=args.subject_height,
    )
    step_width = compute_step_width(heel_strikes, landmarks_df)
    angles_df  = compute_hip_knee_angles(landmarks_df)

    metrics_dict = {
        "cadence":       cadence,
        "stride_length": stride_length,
        "step_width":    step_width,
        "heel_strikes":  heel_strikes,
        "angles_df":     angles_df,
        "fps":           fps,
    }

    # ── Phase 3: Export ───────────────────────────────────────────────────────
    print("Phase 3/3 — Generating report and exports …")

    generate_report(metrics_dict, args.output)

    # Legacy exports (joint angle CSV + gait cycle JSON from gait.py)
    gait_summary = detect_gait_cycles(pose_frames, fps=fps)
    print_summary(gait_summary, angle_series)
    export_angles_csv(timestamps, angle_series, args.output / "joint_angles.csv")
    export_gait_json(gait_summary, args.output / "gait_summary.json")
    plot_joint_angles(
        np.array(timestamps), angle_series,
        save_path=args.output / "joint_angles.png",
    )
    plot_gait_summary(gait_summary, save_path=args.output / "gait_cycles.png")

    print(f"\nAll outputs written to: {args.output}/")
    print(f"  gait_metrics.csv")
    print(f"  figures/hip_knee_angles.png")
    print(f"  figures/stride_length.png")
    print(f"  figures/cadence.png")
    print(f"  joint_angles.csv  |  gait_summary.json  |  joint_angles.png  |  gait_cycles.png")


if __name__ == "__main__":
    main()
