"""CLI: Run the full MotionMD pipeline on a video file.

Usage:
    conda activate motionmd
    python scripts/analyze_video.py data/raw/walk.mp4 --output outputs/walk
"""

import argparse
import sys
from pathlib import Path

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motionmd.capture import iter_frames, video_metadata
from motionmd.pose import PoseEstimator
from motionmd.gait import detect_gait_cycles
from motionmd.metrics import compute_joint_angles
from motionmd.report import export_angles_csv, export_gait_json, print_summary
from motionmd.viz import draw_skeleton, plot_joint_angles, plot_gait_summary

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MotionMD — Gait Analysis Pipeline")
    p.add_argument("video", type=Path, help="Path to input video file")
    p.add_argument("--output", type=Path, default=Path("outputs/analysis"), help="Output directory")
    p.add_argument("--no-video", action="store_true", help="Skip annotated video export")
    p.add_argument("--confidence", type=float, default=0.5, help="MediaPipe detection confidence")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.video.exists():
        print(f"Error: video file not found: {args.video}")
        sys.exit(1)

    args.output.mkdir(parents=True, exist_ok=True)
    meta = video_metadata(args.video)
    fps = meta["fps"]
    print(f"Video: {args.video.name}  |  {meta['width']}x{meta['height']}  |  {fps:.1f} fps  |  {meta['duration_s']:.1f}s")

    pose_frames = []
    angle_series = []
    timestamps = []

    # Optional annotated video writer
    writer = None
    if not args.no_video:
        out_video = args.output / (args.video.stem + "_annotated.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video), fourcc, fps, (meta["width"], meta["height"]))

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
                print(f"  Processed frame {i}/{meta['frame_count']}", end="\r")

    if writer:
        writer.release()
        print(f"\nAnnotated video saved: {out_video}")

    # Gait analysis
    summary = detect_gait_cycles(pose_frames, fps=fps)
    print_summary(summary, angle_series)

    # Export outputs
    csv_path = export_angles_csv(timestamps, angle_series, args.output / "joint_angles.csv")
    json_path = export_gait_json(summary, args.output / "gait_summary.json")
    plot_joint_angles(np.array(timestamps), angle_series, save_path=args.output / "joint_angles.png")
    plot_gait_summary(summary, save_path=args.output / "gait_cycles.png")

    print(f"Outputs written to: {args.output}/")


if __name__ == "__main__":
    main()
