"""CLI: Real-time gait analysis from webcam.

Usage:
    conda activate motionmd
    python scripts/live_demo.py
    python scripts/live_demo.py --camera 1   # use second camera
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
from motionmd.capture import iter_frames
from motionmd.pose import PoseEstimator
from motionmd.metrics import compute_joint_angles
from motionmd.viz import draw_skeleton


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MotionMD — Live Webcam Demo")
    p.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    p.add_argument("--confidence", type=float, default=0.5, help="MediaPipe detection confidence")
    return p.parse_args()


def overlay_angles(frame, angles: dict) -> None:
    """Draw joint angles as text overlay on frame (in-place)."""
    y = 30
    for joint, angle in sorted(angles.items()):
        cv2.putText(frame, f"{joint}: {angle:.1f}°", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        y += 20


def main():
    args = parse_args()
    print(f"Opening camera {args.camera}. Press 'q' to quit.")

    with PoseEstimator(min_detection_confidence=args.confidence) as estimator:
        for i, frame in enumerate(iter_frames(args.camera)):
            pose = estimator.process(frame, frame_idx=i, timestamp_s=i / 30.0)
            annotated = draw_skeleton(frame, pose)
            angles = compute_joint_angles(pose)
            overlay_angles(annotated, angles)

            cv2.imshow("MotionMD — Live Demo (q to quit)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
