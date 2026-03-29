"""Report generation — CSV export and summary text output."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from datetime import datetime

from .gait import GaitSummary
from .metrics import aggregate_metrics


def export_angles_csv(
    timestamps: list[float],
    angle_series: list[dict[str, float]],
    output_path: str | Path,
) -> Path:
    """Write per-frame joint angles to a CSV file.

    Args:
        timestamps: List of frame timestamps in seconds.
        angle_series: List of per-frame angle dicts.
        output_path: Destination CSV path.

    Returns:
        Resolved Path to the written file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Collect all joint names across frames
    joints = sorted({k for frame in angle_series for k in frame})
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp_s"] + joints)
        writer.writeheader()
        for ts, angles in zip(timestamps, angle_series):
            row = {"timestamp_s": f"{ts:.4f}"}
            row.update({j: f"{angles.get(j, ''):.2f}" if j in angles else "" for j in joints})
            writer.writerow(row)

    return output_path.resolve()


def export_gait_json(summary: GaitSummary, output_path: str | Path) -> Path:
    """Write gait summary to a JSON file.

    Args:
        summary: GaitSummary from gait.detect_gait_cycles.
        output_path: Destination JSON path.

    Returns:
        Resolved Path to the written file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "generated_at": datetime.now().isoformat(),
        "cadence_steps_per_min": summary.cadence_steps_per_min,
        "mean_cycle_duration_s": summary.mean_cycle_duration_s,
        "stride_count": summary.stride_count,
        "cycles": [
            {
                "side": c.side,
                "start_frame": c.start_frame,
                "end_frame": c.end_frame,
                "start_time_s": c.start_time_s,
                "end_time_s": c.end_time_s,
                "duration_s": c.duration_s,
            }
            for c in summary.cycles
        ],
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    return output_path.resolve()


def print_summary(summary: GaitSummary, angle_series: list[dict[str, float]]) -> None:
    """Print a formatted gait analysis summary to stdout."""
    print("\n" + "=" * 50)
    print("  MotionMD — Gait Analysis Summary")
    print("=" * 50)
    print(f"  Strides detected   : {summary.stride_count}")
    print(f"  Cadence            : {summary.cadence_steps_per_min:.1f} steps/min")
    print(f"  Mean cycle duration: {summary.mean_cycle_duration_s:.3f} s")

    stats = aggregate_metrics(angle_series)
    if stats:
        print("\n  Joint Angle Statistics (degrees):")
        print(f"  {'Joint':<20} {'Mean':>7} {'Std':>7} {'Min':>7} {'Max':>7}")
        print("  " + "-" * 48)
        for joint, vals in sorted(stats.items()):
            print(f"  {joint:<20} {vals['mean']:>7.1f} {vals['std']:>7.1f} {vals['min']:>7.1f} {vals['max']:>7.1f}")
    print("=" * 50 + "\n")
