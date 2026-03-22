# MotionMD — Gait Analysis Toolkit

Markerless gait analysis using MediaPipe Pose estimation. Built for clinical research at Penn GRASP Lab.

## Setup

```bash
conda activate motionmd
pip install -r requirements.txt
```

## Usage

**Analyze a video file:**
```bash
python scripts/analyze_video.py data/raw/walk.mp4 --output outputs/walk
```

**Live webcam demo:**
```bash
python scripts/live_demo.py
```

## Pipeline

```
Video/Webcam → capture.py → pose.py → gait.py → metrics.py → report.py / viz.py
```

| Module | Responsibility |
|--------|---------------|
| `capture.py` | Frame extraction from video or webcam |
| `pose.py` | MediaPipe pose estimation, keypoint extraction |
| `gait.py` | Heel-strike detection, cycle segmentation, cadence |
| `metrics.py` | Joint angles, symmetry index, angular velocity |
| `viz.py` | Skeleton overlay, joint angle plots, gait cycle charts |
| `report.py` | CSV/JSON export, console summary |

## Outputs

| File | Description |
|------|-------------|
| `joint_angles.csv` | Per-frame joint angles (degrees) |
| `gait_summary.json` | Cadence, stride count, cycle timings |
| `joint_angles.png` | Time-series plot of key joint angles |
| `gait_cycles.png` | Bar chart of stride durations |
| `*_annotated.mp4` | Input video with skeleton overlay |

## Tests

```bash
conda activate motionmd
pip install pytest
pytest tests/
```
