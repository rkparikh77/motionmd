# motionmd: Markerless Monocular Gait Analysis with Pose Estimation

**Computer vision for clinical biomechanics: markerless human pose estimation (MediaPipe Pose) on ordinary single-camera video, turned into spatiotemporal gait metrics, annotated video, CSV and PDF reports.**

[![Tests](https://github.com/rkparikh77/motionmd/actions/workflows/test.yml/badge.svg)](https://github.com/rkparikh77/motionmd/actions/workflows/test.yml)

Markerless, monocular gait analysis using MediaPipe Pose estimation. Built for clinical research at Penn GRASP Lab.

From a single ordinary video of someone walking, MotionMD extracts cadence, stride length, left/right stride asymmetry, step width, and hip and knee range of motion, then produces an annotated video, CSV exports, and a PDF report.

MotionMD is the movement-measurement layer for [Understudy](https://rkparikh77.github.io/understudy-rehab/), a home rehab robot that learns therapy from a therapist's demonstrations.

---

## Highlights

- **Gait metrics:** cadence, stride length, left/right stride asymmetry, step width, hip and knee range of motion.
- **Tooling:** CLI, Dockerized web interface, benchmarking script for labelled datasets, CI-tested.
- **Research prototype:** validation against Vicon motion capture is pending; not for clinical use.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The MediaPipe pose model (~29 MB) is downloaded automatically on first run.

---

## Quick start — CLI

**Analyze a video file:**

```bash
python scripts/analyze_video.py data/raw/walk.mp4 \
    --output outputs/walk \
    --subject-height 1.72
```

```
Video : walk.mp4  |  1920×1080  |  30.0 fps  |  12.3 s
Phase 1/3 — Extracting pose landmarks …
Phase 2/3 — Computing clinical gait metrics …
Phase 3/3 — Generating report and exports …

================================================
  MotionMD — Clinical Gait Report
================================================
  Cadence                          112.4  steps/min
  Heel strikes detected               18
  Stride length — left             1.342  m
  Stride length — right            1.361  m
  Stride length asymmetry            1.4  %
  Step width (normalised)          0.0821
================================================
```

**Live webcam demo:**

```bash
python scripts/live_demo.py
```

**All CLI flags:**

```
python scripts/analyze_video.py --help

positional arguments:
  video                 Path to input video file

options:
  --output PATH         Output directory (default: outputs/analysis)
  --no-video            Skip annotated video export
  --confidence FLOAT    MediaPipe detection confidence (default: 0.5)
  --subject-height M    Subject standing height in metres (default: 1.75)
```

---

## Web interface (Docker)

A FastAPI backend + React/Vite frontend run in Docker Compose.

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running
- Ports **8000** (backend) and **3000** (frontend) free

### Start

```bash
docker compose up --build
```

On first startup the backend downloads the MediaPipe pose model (~29 MB) into a persistent volume. Subsequent starts are instant.

| Service | URL |
|---------|-----|
| Frontend | http://localhost:3000 |
| Backend API | http://localhost:8000 |
| API docs | http://localhost:8000/docs |

Both services have **hot reload** — edit files in `motionmd/`, `backend/`, or `frontend/src/` and changes appear immediately.

### Stop

```bash
docker compose down              # stop containers
docker compose down -v           # also remove volumes (model cache, job files)
```

### API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/analyze` | Upload video, start background job, return `job_id` |
| `GET`  | `/status/{job_id}` | Poll status and integer progress (0–100) |
| `GET`  | `/results/{job_id}` | Full metrics JSON + recharts-ready time-series data |
| `GET`  | `/report/{job_id}` | Download 3-page PDF report |
| `GET`  | `/health` | Liveness check |

---

## Benchmarking against labelled datasets

```bash
# PhysioNet / OpenCapBench layout:
#   data/benchmark/videos/    — .mp4 files
#   data/benchmark/ground_truth.csv

python scripts/benchmark_vs_dataset.py \
    --data-dir data/benchmark \
    --subject-height 1.75 \
    --results-dir results/

# Outputs:
#   results/benchmark_results.csv  — per-row comparison
#   results/benchmark_summary.txt  — MAE + RMSE per metric
```

Ground-truth CSV format:

```csv
video_name,metric,ground_truth_value
subject01,cadence,112.0
subject01,stride_length_left_m,1.35
subject01,stride_length_right_m,1.33
```

---

## Tests

```bash
source .venv/bin/activate
pytest tests/ -v
```

CI runs automatically on every push to `main` via GitHub Actions.

---

## Pipeline

```
Video / Webcam
  └─ capture.py      frame extraction
  └─ pose.py         MediaPipe Tasks API (PoseLandmarker)
  └─ metrics.py      clinical gait metrics
  └─ viz.py          Matplotlib figures
  └─ report.py       CSV / JSON export
       └─ backend/   FastAPI + ReportLab PDF (web UI only)
```

| Module | Responsibility |
|--------|---------------|
| `capture.py` | `iter_frames()` generator, `video_metadata()` |
| `pose.py` | MediaPipe Tasks API wrapper, `PoseFrame` dataclass |
| `gait.py` | `GaitCycle` / `GaitSummary`, `detect_gait_cycles()` |
| `metrics.py` | Heel-strike detection, cadence, stride length, step width, joint angles |
| `viz.py` | Skeleton overlay, joint angle plots, gait cycle charts |
| `report.py` | CSV / JSON export, console summary |

---

## Clinical Metrics Reference

| Metric | Method | Normal range (adults) | Reference |
|--------|--------|-----------------------|-----------|
| **Cadence** | Step-rate from heel-strike intervals | 100–130 steps/min | Winter (2009) |
| **Stride length** | Horizontal heel displacement × calibration factor | 1.3–1.6 m | Winter (2009) |
| **Stride asymmetry (AI)** | Robinson AI = \|L − R\| / mean(L, R) × 100 | < 5 % | Robinson et al. (1987) |
| **Step width** | Mediolateral heel separation at strike events | 0.06–0.12 m | Perry & Burnfield (2010) |
| **Hip flexion ROM** | Shoulder → hip → knee angle (2-D, sagittal) | 0–50 ° | Winter (2009) |
| **Knee flexion ROM** | Hip → knee → ankle angle (2-D, sagittal) | 0–70 ° | Winter (2009) |

Calibration: leg length ≈ 0.53 × subject height (Winter 2009, Table 4.1); pixels → metres using the most static frame in the video.

---

## Validation

> Formal comparison against Vicon 3-D motion capture is in progress (IRB approval pending).

Accuracy numbers will be reported here once that comparison is complete. To benchmark against your own labelled data, run `scripts/benchmark_vs_dataset.py`.

---

## Limitations

- **Monocular / markerless**: no stereo depth; metric scale requires subject height input. Depth error propagates into stride-length estimates.
- **2-D projection**: joint angles computed in the image plane. Out-of-plane rotation (e.g., toe-out gait, camera off-axis) introduces systematic bias.
- **Single camera, fixed viewpoint**: full-body occlusion or extreme camera angles degrade landmark visibility.
- **Not FDA cleared**: MotionMD is a research prototype. It has **not** undergone regulatory review and must **not** be used for clinical diagnosis, treatment decisions, or patient care.
- **Validation status**: quantitative accuracy against gold-standard (Vicon) has not yet been published. See Roadmap.

---

## Roadmap

- [ ] IRB-approved study comparing MotionMD cadence / stride-length estimates against Vicon 3-D marker tracking
- [ ] OpenCapBench integration (automated CI benchmark on public dataset)
- [ ] Real-time mode: per-frame metric overlay streamed to browser via WebSocket
- [ ] Multi-person tracking support
- [ ] Mobile deployment (ONNX export for on-device inference)
- [ ] Foot-progression angle and toe clearance metrics

---

## Project structure

```
motionmd/                  Core analysis library
  capture.py               Frame extraction
  pose.py                  MediaPipe Tasks API wrapper
  gait.py                  Gait cycle detection
  metrics.py               Clinical metrics (cadence, stride length, angles, …)
  viz.py                   Matplotlib figures
  report.py                CSV / JSON export

backend/
  main.py                  FastAPI app (5 endpoints)
  pipeline.py              Background job orchestration
  report_generator.py      ReportLab 3-page PDF

frontend/
  src/
    App.jsx                State machine (idle → processing → complete)
    components/
      UploadZone.jsx        Drag-and-drop upload + patient form
      ProcessingView.jsx    Animated progress bar
      ResultsView.jsx       3 metric cards + 3 recharts panels + PDF download

scripts/
  analyze_video.py          CLI pipeline
  benchmark_vs_dataset.py   Dataset benchmarking
  live_demo.py              Webcam demo

docker-compose.yml          Backend :8000, Frontend :3000, hot reload
.github/workflows/test.yml  CI: pytest on push to main
```

---

## Citations

- Winter, D. A. (2009). *Biomechanics and Motor Control of Human Movement* (4th ed.). Wiley. ISBN 978-0-470-39818-0.
- Robinson, R. O., Herzog, W., & Nigg, B. M. (1987). Use of force platform variables to quantify the effects of chiropractic manipulation on gait symmetry. *Journal of Manipulative and Physiological Therapeutics*, 10(4), 172–176.
- Perry, J., & Burnfield, J. M. (2010). *Gait Analysis: Normal and Pathological Function* (2nd ed.). SLACK Inc.
- Lugaresi, C., Tang, J., Nash, H., McClanahan, C., Uboweja, E., Hays, M., … Grundmann, M. (2019). MediaPipe: A framework for perceiving and processing reality. *Third Workshop on Computer Vision for AR/VR at CVPR 2019*.
- PhysioNet: Goldberger, A. L., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215–e220.
