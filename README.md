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

---

## Running with Docker

The web interface runs two containers — a FastAPI backend and a React/Vite frontend — wired together by Docker Compose.

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running
- Ports **8000** (backend) and **3000** (frontend) free

### Start

```bash
docker compose up --build
```

On first startup the backend downloads the MediaPipe pose model (~29 MB) automatically. Subsequent starts use the cached model from the `motionmd_configs` volume.

| Service | URL |
|---------|-----|
| Frontend | http://localhost:3000 |
| Backend API | http://localhost:8000 |
| API docs | http://localhost:8000/docs |

Both services have **hot reload** — edit files in `motionmd/`, `backend/`, or `frontend/src/` and changes are reflected immediately without restarting containers.

### Stop

```bash
docker compose down
```

To also remove persistent volumes (model cache, job temp files):

```bash
docker compose down -v
```

### API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/analyze` | Upload video, start job, return `job_id` |
| `GET`  | `/status/{job_id}` | Poll status and progress (0-100) |
| `GET`  | `/results/{job_id}` | Full metrics JSON + recharts data |
| `GET`  | `/report/{job_id}` | Download 3-page PDF report |

### Screenshot

> _Upload → processing → results view screenshot placeholder_
>
> ![MotionMD Web Interface](docs/screenshot.png)

---

## Project structure

```
motionmd/          Core analysis library
  capture.py       Frame extraction
  pose.py          MediaPipe Tasks API wrapper
  gait.py          Gait cycle detection
  metrics.py       Clinical metrics (cadence, stride length, angles, …)
  viz.py           Matplotlib figures
  report.py        CSV / JSON export

backend/
  main.py          FastAPI app (4 endpoints)
  pipeline.py      Background job orchestration
  report_generator.py  ReportLab 3-page PDF

frontend/
  src/
    App.jsx            State machine (idle → processing → complete)
    components/
      UploadZone.jsx   Drag-and-drop upload + patient form
      ProcessingView.jsx  Animated progress bar
      ResultsView.jsx  3 metric cards + 3 recharts panels + PDF download

docker-compose.yml  Backend :8000, Frontend :3000, hot reload
```
