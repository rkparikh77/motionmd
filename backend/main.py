"""MotionMD FastAPI backend.

Endpoints
---------
POST /analyze            Upload video → start background job → return job_id
GET  /status/{job_id}    Poll processing status and progress
GET  /results/{job_id}   Full metrics JSON + base64 figures for frontend charts
GET  /report/{job_id}    Stream PDF download
"""

from __future__ import annotations

import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

# ── Ensure project root is on sys.path so `import motionmd` works ─────────────
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import shutil
import tempfile

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

app = FastAPI(title="MotionMD API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://frontend:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory job store ───────────────────────────────────────────────────────
# { job_id: { status, progress, message, results, pdf_bytes, error, created_at } }
jobs: dict[str, dict[str, Any]] = {}

UPLOAD_DIR = Path(tempfile.gettempdir()) / "motionmd" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ── Background task wrapper ───────────────────────────────────────────────────

def _run(video_path: Path, job_id: str, subject_height: float, patient_name: str) -> None:
    from backend.pipeline import run_pipeline
    run_pipeline(
        video_path=video_path,
        job_id=job_id,
        jobs=jobs,
        subject_height=subject_height,
        patient_name=patient_name,
    )
    # Clean up uploaded video after processing
    try:
        video_path.unlink(missing_ok=True)
    except OSError:
        pass


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/analyze")
async def analyze(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(..., description="MP4/AVI/MOV video file"),
    patient_name: str = Form(default="Unknown"),
    subject_height: float = Form(default=1.75, ge=1.0, le=2.5),
) -> dict:
    """Accept a video upload, enqueue background processing, return a job_id."""
    job_id = str(uuid.uuid4())

    # Save upload to a stable temp path
    suffix = Path(video.filename or "video.mp4").suffix or ".mp4"
    video_path = UPLOAD_DIR / f"{job_id}{suffix}"
    with video_path.open("wb") as f:
        shutil.copyfileobj(video.file, f)

    jobs[job_id] = {
        "status":     "processing",
        "progress":   0,
        "message":    "Queued…",
        "results":    None,
        "pdf_bytes":  None,
        "error":      None,
        "created_at": datetime.utcnow().isoformat(),
    }

    background_tasks.add_task(_run, video_path, job_id, subject_height, patient_name)
    return {"job_id": job_id}


@app.get("/status/{job_id}")
def status(job_id: str) -> dict:
    """Return current job status and progress (0-100)."""
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "status":   job["status"],
        "progress": job["progress"],
        "message":  job.get("message", ""),
    }


@app.get("/results/{job_id}")
def results(job_id: str) -> dict:
    """Return full analysis results including metrics and base64 figures."""
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] == "failed":
        raise HTTPException(status_code=500, detail=job.get("error", "Pipeline failed"))
    if job["status"] != "complete":
        raise HTTPException(status_code=202, detail="Processing not complete yet")
    return job["results"]


@app.get("/report/{job_id}")
def report(job_id: str) -> Response:
    """Stream the PDF report as a file download."""
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "complete" or not job.get("pdf_bytes"):
        raise HTTPException(status_code=202, detail="Report not ready")
    return Response(
        content=job["pdf_bytes"],
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="motionmd_{job_id[:8]}.pdf"'},
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "jobs": len(jobs)}
