"""FastAPI app — endpoints + static frontend."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import settings
from .jobs import store
from .pipeline import cleanup_job_files, run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger(__name__)

app = FastAPI(title="YouTube Auto-Clipper", version="0.1.0")

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


_YT_URL_RE = re.compile(
    r"^https?://(www\.|m\.|music\.)?(youtube\.com/(watch\?v=|shorts/|embed/|live/)[\w\-]+|youtu\.be/[\w\-]+)",
    re.IGNORECASE,
)


def _is_youtube_url(url: str) -> bool:
    return bool(_YT_URL_RE.match(url.strip()))


class CreateJobRequest(BaseModel):
    url: str
    num_clips: int = Field(default=settings.default_num_clips, ge=1, le=10)
    min_duration: int = Field(default=settings.default_min_duration_s, ge=10, le=120)
    max_duration: int = Field(default=settings.default_max_duration_s, ge=15, le=180)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config")
def get_config() -> dict[str, object]:
    return {
        "whisper_model": settings.whisper_model,
        "whisper_device": settings.whisper_device,
        "max_video_duration_s": settings.max_video_duration_s,
        "default_num_clips": settings.default_num_clips,
        "default_min_duration_s": settings.default_min_duration_s,
        "default_max_duration_s": settings.default_max_duration_s,
        "yt_cookies_loaded": settings.yt_cookies_file is not None,
    }


@app.post("/api/jobs")
def create_job(req: CreateJobRequest, background: BackgroundTasks) -> dict[str, str]:
    url = req.url.strip()
    if not _is_youtube_url(url):
        raise HTTPException(status_code=400, detail="invalid YouTube URL")
    if req.max_duration < req.min_duration:
        raise HTTPException(status_code=400, detail="max_duration must be >= min_duration")

    job = store.create(
        url=url,
        num_clips=req.num_clips,
        min_duration=req.min_duration,
        max_duration=req.max_duration,
    )
    log.info("created job %s for url=%s", job.job_id, url)
    background.add_task(run_pipeline, job.job_id)
    return {"job_id": job.job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, object]:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job.to_dict()


@app.get("/api/jobs/{job_id}/clips/{clip_id}")
def get_clip(job_id: str, clip_id: str) -> FileResponse:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    clip = next((c for c in job.clips if c.clip_id == clip_id), None)
    if clip is None:
        raise HTTPException(status_code=404, detail="clip not found")
    clip_path = settings.clip_dir / job_id / "clips" / clip.filename
    if not clip_path.exists():
        raise HTTPException(status_code=404, detail="clip file missing")
    return FileResponse(
        clip_path,
        media_type="video/mp4",
        filename=clip.filename,
        headers={"Accept-Ranges": "bytes"},
    )


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict[str, str]:
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    cleanup_job_files(job_id)
    return {"status": "deleted", "job_id": job_id}
