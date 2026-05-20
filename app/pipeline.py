"""End-to-end pipeline: download -> transcribe -> score -> clip."""

from __future__ import annotations

import logging
import shutil
import uuid

from .clipper import cut_clip
from .config import settings
from .download import DownloadError, download_video, probe
from .highlight import WordTok, compute_energy_curve, select_highlights
from .jobs import Clip, JobStatus, store
from .transcribe import transcribe

log = logging.getLogger(__name__)


def _set_phase_progress(job_id: str, phase_start: float, phase_end: float):
    """Returns a callable that maps a 0..1 sub-phase progress into the overall progress band."""

    def cb(sub: float, msg: str) -> None:
        overall = phase_start + (phase_end - phase_start) * max(0.0, min(1.0, sub))
        store.update(job_id, progress=overall, message=msg)

    return cb


def run_pipeline(job_id: str) -> None:
    job = store.get(job_id)
    if job is None:
        log.error("run_pipeline: job %s not found", job_id)
        return

    work_dir = settings.clip_dir / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = work_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Probe (cheap, validates URL & duration)
        store.update(job_id, status=JobStatus.DOWNLOADING, progress=0.0, message="probing video")
        info = probe(job.url)
        duration = float(info.get("duration") or 0)
        title = info.get("title") or "video"
        if duration <= 0:
            raise DownloadError("could not determine video duration")
        if duration > settings.max_video_duration_s:
            raise DownloadError(
                f"video too long: {duration:.0f}s > max {settings.max_video_duration_s}s"
            )
        store.update(job_id, video_title=title, video_duration=duration)

        # 2. Download
        cb = _set_phase_progress(job_id, 0.0, 0.30)
        video_path = download_video(job.url, work_dir, progress_cb=cb)

        # 3. Transcribe
        store.update(job_id, status=JobStatus.TRANSCRIBING, message="loading whisper")
        cb = _set_phase_progress(job_id, 0.30, 0.75)
        transcript = transcribe(video_path, progress_cb=cb)

        words_for_score = [
            WordTok(start=w.start, end=w.end, text=w.text) for w in transcript.all_words()
        ]

        # 4. Energy curve
        store.update(
            job_id, status=JobStatus.ANALYZING, progress=0.78, message="analyzing audio energy"
        )
        times, energy = compute_energy_curve(video_path, hop_seconds=0.5)

        # 5. Highlight selection
        store.update(job_id, progress=0.85, message="selecting highlights")
        effective_duration = transcript.duration if transcript.duration > 0 else duration
        highlights = select_highlights(
            duration=effective_duration,
            words=words_for_score,
            energy_times=times,
            energy=energy,
            num_clips=job.num_clips,
            min_duration=job.min_duration,
            max_duration=job.max_duration,
        )

        if not highlights:
            raise RuntimeError("no highlights found (video may be too short or silent)")

        # 6. Cut clips
        store.update(job_id, status=JobStatus.CLIPPING, progress=0.88, message="cutting clips")
        total = len(highlights)
        for i, h in enumerate(highlights):
            clip_id = uuid.uuid4().hex[:8]
            filename = f"clip_{i + 1:02d}_{clip_id}.mp4"
            out = clips_dir / filename
            cut_clip(source=video_path, start=h.start, end=h.end, out_path=out)
            store.add_clip(
                job_id,
                Clip(
                    clip_id=clip_id,
                    start=h.start,
                    end=h.end,
                    score=h.score,
                    title=h.title,
                    filename=filename,
                ),
            )
            store.update(
                job_id,
                progress=0.88 + (0.12 * (i + 1) / total),
                message=f"clipped {i + 1}/{total}",
            )

        # Clean up the big source file but keep clips
        try:
            video_path.unlink(missing_ok=True)
        except Exception:
            pass

        store.update(job_id, status=JobStatus.DONE, progress=1.0, message="done")

    except Exception as e:
        log.exception("pipeline failed for job %s", job_id)
        store.update(
            job_id,
            status=JobStatus.FAILED,
            error=f"{type(e).__name__}: {e}",
            message="failed",
        )


def cleanup_job_files(job_id: str) -> None:
    work_dir = settings.clip_dir / job_id
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
