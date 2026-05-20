"""In-memory job store with thread-safe updates."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class JobStatus(StrEnum):
    QUEUED = "queued"
    DOWNLOADING = "downloading"
    TRANSCRIBING = "transcribing"
    ANALYZING = "analyzing"
    CLIPPING = "clipping"
    DONE = "done"
    FAILED = "failed"


@dataclass
class Clip:
    clip_id: str
    start: float
    end: float
    score: float
    title: str
    filename: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "start": round(self.start, 2),
            "end": round(self.end, 2),
            "duration": round(self.end - self.start, 2),
            "score": round(self.score, 3),
            "title": self.title,
        }


@dataclass
class Job:
    job_id: str
    url: str
    num_clips: int
    min_duration: int
    max_duration: int
    status: JobStatus = JobStatus.QUEUED
    progress: float = 0.0
    message: str = "queued"
    error: str | None = None
    video_title: str | None = None
    video_duration: float | None = None
    clips: list[Clip] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "url": self.url,
            "status": self.status.value,
            "progress": round(self.progress, 3),
            "message": self.message,
            "error": self.error,
            "video_title": self.video_title,
            "video_duration": self.video_duration,
            "clips": [c.to_dict() for c in self.clips],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class JobStore:
    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, url: str, num_clips: int, min_duration: int, max_duration: int) -> Job:
        job = Job(
            job_id=uuid.uuid4().hex[:12],
            url=url,
            num_clips=num_clips,
            min_duration=min_duration,
            max_duration=max_duration,
        )
        with self._lock:
            self._jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        progress: float | None = None,
        message: str | None = None,
        error: str | None = None,
        video_title: str | None = None,
        video_duration: float | None = None,
    ) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if status is not None:
                job.status = status
            if progress is not None:
                job.progress = max(0.0, min(1.0, progress))
            if message is not None:
                job.message = message
            if error is not None:
                job.error = error
            if video_title is not None:
                job.video_title = video_title
            if video_duration is not None:
                job.video_duration = video_duration
            job.updated_at = time.time()
            return job

    def add_clip(self, job_id: str, clip: Clip) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.clips.append(clip)
                job.updated_at = time.time()

    def all_ids(self) -> list[str]:
        with self._lock:
            return list(self._jobs.keys())

    def prune_older_than(self, ttl_s: float) -> list[Job]:
        """Remove jobs older than ttl_s. Returns pruned jobs so caller can clean files."""
        cutoff = time.time() - ttl_s
        pruned: list[Job] = []
        with self._lock:
            to_remove = [jid for jid, j in self._jobs.items() if j.updated_at < cutoff]
            for jid in to_remove:
                pruned.append(self._jobs.pop(jid))
        return pruned


store = JobStore()
