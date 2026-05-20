"""ffmpeg-based clipping: extract a segment of a video into an mp4 file."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)


class ClipError(Exception):
    pass


def ensure_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise ClipError("ffmpeg not found on PATH")
    return path


def cut_clip(
    *,
    source: Path,
    start: float,
    end: float,
    out_path: Path,
    reencode: bool = True,
) -> Path:
    """Cut source[start:end] into out_path. Uses re-encode for accurate cuts by default."""
    if end <= start:
        raise ClipError(f"invalid range start={start} end={end}")
    ensure_ffmpeg()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration = end - start

    if reencode:
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(source),
            "-t",
            f"{duration:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(source),
            "-t",
            f"{duration:.3f}",
            "-c",
            "copy",
            str(out_path),
        ]

    log.info("ffmpeg cut start=%.2f end=%.2f -> %s", start, end, out_path.name)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        log.error("ffmpeg stderr: %s", proc.stderr[-2000:])
        raise ClipError(f"ffmpeg failed with code {proc.returncode}")
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise ClipError("ffmpeg produced empty output")
    return out_path
