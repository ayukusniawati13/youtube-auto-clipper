"""Application configuration via environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _optional_path_env(name: str) -> Path | None:
    raw = os.environ.get(name)
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.exists() else None


@dataclass(frozen=True)
class Settings:
    whisper_model: str = os.environ.get("WHISPER_MODEL", "base")
    whisper_device: str = os.environ.get("WHISPER_DEVICE", "cpu")
    whisper_compute_type: str = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")
    max_video_duration_s: int = _int_env("MAX_VIDEO_DURATION_S", 1800)
    clip_dir: Path = Path(os.environ.get("CLIP_DIR", "/tmp/yt-clipper"))
    default_num_clips: int = _int_env("DEFAULT_NUM_CLIPS", 5)
    default_min_duration_s: int = _int_env("DEFAULT_MIN_DURATION_S", 20)
    default_max_duration_s: int = _int_env("DEFAULT_MAX_DURATION_S", 45)
    job_ttl_s: int = _int_env("JOB_TTL_S", 3600)
    # Optional Netscape-format cookies file for yt-dlp (e.g. for age-restricted videos
    # or videos YouTube now requires sign-in to access).
    yt_cookies_file: Path | None = _optional_path_env("YT_COOKIES_FILE")


settings = Settings()
settings.clip_dir.mkdir(parents=True, exist_ok=True)
