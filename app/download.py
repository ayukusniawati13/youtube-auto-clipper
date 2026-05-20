"""yt-dlp wrapper to download a YouTube video to mp4."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from yt_dlp import YoutubeDL

from .config import settings

log = logging.getLogger(__name__)


class DownloadError(Exception):
    pass


def _hook_factory(
    progress_cb: Callable[[float, str], None] | None,
) -> Callable[[dict[str, Any]], None]:
    def hook(d: dict[str, Any]) -> None:
        if progress_cb is None:
            return
        status = d.get("status")
        if status == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes") or 0
            if total:
                progress_cb(
                    downloaded / total, f"downloading {downloaded // 1024} KB / {total // 1024} KB"
                )
        elif status == "finished":
            progress_cb(1.0, "download finished, post-processing")

    return hook


def _base_opts() -> dict[str, Any]:
    opts: dict[str, Any] = {"quiet": True, "no_warnings": True}
    if settings.yt_cookies_file is not None:
        opts["cookiefile"] = str(settings.yt_cookies_file)
    return opts


def probe(url: str) -> dict[str, Any]:
    """Return video metadata without downloading."""
    opts = _base_opts() | {"skip_download": True}
    try:
        with YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            if info is None:
                raise DownloadError("yt-dlp returned no info for URL")
            return info
    except Exception as e:
        raise DownloadError(f"failed to probe URL: {e}") from e


def download_video(
    url: str,
    out_dir: Path,
    *,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Download to out_dir/video.mp4 and return its path.

    Uses a format selector that prefers mp4+m4a streams that can be merged into a single mp4 file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    out_template = str(out_dir / "video.%(ext)s")

    opts: dict[str, Any] = _base_opts() | {
        "format": "bestvideo[ext=mp4][height<=720]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": out_template,
        "merge_output_format": "mp4",
        "noplaylist": True,
        "progress_hooks": [_hook_factory(progress_cb)],
        "retries": 3,
        "fragment_retries": 3,
        "concurrent_fragment_downloads": 4,
    }

    try:
        with YoutubeDL(opts) as ydl:
            ydl.download([url])
    except Exception as e:
        raise DownloadError(f"yt-dlp download failed: {e}") from e

    final = out_dir / "video.mp4"
    if not final.exists():
        candidates = sorted(out_dir.glob("video.*"))
        if not candidates:
            raise DownloadError("download finished but no output file was produced")
        final = candidates[0]
    return final
