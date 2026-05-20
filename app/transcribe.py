"""faster-whisper wrapper that returns word-level transcript segments."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from faster_whisper import WhisperModel

from .config import settings

log = logging.getLogger(__name__)


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word]


@dataclass
class Transcript:
    language: str
    duration: float
    segments: list[Segment]

    def all_words(self) -> list[Word]:
        return [w for s in self.segments for w in s.words]


_model: WhisperModel | None = None


def get_model() -> WhisperModel:
    global _model
    if _model is None:
        log.info(
            "loading whisper model=%s device=%s compute_type=%s",
            settings.whisper_model,
            settings.whisper_device,
            settings.whisper_compute_type,
        )
        _model = WhisperModel(
            settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
        )
    return _model


def transcribe(
    audio_path: Path,
    *,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Transcript:
    model = get_model()
    if progress_cb:
        progress_cb(0.05, "running whisper")

    segments_iter, info = model.transcribe(
        str(audio_path),
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    duration = float(info.duration) if info.duration else 0.0
    language = info.language or "unknown"

    out_segments: list[Segment] = []
    for seg in segments_iter:
        words: list[Word] = []
        if seg.words:
            for w in seg.words:
                if w.start is None or w.end is None:
                    continue
                words.append(Word(start=float(w.start), end=float(w.end), text=w.word.strip()))
        out_segments.append(
            Segment(
                start=float(seg.start),
                end=float(seg.end),
                text=(seg.text or "").strip(),
                words=words,
            )
        )
        if progress_cb and duration > 0:
            progress_cb(
                min(0.99, float(seg.end) / duration), f"transcribing {seg.end:.0f}s/{duration:.0f}s"
            )

    if progress_cb:
        progress_cb(1.0, "transcription complete")

    return Transcript(language=language, duration=duration, segments=out_segments)
