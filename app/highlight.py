"""Highlight detection: score sliding windows over (audio energy, speech density, keywords).

The function `select_highlights` is pure and unit-testable — pass in synthetic transcript words
and an energy curve, get back a list of (start, end, score, title) tuples.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

# Multilingual keywords that often mark a "highlight" moment.
# Lowercase ASCII only — matched against lowercased+normalized transcript text.
HIGHLIGHT_KEYWORDS: tuple[str, ...] = (
    # English
    "wow",
    "amazing",
    "incredible",
    "insane",
    "crazy",
    "the best",
    "look at this",
    "look at that",
    "watch this",
    "check this out",
    "oh my god",
    "omg",
    "no way",
    "unbelievable",
    "actually",
    "the trick is",
    "the secret",
    "the key",
    "here's the thing",
    "i can't believe",
    "you won't believe",
    "the truth",
    "shocking",
    # Indonesian
    "luar biasa",
    "wah",
    "gila",
    "keren",
    "mantap",
    "mantul",
    "ternyata",
    "ternyata begini",
    "kuncinya",
    "rahasianya",
    "lihat ini",
    "lihat itu",
    "perhatikan",
    "coba lihat",
    "ya ampun",
    "astaga",
    "masa sih",
    "beneran",
    "serius",
    "tidak menyangka",
    "gak nyangka",
    "ngga nyangka",
    "yang penting",
    "intinya",
    "kesimpulannya",
    "tips",
    "trik",
    "cara",
)

_WORD_RE = re.compile(r"[a-z\u00c0-\u017f0-9']+", re.IGNORECASE)


@dataclass(frozen=True)
class WordTok:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Highlight:
    start: float
    end: float
    score: float
    title: str


def _normalize(s: str) -> str:
    return s.lower().strip()


def _energy_at(times: np.ndarray, energy: np.ndarray, t0: float, t1: float) -> float:
    if energy.size == 0 or times.size == 0:
        return 0.0
    mask = (times >= t0) & (times < t1)
    if not mask.any():
        return 0.0
    return float(energy[mask].mean())


def _density(words: list[WordTok], t0: float, t1: float) -> float:
    if t1 <= t0:
        return 0.0
    n = sum(1 for w in words if w.start >= t0 and w.end <= t1)
    return n / (t1 - t0)


def _keyword_hits(words: list[WordTok], t0: float, t1: float, keywords: tuple[str, ...]) -> int:
    """Count keyword matches in the window. Single-token keywords match the word; multi-token
    keywords match against the joined text of the window."""
    in_window = [w for w in words if w.start >= t0 and w.end <= t1]
    if not in_window:
        return 0
    joined = " " + " ".join(_normalize(w.text) for w in in_window) + " "
    hits = 0
    for kw in keywords:
        kw_norm = _normalize(kw)
        # use word-ish boundaries to avoid matching inside other words
        if " " in kw_norm:
            if f" {kw_norm} " in joined:
                hits += 1
        else:
            # single token: needs to be surrounded by space in joined string
            if f" {kw_norm} " in joined:
                hits += 1
    return hits


def _zscore(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    mean = float(values.mean())
    std = float(values.std())
    if std < 1e-9:
        return np.zeros_like(values)
    return (values - mean) / std


def _make_title(words: list[WordTok], t0: float, t1: float, max_chars: int = 60) -> str:
    in_window = [w for w in words if w.start >= t0 and w.end <= t1]
    if not in_window:
        return f"Clip @ {t0:.0f}s"
    text = " ".join(w.text for w in in_window).strip()
    text = re.sub(r"\s+", " ", text)
    if len(text) > max_chars:
        text = text[: max_chars - 1].rstrip() + "\u2026"
    return text or f"Clip @ {t0:.0f}s"


def _snap_to_sentence(
    words: list[WordTok],
    t0: float,
    t1: float,
    duration: float,
    min_dur: float,
    max_dur: float,
) -> tuple[float, float]:
    """Snap start/end to the nearest word boundary so we don't cut mid-word.

    Find the first word whose start is >= t0 - 1.5 and the last word whose end is <= t1 + 1.5;
    then keep within (min_dur, max_dur) bounds.
    """
    if not words:
        return max(0.0, t0), min(duration, t1)

    # find word indices
    starts = [w.start for w in words]
    ends = [w.end for w in words]

    # nearest start boundary
    i = 0
    while i < len(starts) and starts[i] < t0 - 1.5:
        i += 1
    if i >= len(starts):
        # t0 is past all words; fall back to the original t0
        new_start = max(0.0, t0)
    elif i > 0 and 0 <= (starts[i] - ends[i - 1]) < 0.4:
        # previous word ended very recently — prefer its end as the cut point
        new_start = max(0.0, ends[i - 1])
    else:
        new_start = max(0.0, starts[i])

    # nearest end boundary
    j = len(ends) - 1
    while j >= 0 and ends[j] > t1 + 1.5:
        j -= 1
    new_end = min(duration, ends[j] if j >= 0 else t1)

    # enforce duration bounds (best-effort, don't force)
    if new_end - new_start < min_dur:
        new_end = min(duration, new_start + min_dur)
    if new_end - new_start > max_dur:
        new_end = new_start + max_dur

    if new_end <= new_start:
        return max(0.0, t0), min(duration, t1)
    return new_start, new_end


def select_highlights(
    *,
    duration: float,
    words: list[WordTok],
    energy_times: np.ndarray,
    energy: np.ndarray,
    num_clips: int = 5,
    min_duration: float = 20.0,
    max_duration: float = 45.0,
    window: float = 30.0,
    stride: float = 5.0,
    keywords: tuple[str, ...] = HIGHLIGHT_KEYWORDS,
    weights: tuple[float, float, float] = (1.0, 1.2, 1.5),
) -> list[Highlight]:
    """Score sliding windows and pick top non-overlapping ones.

    weights = (energy, density, keyword)
    """
    if duration <= 0:
        return []
    window = float(min(window, duration))
    stride = float(min(stride, window))

    # Compute window scores
    starts: list[float] = []
    e_scores: list[float] = []
    d_scores: list[float] = []
    k_scores: list[float] = []

    t = 0.0
    while t + window <= duration + 1e-6:
        t0, t1 = t, t + window
        e_scores.append(_energy_at(energy_times, energy, t0, t1))
        d_scores.append(_density(words, t0, t1))
        k_scores.append(float(_keyword_hits(words, t0, t1, keywords)))
        starts.append(t0)
        t += stride

    if not starts:
        return []

    e_arr = np.asarray(e_scores, dtype=np.float64)
    d_arr = np.asarray(d_scores, dtype=np.float64)
    k_arr = np.asarray(k_scores, dtype=np.float64)

    wE, wD, wK = weights
    combined = wE * _zscore(e_arr) + wD * _zscore(d_arr) + wK * _zscore(k_arr)

    # Pick top non-overlapping windows greedily
    order = np.argsort(-combined)
    picked_intervals: list[tuple[float, float, float]] = []  # (start, end, score)
    for idx in order:
        s = starts[idx]
        e = s + window
        score = float(combined[idx])
        # non-overlap with already picked intervals (require >= 5s gap)
        overlaps = any(not (e + 5.0 <= ps or s >= pe + 5.0) for ps, pe, _ in picked_intervals)
        if overlaps:
            continue
        picked_intervals.append((s, e, score))
        if len(picked_intervals) >= num_clips:
            break

    # Order chronologically and snap to word boundaries
    picked_intervals.sort(key=lambda x: x[0])
    highlights: list[Highlight] = []
    for s, e, score in picked_intervals:
        ns, ne = _snap_to_sentence(words, s, e, duration, min_duration, max_duration)
        title = _make_title(words, ns, ne)
        highlights.append(Highlight(start=ns, end=ne, score=score, title=title))
    return highlights


def compute_energy_curve(
    audio_path,  # type: ignore[no-untyped-def]
    hop_seconds: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Load audio with librosa and return (times, rms_energy) arrays sampled every hop_seconds.

    Imported lazily so unit tests can run without librosa being installed.
    """
    import librosa  # noqa: WPS433  (lazy import)

    y, sr = librosa.load(str(audio_path), sr=16000, mono=True)
    hop_length = max(1, int(sr * hop_seconds))
    rms = librosa.feature.rms(y=y, frame_length=hop_length * 2, hop_length=hop_length)[0]
    times = np.arange(len(rms)) * (hop_length / sr)
    return times, rms.astype(np.float64)
