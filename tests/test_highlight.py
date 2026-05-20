"""Unit tests for highlight selection (no audio/whisper needed)."""

from __future__ import annotations

import numpy as np

from app.highlight import HIGHLIGHT_KEYWORDS, WordTok, select_highlights


def _make_words(text_at_times: list[tuple[float, str]]) -> list[WordTok]:
    """Construct WordTok list from (start_time, text) pairs. Each word lasts 0.4s."""
    out: list[WordTok] = []
    for t, text in text_at_times:
        for i, tok in enumerate(text.split()):
            start = t + i * 0.4
            out.append(WordTok(start=start, end=start + 0.35, text=tok))
    return out


def test_returns_empty_when_duration_zero():
    res = select_highlights(
        duration=0,
        words=[],
        energy_times=np.array([]),
        energy=np.array([]),
    )
    assert res == []


def test_picks_top_n_non_overlapping_windows():
    # Create 5 minutes of fake content. Two clear "peaks": 60-90s and 180-210s.
    duration = 300.0
    times = np.arange(0, duration, 0.5)
    energy = np.full_like(times, 0.05, dtype=np.float64)
    peak1 = (times >= 60) & (times < 90)
    peak2 = (times >= 180) & (times < 210)
    energy[peak1] = 0.9
    energy[peak2] = 0.8

    # speech around the peaks
    words = _make_words(
        [
            (60.0, "wow look at this amazing trick"),
            (75.0, "this is the best part actually"),
            (180.0, "luar biasa lihat ini ternyata begini"),
        ]
    )

    out = select_highlights(
        duration=duration,
        words=words,
        energy_times=times,
        energy=energy,
        num_clips=3,
        min_duration=20,
        max_duration=45,
    )

    assert 1 <= len(out) <= 3
    # Both peaks should be represented somewhere in the picked intervals
    covered = [(h.start, h.end) for h in out]

    def overlaps(p_start, p_end):
        return any(not (e <= p_start or s >= p_end) for s, e in covered)

    assert overlaps(60, 90)
    assert overlaps(180, 210)


def test_no_overlap_between_picks():
    duration = 120.0
    times = np.arange(0, duration, 0.5)
    energy = np.linspace(0.1, 1.0, len(times))  # monotonic — top scores cluster at end
    words = _make_words([(0.0, "hello world test " * 50)])

    out = select_highlights(
        duration=duration,
        words=words,
        energy_times=times,
        energy=energy,
        num_clips=3,
        min_duration=20,
        max_duration=45,
        window=30.0,
        stride=5.0,
    )
    for i, a in enumerate(out):
        for b in out[i + 1 :]:
            # require non-overlap (with snap they could touch)
            assert a.end <= b.start or b.end <= a.start


def test_titles_are_built_from_transcript():
    duration = 90.0
    times = np.arange(0, duration, 0.5)
    energy = np.full_like(times, 0.1, dtype=np.float64)
    energy[(times >= 30) & (times < 60)] = 0.9

    words = _make_words([(30.0, "the secret to focus is to remove distractions completely")])
    out = select_highlights(
        duration=duration,
        words=words,
        energy_times=times,
        energy=energy,
        num_clips=1,
        min_duration=20,
        max_duration=45,
    )
    assert len(out) == 1
    title = out[0].title.lower()
    assert "secret" in title or "focus" in title or "distractions" in title


def test_keywords_boost_score_for_matching_window():
    # Two windows have identical energy/density, only one has a keyword.
    duration = 120.0
    times = np.arange(0, duration, 0.5)
    energy = np.full_like(times, 0.5, dtype=np.float64)

    # Window A (10-40s): plain content; Window B (60-90s): contains "wow" multiple times.
    words = _make_words(
        [
            (10.0, "this is normal content with regular words and stuff and things and other"),
            (60.0, "wow this is wow incredible wow amazing wow great wow content wow yes wow ok"),
        ]
    )

    out = select_highlights(
        duration=duration,
        words=words,
        energy_times=times,
        energy=energy,
        num_clips=1,
        min_duration=20,
        max_duration=45,
        window=30.0,
        stride=10.0,
    )
    assert len(out) == 1
    # the picked highlight should cover the keyword-rich region
    h = out[0]
    assert h.start < 90 and h.end > 60


def test_keyword_list_contains_indonesian_terms():
    assert "luar biasa" in HIGHLIGHT_KEYWORDS
    assert "ternyata" in HIGHLIGHT_KEYWORDS
