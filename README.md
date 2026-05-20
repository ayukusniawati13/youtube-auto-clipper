# YouTube Auto-Clipper

Paste a YouTube link → get AI-detected highlight clips. No external LLM API required — runs Whisper locally and scores highlights with audio energy, speech density, and keyword matching (multilingual including Indonesian).

## How it works

1. **Download** — `yt-dlp` fetches the video.
2. **Transcribe** — `faster-whisper` produces word-level timestamps locally on CPU.
3. **Score** — sliding 30s windows are scored by a weighted combination of:
   - Audio energy peaks (librosa RMS)
   - Speech density (words per second from the transcript)
   - Keyword hits (multilingual highlight words like "wow", "amazing", "luar biasa", "ternyata", "the best", ...)
4. **Clip** — top non-overlapping windows are cut with `ffmpeg`, snapped to sentence boundaries.

The user just pastes the link. Everything else — download, transcribe, score, cut — happens automatically.

## Requirements

- Python 3.11+
- `ffmpeg` on PATH
- ~2 GB RAM for the default `base` Whisper model

## Local development

```bash
# install deps (uv recommended)
uv sync

# or pip
pip install -e ".[dev]"

# run the server
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000, paste a YouTube link, click **Generate clips**.

## Configuration

Env vars (all optional):

| Var | Default | Description |
| --- | --- | --- |
| `WHISPER_MODEL` | `base` | Whisper model size: `tiny`, `base`, `small`, `medium`, `large-v3` |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` |
| `WHISPER_COMPUTE_TYPE` | `int8` | `int8`, `float16`, `float32` |
| `MAX_VIDEO_DURATION_S` | `1800` | Reject videos longer than this (default 30 min) |
| `CLIP_DIR` | `/tmp/yt-clipper` | Where downloaded videos & generated clips live |
| `DEFAULT_NUM_CLIPS` | `5` | Default number of clips to produce |
| `YT_COOKIES_FILE` | _(unset)_ | Path to a Netscape-format cookies.txt for yt-dlp. Required for videos that YouTube now requires sign-in to access (some trailers, age-restricted, etc.). Export from your browser via an extension like "Get cookies.txt LOCALLY". |

## API

- `POST /api/jobs` — body `{url, num_clips?, min_duration?, max_duration?}` → `{job_id}`
- `GET /api/jobs/{job_id}` → status, progress, list of clips
- `GET /api/jobs/{job_id}/clips/{clip_id}` → stream MP4

## Limits

- Single-instance, single-job-at-a-time (Whisper is RAM-bound).
- Videos longer than `MAX_VIDEO_DURATION_S` are rejected.
- Age-restricted / login-walled videos are not supported (no cookies).

## License

MIT
