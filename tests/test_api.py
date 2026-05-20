"""Smoke tests for the FastAPI app (no real video processing)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_index_serves_html():
    r = client.get("/")
    assert r.status_code == 200
    assert "YouTube Auto-Clipper" in r.text


def test_invalid_url_rejected():
    r = client.post("/api/jobs", json={"url": "https://example.com/not-youtube"})
    assert r.status_code == 400


def test_get_unknown_job_returns_404():
    r = client.get("/api/jobs/does-not-exist")
    assert r.status_code == 404


def test_config_endpoint():
    r = client.get("/api/config")
    assert r.status_code == 200
    body = r.json()
    assert "whisper_model" in body
    assert "default_num_clips" in body
