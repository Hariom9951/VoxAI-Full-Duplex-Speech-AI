"""Tests for production CORS, WebSocket origin/connection limits, rate limiting, audio validation, and cloud profile guards."""

from __future__ import annotations

import pytest
from app.core.config import Settings
from app.core.privacy import validate_audio_duration
from app.core.security import (
    SlidingWindowRateLimiter,
    WebSocketConnectionManager,
    validate_audio_magic_bytes,
)
from app.main import create_app
from fastapi import HTTPException
from fastapi.testclient import TestClient


def test_production_cors_rejects_wildcard_and_allows_vercel_origin() -> None:
    prod_settings = Settings(
        VOXAI_PROFILE="cloud",
        VOXAI_ENV="production",
        VOXAI_CORS_ORIGINS="*,https://voxai-demo.vercel.app,http://localhost:3000",
    )
    assert "*" not in prod_settings.cors_origin_list
    assert "https://voxai-demo.vercel.app" in prod_settings.cors_origin_list
    assert prod_settings.is_origin_allowed("https://voxai-demo.vercel.app") is True
    assert prod_settings.is_origin_allowed("https://evil.example.com") is False


def test_rate_limiter_enforces_quota() -> None:
    limiter = SlidingWindowRateLimiter(window_seconds=60)
    limiter.check("client_1", max_requests=2)
    limiter.check("client_1", max_requests=2)
    with pytest.raises(HTTPException) as exc:
        limiter.check("client_1", max_requests=2)
    assert exc.value.status_code == 429


def test_websocket_connection_manager_limits() -> None:
    mgr = WebSocketConnectionManager()
    assert mgr.try_acquire("1.2.3.4", max_total=3, max_per_ip=1) == (True, "")
    ok, _ = mgr.try_acquire("1.2.3.4", max_total=3, max_per_ip=1)
    assert ok is False
    assert mgr.try_acquire("5.6.7.8", max_total=3, max_per_ip=1) == (True, "")
    mgr.release("1.2.3.4")
    assert mgr.active_count == 1


def test_audio_magic_bytes_and_duration_validation() -> None:
    assert validate_audio_magic_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ", ".wav") is True
    assert validate_audio_magic_bytes(b"not-a-wav-file", ".wav") is False
    with pytest.raises(HTTPException) as exc:
        validate_audio_duration(16000 * 150, 16000, max_duration_s=120.0)
    assert exc.value.status_code == 413


def test_cloud_profile_endpoints_and_security_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOXAI_PROFILE", "cloud")
    monkeypatch.setenv("VOXAI_ENV", "production")
    monkeypatch.setenv("VOXAI_CORS_ORIGINS", "https://voxai-ui.vercel.app")
    from app.core.config import get_settings

    get_settings.cache_clear()
    try:
        cloud_app = create_app()
        c = TestClient(cloud_app)

        health = c.get("/health")
        assert health.status_code == 200
        assert health.headers["x-content-type-options"] == "nosniff"
        assert health.headers["x-frame-options"] == "DENY"
        assert health.json()["profile"] == "cloud"

        # Disallowed origin should not receive ACAO header
        bad_cors = c.get("/health", headers={"Origin": "https://attacker.example"})
        assert "access-control-allow-origin" not in bad_cors.headers

        # Allowed Vercel origin receives ACAO header
        good_cors = c.get("/health", headers={"Origin": "https://voxai-ui.vercel.app"})
        assert good_cors.headers.get("access-control-allow-origin") == "https://voxai-ui.vercel.app"

        # Cloud mode disables live ML training and ASR/TTS server benchmarks
        assert c.post("/api/ml/train", json={"task": "speech_activity"}).status_code == 503
        assert c.post("/api/research/benchmark/asr", json={}).status_code == 503

        # Spoofed WAV header rejected cleanly
        bad_wav = c.post(
            "/api/audio/analyze",
            files={"file": ("fake.wav", b"not_actually_wav", "audio/wav")},
        )
        assert bad_wav.status_code == 400
    finally:
        get_settings.cache_clear()
