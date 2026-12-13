"""Integration tests for FastAPI endpoints, privacy constraints, and dual-engine duplex logic."""

from __future__ import annotations

import numpy as np
from app.audio.preprocessing import encode_wav_bytes, float32_to_pcm16
from app.duplex.barge_in import RetainedAudio, TurnTakingAndBargeInDetector, count_interruption_words
from app.duplex.engine_b_moshi import (
    MOSHI_FRAME_SAMPLES,
    decode_moshi_frame,
    encode_moshi_audio_frame,
)
from app.main import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_health_and_capabilities() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["persist_audio"] is False

    cap = client.get("/api/system/capabilities")
    assert cap.status_code == 200
    body = cap.json()
    assert "hardware" in body
    assert "models" in body
    assert body["models"]["browser_tts"] is True


def test_audio_analyze_endpoint() -> None:
    t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
    sig = 0.2 * np.sin(2 * np.pi * 300 * t)
    wav = encode_wav_bytes(sig, sample_rate=16000)
    resp = client.post(
        "/api/audio/analyze",
        files={"file": ("test.wav", wav, "audio/wav")},
        data={"denoise": "true"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["sample_rate"] == 16000
    assert "mfcc_mean_0" in body["feature_dict"]
    assert len(body["waveform_preview"]) > 0


def test_audio_upload_rejects_bad_extension() -> None:
    resp = client.post(
        "/api/audio/analyze",
        files={"file": ("malware.exe", b"1234", "application/octet-stream")},
    )
    assert resp.status_code == 415


def test_tts_browser_fallback_and_duplex_turn() -> None:
    tts_resp = client.post(
        "/api/tts/synthesize",
        json={"text": "Testing VoxAI voice synthesis.", "engine": "browser", "speed": 1.1},
    )
    assert tts_resp.status_code == 200
    assert tts_resp.json()["mode"] == "client_web_speech_api"

    turn_resp = client.post(
        "/api/duplex/turn",
        json={"session_id": "test_sess", "user_text": "Hello VoxAI, explain Moshi", "tts_engine": "browser"},
    )
    assert turn_resp.status_code == 200
    tbody = turn_resp.json()
    assert tbody["engine"] == "engine_a_modular"
    assert "Moshi" in tbody["assistant_text"] or "Engine A" in tbody["assistant_text"]
    assert tbody["latencies_ms"]["total_e2e"] >= 0.0


def test_barge_in_false_interruption_recovery() -> None:
    assert count_interruption_words("stop talking now") == 3
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    speech = 0.3 * np.sin(2 * np.pi * 240 * t)
    retained = RetainedAudio(item_id="item_1")
    retained.append(float32_to_pcm16(speech))
    retained.mark_cut(sr // 2)
    resumed = retained.resume_slice(sample_rate=sr)
    assert len(resumed) > 0

    detector = TurnTakingAndBargeInDetector(barge_in_min_speech_ms=100)
    eval_out = detector.evaluate_chunk(speech, sample_rate=sr, assistant_speaking=True)
    assert eval_out["barge_in_triggered"] is True


def test_moshi_engine_b_status_and_protocol() -> None:
    resp = client.get("/api/duplex/moshi/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["engine"] == "engine_b_native_moshi"
    assert data["frame_size_samples"] == MOSHI_FRAME_SAMPLES

    frame = encode_moshi_audio_frame(b"\x01\x02\x03")
    decoded = decode_moshi_frame(frame)
    assert decoded["kind"] == "audio_opus"
    assert decoded["data"] == b"\x01\x02\x03"

    probe = client.post("/api/duplex/moshi/probe")
    assert probe.status_code == 200
    assert probe.json()["decoded_kind"] == "audio_opus"
