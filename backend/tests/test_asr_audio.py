"""Unit tests for audio preprocessing, VAD, feature extraction, and ASR metrics."""

from __future__ import annotations

import numpy as np
from app.asr.metrics import compute_wer_cer, normalize_transcript
from app.audio.features import FEATURE_NAMES, extract_sequence_matrix, extract_utterance_features
from app.audio.preprocessing import (
    compute_audio_stats,
    encode_wav_bytes,
    load_audio_bytes,
    preprocess_audio,
    reduce_noise,
)
from app.audio.vad import SileroVADService


def _make_speech_like_signal(duration_s: float = 1.5, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    env = np.zeros_like(t)
    env[(t >= 0.25) & (t <= 1.15)] = 1.0
    tone = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.12 * np.sin(2 * np.pi * 440 * t)
    rng = np.random.default_rng(42)
    noise = 0.005 * rng.standard_normal(t.size).astype(np.float32)
    return (env * tone + noise).astype(np.float32)


def test_wav_encode_decode_roundtrip() -> None:
    sig = _make_speech_like_signal(1.0)
    wav_bytes = encode_wav_bytes(sig, sample_rate=16000)
    decoded, sr = load_audio_bytes(wav_bytes, target_sr=16000)
    assert sr == 16000
    assert abs(decoded.size - sig.size) <= 2
    assert np.max(np.abs(decoded)) > 0.1


def test_preprocess_and_denoise() -> None:
    sig = _make_speech_like_signal(1.2)
    cleaned, meta = preprocess_audio(sig, 16000, apply_highpass=True, apply_denoise=True, normalize=True)
    assert cleaned.shape == sig.shape
    assert meta["normalized"] is True
    assert meta["denoise_method"] in {"noisereduce", "spectral_gate_scipy"}
    denoised, method = reduce_noise(sig, 16000)
    assert denoised.shape == sig.shape
    assert method in {"noisereduce", "spectral_gate_scipy"}
    stats = compute_audio_stats(cleaned, 16000)
    assert stats.duration_s > 1.0


def test_vad_and_feature_extraction() -> None:
    sig = _make_speech_like_signal(1.5)
    vad = SileroVADService(allow_hub_download=False)
    vad_res = vad.detect_segments(sig, sample_rate=16000)
    assert vad_res["speech_duration_s"] > 0.4
    assert vad_res["silence_duration_s"] > 0.1

    feats = extract_utterance_features(sig, sr=16000, vad=vad)
    assert len(feats["vector"]) == len(FEATURE_NAMES)
    assert np.all(np.isfinite(feats["vector"]))

    seq = extract_sequence_matrix(sig, sr=16000, max_frames=80)
    assert seq.shape == (80, 16)


def test_wer_cer_metrics() -> None:
    assert normalize_transcript("Hello, World!") == "hello world"
    exact = compute_wer_cer("Hello world!", "hello world")
    assert exact["wer"] == 0.0
    assert exact["cer"] == 0.0

    partial = compute_wer_cer("the quick brown fox", "the quick fox")
    assert 0.2 <= partial["wer"] <= 0.3
    assert partial["cer"] > 0.0
