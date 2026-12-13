"""Acoustic feature extraction (MFCC, Mel Spectrogram, ZCR, RMS, Spectral Centroid, VAD durations)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.fft import dct
from scipy.signal import stft

from app.audio.vad import SileroVADService

FEATURE_NAMES: list[str] = (
    [f"mfcc_mean_{i}" for i in range(13)]
    + [f"mfcc_std_{i}" for i in range(13)]
    + [
        "mel_energy_mean",
        "mel_energy_std",
        "zcr_mean",
        "zcr_std",
        "rms_mean",
        "rms_std",
        "spectral_centroid_mean",
        "spectral_centroid_std",
        "speech_duration_s",
        "silence_duration_s",
        "speech_ratio",
    ]
)


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 40) -> np.ndarray:
    low_mel = _hz_to_mel(np.array([0.0]))[0]
    high_mel = _hz_to_mel(np.array([sr / 2.0]))[0]
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
        if f_center > f_left:
            for k in range(f_left, f_center):
                fbank[m - 1, k] = (k - f_left) / float(f_center - f_left)
        if f_right > f_center:
            for k in range(f_center, f_right):
                fbank[m - 1, k] = (f_right - k) / float(f_right - f_center)
    return fbank


def compute_frame_features(
    audio: np.ndarray,
    sr: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    n_mels: int = 40,
    n_mfcc: int = 13,
) -> dict[str, np.ndarray]:
    """Extract frame-level MFCC, log-Mel spectrogram, ZCR, RMS, and Spectral Centroid."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size < n_fft:
        arr = np.pad(arr, (0, n_fft - arr.size))

    _, _, Zxx = stft(arr, fs=sr, nperseg=n_fft, noverlap=n_fft - hop_length, boundary=None, padded=False)
    mag = np.abs(Zxx) + 1e-8  # [freq_bins, frames]
    power = mag**2

    fbank = _mel_filterbank(sr, n_fft, n_mels=n_mels)
    mel_spec = np.dot(fbank, power)
    log_mel = np.log(np.maximum(mel_spec, 1e-8))  # [n_mels, T]
    mfcc = dct(log_mel, type=2, axis=0, norm="ortho")[:n_mfcc, :]  # [n_mfcc, T]

    freqs = np.linspace(0.0, sr / 2.0, mag.shape[0], dtype=np.float32)[:, None]
    mag_sum = np.sum(mag, axis=0, keepdims=True) + 1e-8
    spectral_centroid = np.sum(freqs * mag, axis=0) / mag_sum[0]

    # Time-domain framed ZCR & RMS aligned to STFT frames
    n_frames = mag.shape[1]
    zcr_frames = np.zeros(n_frames, dtype=np.float32)
    rms_frames = np.zeros(n_frames, dtype=np.float32)
    for t in range(n_frames):
        start = t * hop_length
        end = min(arr.size, start + n_fft)
        seg = arr[start:end]
        if seg.size > 1:
            signs = np.signbit(seg)
            zcr_frames[t] = float(np.mean(signs[1:] != signs[:-1]))
        rms_frames[t] = float(np.sqrt(np.mean(seg * seg))) if seg.size > 0 else 0.0

    return {
        "mfcc": mfcc.astype(np.float32),
        "log_mel": log_mel.astype(np.float32),
        "zcr": zcr_frames,
        "rms": rms_frames,
        "spectral_centroid": spectral_centroid.astype(np.float32),
    }


def extract_sequence_matrix(audio: np.ndarray, sr: int = 16000, max_frames: int = 100) -> np.ndarray:
    """Build fixed-shape (max_frames, 16) sequence matrix [13 MFCC + ZCR + RMS + Centroid] for LSTM."""
    feats = compute_frame_features(audio, sr=sr)
    centroid_norm = feats["spectral_centroid"] / float(max(sr / 2.0, 1.0))
    seq = np.vstack(
        [
            feats["mfcc"],
            feats["zcr"][None, :],
            feats["rms"][None, :],
            centroid_norm[None, :],
        ]
    ).T  # [T, 16]

    if seq.shape[0] >= max_frames:
        return seq[:max_frames].astype(np.float32)
    pad = np.zeros((max_frames - seq.shape[0], seq.shape[1]), dtype=np.float32)
    return np.vstack([seq, pad]).astype(np.float32)


def extract_utterance_features(
    audio: np.ndarray,
    sr: int = 16000,
    vad: SileroVADService | None = None,
) -> dict[str, Any]:
    """Compute tabular feature vector + dictionary for ML classifiers and UI visualization."""
    feats = compute_frame_features(audio, sr=sr)
    vad_service = vad or SileroVADService(allow_hub_download=False)
    vad_info = vad_service.detect_segments(audio, sample_rate=sr)

    mfcc_mean = np.mean(feats["mfcc"], axis=1)
    mfcc_std = np.std(feats["mfcc"], axis=1)

    feature_dict: dict[str, float] = {}
    for i in range(13):
        feature_dict[f"mfcc_mean_{i}"] = float(mfcc_mean[i])
    for i in range(13):
        feature_dict[f"mfcc_std_{i}"] = float(mfcc_std[i])

    feature_dict["mel_energy_mean"] = float(np.mean(feats["log_mel"]))
    feature_dict["mel_energy_std"] = float(np.std(feats["log_mel"]))
    feature_dict["zcr_mean"] = float(np.mean(feats["zcr"]))
    feature_dict["zcr_std"] = float(np.std(feats["zcr"]))
    feature_dict["rms_mean"] = float(np.mean(feats["rms"]))
    feature_dict["rms_std"] = float(np.std(feats["rms"]))
    feature_dict["spectral_centroid_mean"] = float(np.mean(feats["spectral_centroid"]))
    feature_dict["spectral_centroid_std"] = float(np.std(feats["spectral_centroid"]))
    feature_dict["speech_duration_s"] = float(vad_info["speech_duration_s"])
    feature_dict["silence_duration_s"] = float(vad_info["silence_duration_s"])
    feature_dict["speech_ratio"] = float(vad_info["speech_ratio"])

    vector = np.array([feature_dict[name] for name in FEATURE_NAMES], dtype=np.float32)
    return {
        "feature_names": FEATURE_NAMES,
        "feature_dict": feature_dict,
        "vector": vector,
        "mel_spectrogram_preview": feats["log_mel"][:, :64].tolist(),
        "mfcc_preview": feats["mfcc"][:, :64].tolist(),
        "vad": vad_info,
    }
