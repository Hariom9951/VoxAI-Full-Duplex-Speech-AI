"""Audio preprocessing, resampling, noise reduction, and signal statistics."""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from math import gcd
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt, istft, resample_poly, stft

TARGET_SAMPLE_RATE = 16000


@dataclass(frozen=True)
class AudioStats:
    sample_rate: int
    num_samples: int
    duration_s: float
    peak: float
    rms: float
    rms_db: float
    zcr: float
    estimated_snr_db: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_rate": self.sample_rate,
            "num_samples": self.num_samples,
            "duration_s": round(self.duration_s, 4),
            "peak": round(self.peak, 5),
            "rms": round(self.rms, 5),
            "rms_db": round(self.rms_db, 2),
            "zcr": round(self.zcr, 5),
            "estimated_snr_db": round(self.estimated_snr_db, 2),
        }


def pcm16_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert raw signed 16-bit little-endian PCM bytes to [-1.0, 1.0] float32."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    return samples / 32768.0


def float32_to_pcm16(audio: np.ndarray) -> bytes:
    """Convert float32 [-1.0, 1.0] audio array to raw signed 16-bit PCM bytes."""
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


def encode_wav_bytes(audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Encode a mono float32 waveform into in-memory WAV bytes."""
    pcm = float32_to_pcm16(audio)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def load_audio_bytes(audio_bytes: bytes, target_sr: int = TARGET_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Decode WAV/FLAC/OGG/MP3 bytes to mono float32 resampled to target_sr."""
    audio: np.ndarray
    sr: int
    try:
        import soundfile as sf

        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
        audio = np.asarray(data, dtype=np.float32)
    except Exception:
        # Lightweight stdlib WAV fallback for Profile A cloud environments
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            raw = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            raw = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raw = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if channels > 1:
            raw = raw.reshape(-1, channels)
        audio = raw

    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1).astype(np.float32)

    if sr != target_sr and audio.size > 0:
        audio = resample_audio(audio, sr, target_sr)
        sr = target_sr

    return audio.astype(np.float32, copy=False), sr


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Polyphase resampling between sample rates."""
    if orig_sr == target_sr or audio.size == 0:
        return np.asarray(audio, dtype=np.float32)
    divisor = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // divisor
    down = int(orig_sr) // divisor
    return resample_poly(audio, up, down).astype(np.float32)


def remove_dc_and_normalize(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Center DC offset and normalize peak amplitude safely."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr
    centered = arr - float(np.mean(arr))
    peak = float(np.max(np.abs(centered)))
    if peak > 1e-6:
        centered = centered * (target_peak / peak)
    return centered.astype(np.float32)


def highpass_filter(audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE, cutoff_hz: float = 70.0) -> np.ndarray:
    """Remove low-frequency rumble below cutoff_hz."""
    if audio.size < 16 or sr <= 2 * cutoff_hz:
        return np.asarray(audio, dtype=np.float32)
    nyq = 0.5 * sr
    b, a = butter(4, cutoff_hz / nyq, btype="highpass")
    return filtfilt(b, a, audio).astype(np.float32)


def reduce_noise(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    prop_decrease: float = 0.8,
) -> tuple[np.ndarray, str]:
    """Suppress stationary background noise using noisereduce or spectral gating fallback."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size < 256:
        return arr, "passthrough"

    try:
        import noisereduce as nr

        cleaned = nr.reduce_noise(y=arr, sr=sr, prop_decrease=prop_decrease, stationary=True)
        return np.asarray(cleaned, dtype=np.float32), "noisereduce"
    except Exception:
        # Pure SciPy STFT spectral gating fallback
        nperseg = min(512, arr.size)
        _, _, Zxx = stft(arr, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        mag = np.abs(Zxx)
        noise_floor = np.percentile(mag, 15, axis=1, keepdims=True)
        gain = np.clip((mag - 1.3 * noise_floor) / (mag + 1e-8), 0.15, 1.0)
        _, reconstructed = istft(Zxx * gain, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        out = reconstructed[: arr.size].astype(np.float32)
        if out.size < arr.size:
            out = np.pad(out, (0, arr.size - out.size))
        return out, "spectral_gate_scipy"


def compute_audio_stats(audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> AudioStats:
    """Compute duration, RMS, peak, zero-crossing rate, and frame-percentile SNR estimate."""
    arr = np.asarray(audio, dtype=np.float32)
    n = int(arr.size)
    if n == 0:
        return AudioStats(sr, 0, 0.0, 0.0, 0.0, -100.0, 0.0, 0.0)

    peak = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(arr * arr)))
    rms_db = float(20.0 * np.log10(max(rms, 1e-9)))
    signs = np.signbit(arr)
    zcr = float(np.mean(signs[1:] != signs[:-1])) if n > 1 else 0.0

    # Frame-based SNR proxy: 90th percentile frame RMS vs 10th percentile noise floor RMS
    win = max(1, int(0.02 * sr))
    num_frames = max(1, n // win)
    framed = arr[: num_frames * win].reshape(num_frames, win)
    frame_rms = np.sqrt(np.mean(framed * framed, axis=1)) + 1e-9
    noise_rms = float(np.percentile(frame_rms, 10))
    sig_rms = float(np.percentile(frame_rms, 90))
    snr_db = float(20.0 * np.log10(max(sig_rms / noise_rms, 1e-6)))

    return AudioStats(
        sample_rate=sr,
        num_samples=n,
        duration_s=n / float(sr),
        peak=peak,
        rms=rms,
        rms_db=rms_db,
        zcr=zcr,
        estimated_snr_db=snr_db,
    )


def preprocess_audio(
    audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
    *,
    apply_highpass: bool = True,
    apply_denoise: bool = False,
    normalize: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run standardized preprocessing pipeline and return cleaned audio + telemetry."""
    before = compute_audio_stats(audio, sr)
    processed = np.asarray(audio, dtype=np.float32)
    denoise_method = "none"

    if apply_highpass:
        processed = highpass_filter(processed, sr=sr)
    if apply_denoise:
        processed, denoise_method = reduce_noise(processed, sr=sr)
    if normalize:
        processed = remove_dc_and_normalize(processed)

    after = compute_audio_stats(processed, sr)
    return processed, {
        "denoise_method": denoise_method,
        "highpass_applied": apply_highpass,
        "normalized": normalize,
        "before": before.to_dict(),
        "after": after.to_dict(),
    }
