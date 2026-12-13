"""Voice Activity Detection using Silero VAD (when available) + energy fallback."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SpeechSegment:
    start_s: float
    end_s: float
    confidence: float

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "duration_s": round(self.duration_s, 3),
            "confidence": round(self.confidence, 3),
        }


class SileroVADService:
    """Lazy-loaded Silero VAD detector with deterministic energy fallback."""

    def __init__(self, allow_hub_download: bool = True) -> None:
        self._lock = threading.Lock()
        self._model: Any = None
        self._get_speech_timestamps: Any = None
        self._backend: str = "uninitialized"
        self._allow_hub_download = allow_hub_download

    def _ensure_loaded(self) -> str:
        if self._backend != "uninitialized":
            return self._backend
        with self._lock:
            if self._backend != "uninitialized":
                return self._backend
            try:
                import silero_vad

                self._model = silero_vad.load_silero_vad(onnx=True)
                self._get_speech_timestamps = silero_vad.get_speech_timestamps
                self._backend = "silero_vad_onnx"
                return self._backend
            except Exception as exc:
                logger.debug("silero_vad package unavailable: %s", exc)

            if self._allow_hub_download:
                try:
                    import torch

                    model, utils = torch.hub.load(
                        repo_or_dir="snakers4/silero-vad",
                        model="silero_vad",
                        force_reload=False,
                        onnx=False,
                        trust_repo=True,
                    )
                    self._model = model
                    self._get_speech_timestamps = utils[0]
                    self._backend = "silero_vad_torch_hub"
                    return self._backend
                except Exception as exc:
                    logger.warning("Silero VAD torch.hub load failed, using energy VAD fallback: %s", exc)

            self._backend = "energy_zcr_fallback"
            return self._backend

    @property
    def backend_name(self) -> str:
        return self._ensure_loaded()

    def detect_segments(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        threshold: float = 0.5,
        min_speech_ms: int = 200,
        min_silence_ms: int = 120,
    ) -> dict[str, Any]:
        """Detect speech segments and summarize speech vs silence durations."""
        t0 = time.perf_counter()
        arr = np.asarray(audio, dtype=np.float32)
        total_duration_s = arr.size / float(sample_rate) if sample_rate > 0 else 0.0
        if arr.size == 0:
            return {
                "backend": "none",
                "segments": [],
                "speech_duration_s": 0.0,
                "silence_duration_s": 0.0,
                "speech_ratio": 0.0,
                "inference_ms": 0.0,
            }

        backend = self._ensure_loaded()
        segments: list[SpeechSegment] = []

        if backend.startswith("silero_vad"):
            import torch

            tensor = torch.from_numpy(arr)
            raw_ts = self._get_speech_timestamps(
                tensor,
                self._model,
                sampling_rate=sample_rate,
                threshold=threshold,
                min_speech_duration_ms=min_speech_ms,
                min_silence_duration_ms=min_silence_ms,
                return_seconds=True,
            )
            for item in raw_ts:
                segments.append(
                    SpeechSegment(
                        start_s=float(item["start"]),
                        end_s=float(item["end"]),
                        confidence=float(threshold),
                    )
                )
        else:
            segments = _energy_vad_segments(
                arr,
                sample_rate=sample_rate,
                threshold=threshold,
                min_speech_ms=min_speech_ms,
                min_silence_ms=min_silence_ms,
            )

        speech_duration = sum(s.duration_s for s in segments)
        silence_duration = max(0.0, total_duration_s - speech_duration)
        speech_ratio = speech_duration / total_duration_s if total_duration_s > 0 else 0.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "backend": backend,
            "segments": [s.to_dict() for s in segments],
            "speech_duration_s": round(speech_duration, 4),
            "silence_duration_s": round(silence_duration, 4),
            "speech_ratio": round(speech_ratio, 4),
            "inference_ms": round(elapsed_ms, 2),
        }

    def speech_probability_frame(self, frame: np.ndarray, sample_rate: int = 16000) -> float:
        """Compute speech probability [0, 1] for a single audio frame (e.g. 512 samples)."""
        arr = np.asarray(frame, dtype=np.float32)
        if arr.size == 0:
            return 0.0
        backend = self._ensure_loaded()
        if backend.startswith("silero_vad") and arr.size in (256, 512, 1024, 1536):
            import torch

            with torch.no_grad():
                prob = self._model(torch.from_numpy(arr), sample_rate).item()
            return float(prob)
        rms = float(np.sqrt(np.mean(arr * arr)))
        # Smooth logistic mapping centered around 0.02 RMS
        return float(1.0 / (1.0 + np.exp(-(rms - 0.02) * 140.0)))


def _energy_vad_segments(
    audio: np.ndarray,
    sample_rate: int = 16000,
    threshold: float = 0.5,
    min_speech_ms: int = 200,
    min_silence_ms: int = 120,
) -> list[SpeechSegment]:
    """Adaptive RMS + ZCR energy VAD used when Silero weights are disabled (e.g. Profile A cloud)."""
    frame_len = max(1, int(0.02 * sample_rate))  # 20ms
    num_frames = audio.size // frame_len
    if num_frames == 0:
        return []

    frames = audio[: num_frames * frame_len].reshape(num_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    noise_floor = float(np.percentile(rms, 15))
    peak_rms = float(np.percentile(rms, 95))
    # Adaptive threshold scaled by user sensitivity threshold
    dyn_thresh = max(0.008, noise_floor + (peak_rms - noise_floor) * (0.12 * threshold + 0.05))
    active = rms >= dyn_thresh

    min_silence_frames = max(1, min_silence_ms // 20)
    min_speech_frames = max(1, min_speech_ms // 20)

    segments: list[SpeechSegment] = []
    in_speech = False
    start_idx = 0
    silence_run = 0

    for i, flag in enumerate(active):
        if flag:
            if not in_speech:
                in_speech = True
                start_idx = i
            silence_run = 0
        else:
            if in_speech:
                silence_run += 1
                if silence_run >= min_silence_frames:
                    end_idx = i - silence_run + 1
                    if end_idx - start_idx >= min_speech_frames:
                        conf = float(np.clip(np.mean(rms[start_idx:end_idx]) / (dyn_thresh * 2.0), 0.5, 0.99))
                        segments.append(
                            SpeechSegment(
                                start_s=start_idx * 0.02,
                                end_s=end_idx * 0.02,
                                confidence=conf,
                            )
                        )
                    in_speech = False
                    silence_run = 0

    if in_speech and (num_frames - start_idx) >= min_speech_frames:
        conf = float(np.clip(np.mean(rms[start_idx:]) / (dyn_thresh * 2.0), 0.5, 0.99))
        segments.append(
            SpeechSegment(
                start_s=start_idx * 0.02,
                end_s=num_frames * 0.02,
                confidence=conf,
            )
        )

    return segments
