"""Unified Text-to-Speech service: Kokoro TTS, Piper TTS, and Browser-TTS fallback."""

from __future__ import annotations

import io
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.audio.preprocessing import encode_wav_bytes
from app.core.hardware import _has_module, get_process_rss_mb

logger = logging.getLogger(__name__)


KOKORO_VOICES: dict[str, list[str]] = {
    "en-us": ["af_heart", "af_bella", "af_nova", "af_sky", "am_adam", "am_michael", "am_onyx"],
    "en-gb": ["bf_emma", "bf_alice", "bm_fable", "bm_daniel", "bm_george"],
    "hi": ["hf_alpha", "hf_beta", "hm_omega", "hm_psi"],
    "es": ["ef_dora", "em_alex"],
    "fr": ["ff_siwis"],
}

KOKORO_LANG_CODES: dict[str, str] = {
    "en": "a",
    "en-us": "a",
    "en-gb": "b",
    "hi": "h",
    "es": "e",
    "fr": "f",
    "ja": "j",
    "zh": "z",
    "it": "i",
    "pt": "p",
}

PIPER_VOICES: dict[str, dict[str, str]] = {
    "en_US-lessac-medium": {
        "language": "en-us",
        "repo_id": "rhasspy/piper-voices",
        "onnx_path": "en/en_US/lessac/medium/en_US-lessac-medium.onnx",
        "config_path": "en/en_US/lessac/medium/en_US-lessac-medium.onnx.json",
    },
    "en_GB-alan-medium": {
        "language": "en-gb",
        "repo_id": "rhasspy/piper-voices",
        "onnx_path": "en/en_GB/alan/medium/en_GB-alan-medium.onnx",
        "config_path": "en/en_GB/alan/medium/en_GB-alan-medium.onnx.json",
    },
    "hi_IN-rohan-medium": {
        "language": "hi",
        "repo_id": "rhasspy/piper-voices",
        "onnx_path": "hi/hi_IN/rohan/medium/hi_IN-rohan-medium.onnx",
        "config_path": "hi/hi_IN/rohan/medium/hi_IN-rohan-medium.onnx.json",
    },
}


@dataclass(frozen=True)
class TTSEngineInfo:
    id: str
    display_name: str
    supports_streaming: bool
    languages: list[str]
    voices: list[str]
    sample_rate: int
    notes: str


class TTSService:
    """Lazy-loading TTS manager for Kokoro, Piper, and Browser Web Speech API."""

    def __init__(self, is_cloud_profile: bool = False) -> None:
        self.is_cloud_profile = is_cloud_profile
        self._lock = threading.Lock()
        self._kokoro_pipelines: dict[str, Any] = {}
        self._piper_voices: dict[str, Any] = {}

    def list_engines(self) -> list[dict[str, Any]]:
        has_kokoro = (not self.is_cloud_profile) and _has_module("kokoro")
        has_piper = (not self.is_cloud_profile) and (
            _has_module("piper") or shutil.which("piper") is not None
        )
        return [
            {
                "id": "kokoro",
                "display_name": "Kokoro-82M TTS",
                "available": has_kokoro,
                "supports_streaming": True,
                "languages": ["en-us", "en-gb", "hi", "es", "fr"],
                "voices": [v for vs in KOKORO_VOICES.values() for v in vs],
                "sample_rate": 24000,
                "notes": "82M-parameter neural TTS (hexgrad/Kokoro-82M) supporting English & Hindi.",
            },
            {
                "id": "piper",
                "display_name": "Piper ONNX TTS",
                "available": has_piper,
                "supports_streaming": True,
                "languages": ["en-us", "en-gb", "hi"],
                "voices": list(PIPER_VOICES.keys()),
                "sample_rate": 22050,
                "notes": "Fast local ONNX VITS neural TTS for CPU edge deployment.",
            },
            {
                "id": "browser",
                "display_name": "Browser Web Speech TTS",
                "available": True,
                "supports_streaming": False,
                "languages": ["en-us", "en-gb", "hi-in"],
                "voices": ["browser-default"],
                "sample_rate": 0,
                "notes": "Client-side Web Speech API synthesis for Profile A 512 MB cloud deployments.",
            },
        ]

    def _get_kokoro_pipeline(self, lang_code: str) -> Any:
        if lang_code in self._kokoro_pipelines:
            return self._kokoro_pipelines[lang_code]
        with self._lock:
            if lang_code in self._kokoro_pipelines:
                return self._kokoro_pipelines[lang_code]
            from kokoro import KPipeline

            pipeline = KPipeline(lang_code=lang_code)
            self._kokoro_pipelines[lang_code] = pipeline
            return pipeline

    def _resolve_piper_model_files(self, voice: str) -> tuple[str, str]:
        meta = PIPER_VOICES.get(voice, PIPER_VOICES["en_US-lessac-medium"])
        from huggingface_hub import hf_hub_download

        onnx_file = hf_hub_download(repo_id=meta["repo_id"], filename=meta["onnx_path"], revision="main")
        cfg_file = hf_hub_download(repo_id=meta["repo_id"], filename=meta["config_path"], revision="main")
        return onnx_file, cfg_file

    def _get_piper_voice(self, voice: str) -> Any:
        if voice in self._piper_voices:
            return self._piper_voices[voice]
        with self._lock:
            if voice in self._piper_voices:
                return self._piper_voices[voice]
            from piper import PiperVoice

            onnx_file, cfg_file = self._resolve_piper_model_files(voice)
            pv = PiperVoice.load(onnx_file, config_path=cfg_file)
            self._piper_voices[voice] = pv
            return pv

    def synthesize_stream(
        self,
        text: str,
        *,
        engine: str = "kokoro",
        voice: str = "af_heart",
        language: str = "en-us",
        speed: float = 1.0,
    ) -> Iterator[tuple[np.ndarray, int]]:
        """Yield (float32_audio_chunk, sample_rate) tuples for streaming playback."""
        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("Input text for TTS must not be empty.")
        speed = float(np.clip(speed, 0.5, 2.0))

        if engine == "browser":
            raise RuntimeError("Browser TTS runs client-side; use synthesize() to receive synthesis metadata.")
        if self.is_cloud_profile:
            raise RuntimeError(
                f"Server-side TTS engine '{engine}' is disabled in Profile A cloud mode. Use 'browser' engine."
            )

        if engine == "kokoro":
            lang_key = language.lower()
            lang_code = KOKORO_LANG_CODES.get(lang_key, "a")
            if lang_key.startswith("hi") and not voice.startswith("h"):
                voice = "hf_alpha"
            pipeline = self._get_kokoro_pipeline(lang_code)
            for _, _, audio in pipeline(cleaned_text, voice=voice, speed=speed):
                if audio is not None and len(audio) > 0:
                    yield np.asarray(audio, dtype=np.float32), 24000
            return

        if engine == "piper":
            if _has_module("piper") or _has_module("piper_tts"):
                pv = self._get_piper_voice(voice)
                try:
                    from piper_tts.config import SynthesisConfig

                    syn_cfg = SynthesisConfig(length_scale=1.0 / speed)
                    for chunk in pv.synthesize(cleaned_text, syn_config=syn_cfg):
                        arr = np.asarray(chunk.audio_float_array, dtype=np.float32)
                        if arr.size > 0:
                            yield arr, int(chunk.sample_rate)
                    return
                except Exception:
                    buf = io.BytesIO()
                    with wave.open(buf, "wb") as wf:
                        pv.synthesize_wav(cleaned_text, wf, set_wav_format=True)
                    buf.seek(0)
                    with wave.open(buf, "rb") as wf:
                        sr = wf.getframerate()
                        pcm = wf.readframes(wf.getnframes())
                    arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                    chunk_size = max(1024, sr // 4)
                    for i in range(0, arr.size, chunk_size):
                        yield arr[i : i + chunk_size], sr
                    return

            piper_bin = shutil.which("piper")
            if piper_bin:
                onnx_file, _ = self._resolve_piper_model_files(voice)
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    out_path = tmp.name
                try:
                    proc = subprocess.run(
                        [
                            piper_bin,
                            "--model",
                            onnx_file,
                            "--length_scale",
                            f"{1.0 / speed:.3f}",
                            "--output_file",
                            out_path,
                        ],
                        input=cleaned_text.encode("utf-8"),
                        capture_output=True,
                        check=True,
                    )
                    _ = proc
                    with wave.open(out_path, "rb") as wf:
                        sr = wf.getframerate()
                        pcm = wf.readframes(wf.getnframes())
                    arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
                    yield arr, sr
                    return
                finally:
                    try:
                        os.remove(out_path)
                    except OSError:
                        pass
            raise RuntimeError("Piper TTS is not installed on this system.")

        raise ValueError(f"Unknown TTS engine '{engine}'.")

    def synthesize(
        self,
        text: str,
        *,
        engine: str = "kokoro",
        voice: str = "af_heart",
        language: str = "en-us",
        speed: float = 1.0,
    ) -> dict[str, Any]:
        """Synthesize text to WAV bytes (or browser-TTS instruction payload) with latency telemetry."""
        cleaned_text = text.strip()
        if not cleaned_text:
            raise ValueError("Input text for TTS must not be empty.")
        speed = float(np.clip(speed, 0.5, 2.0))

        if engine == "browser":
            return {
                "engine": "browser",
                "mode": "client_web_speech_api",
                "text": cleaned_text,
                "voice": voice,
                "language": language,
                "speed": speed,
                "audio_wav_bytes": None,
                "sample_rate": 0,
                "audio_duration_s": 0.0,
                "inference_latency_ms": 0.0,
                "first_chunk_latency_ms": 0.0,
                "real_time_factor": 0.0,
                "memory_rss_mb": get_process_rss_mb(),
            }

        t0 = time.perf_counter()
        first_chunk_ms: float | None = None
        chunks: list[np.ndarray] = []
        sample_rate = 24000

        for chunk, sr in self.synthesize_stream(
            cleaned_text,
            engine=engine,
            voice=voice,
            language=language,
            speed=speed,
        ):
            if first_chunk_ms is None:
                first_chunk_ms = (time.perf_counter() - t0) * 1000.0
            sample_rate = sr
            chunks.append(chunk)

        total_ms = (time.perf_counter() - t0) * 1000.0
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        duration_s = float(audio.size / float(sample_rate)) if sample_rate > 0 else 0.0
        rtf = (total_ms / 1000.0) / duration_s if duration_s > 0 else 0.0
        wav_bytes = encode_wav_bytes(audio, sample_rate=sample_rate)

        return {
            "engine": engine,
            "mode": "server_neural_tts",
            "text": cleaned_text,
            "voice": voice,
            "language": language,
            "speed": speed,
            "audio_wav_bytes": wav_bytes,
            "sample_rate": sample_rate,
            "audio_duration_s": round(duration_s, 3),
            "inference_latency_ms": round(total_ms, 2),
            "first_chunk_latency_ms": round(first_chunk_ms or total_ms, 2),
            "real_time_factor": round(rtf, 4),
            "memory_rss_mb": get_process_rss_mb(),
        }
