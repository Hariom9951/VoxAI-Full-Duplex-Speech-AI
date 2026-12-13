"""Unified lazy-loaded ASR service for Whisper Tiny, Whisper Base, Faster-Whisper, and Wav2Vec2."""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.asr.metrics import compute_wer_cer
from app.audio.preprocessing import TARGET_SAMPLE_RATE, preprocess_audio
from app.audio.vad import SileroVADService
from app.core.hardware import get_process_rss_mb

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ASRModelSpec:
    id: str
    display_name: str
    hf_repo: str
    engine: str
    supported_languages: list[str]
    supports_timestamps: bool
    supports_confidence: bool
    notes: str


ASR_MODEL_CATALOG: dict[str, ASRModelSpec] = {
    "whisper-tiny": ASRModelSpec(
        id="whisper-tiny",
        display_name="Whisper Tiny (Transformers)",
        hf_repo="openai/whisper-tiny",
        engine="transformers_whisper",
        supported_languages=["en", "hi", "auto"],
        supports_timestamps=True,
        supports_confidence=True,
        notes="39M parameter multilingual Whisper encoder-decoder.",
    ),
    "whisper-base": ASRModelSpec(
        id="whisper-base",
        display_name="Whisper Base (Transformers)",
        hf_repo="openai/whisper-base",
        engine="transformers_whisper",
        supported_languages=["en", "hi", "auto"],
        supports_timestamps=True,
        supports_confidence=True,
        notes="74M parameter multilingual Whisper encoder-decoder.",
    ),
    "faster-whisper": ASRModelSpec(
        id="faster-whisper",
        display_name="Faster-Whisper Tiny (CTranslate2)",
        hf_repo="Systran/faster-whisper-tiny",
        engine="faster_whisper",
        supported_languages=["en", "hi", "auto"],
        supports_timestamps=True,
        supports_confidence=True,
        notes="CTranslate2 INT8/FP16 optimized Whisper Tiny inference.",
    ),
    "wav2vec2": ASRModelSpec(
        id="wav2vec2",
        display_name="Wav2Vec2 Base 960h (CTC)",
        hf_repo="facebook/wav2vec2-base-960h",
        engine="transformers_wav2vec2",
        supported_languages=["en"],
        supports_timestamps=True,
        supports_confidence=True,
        notes="95M parameter CTC acoustic model trained on LibriSpeech 960h (English only).",
    ),
}


class ASRService:
    """Lazy model loader and benchmarking service for local ASR models."""

    def __init__(self, is_cloud_profile: bool = False) -> None:
        self.is_cloud_profile = is_cloud_profile
        self._lock = threading.Lock()
        self._models: dict[str, Any] = {}
        self.vad = SileroVADService(allow_hub_download=not is_cloud_profile)

    def list_models(self) -> list[dict[str, Any]]:
        from app.core.hardware import _has_module

        has_torch = _has_module("torch")
        has_tf = _has_module("transformers")
        has_fw = _has_module("faster_whisper")
        items = []
        for spec in ASR_MODEL_CATALOG.values():
            if spec.engine == "faster_whisper":
                available = (not self.is_cloud_profile) and has_fw
            else:
                available = (not self.is_cloud_profile) and has_torch and has_tf
            items.append(
                {
                    "id": spec.id,
                    "display_name": spec.display_name,
                    "hf_repo": spec.hf_repo,
                    "engine": spec.engine,
                    "supported_languages": spec.supported_languages,
                    "supports_timestamps": spec.supports_timestamps,
                    "supports_confidence": spec.supports_confidence,
                    "available": available,
                    "loaded": spec.id in self._models,
                    "notes": spec.notes,
                }
            )
        return items

    def _get_device(self) -> str:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load_transformers_whisper(self, spec: ASRModelSpec) -> tuple[Any, Any, str]:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        device = self._get_device()
        processor = AutoProcessor.from_pretrained(spec.hf_repo, revision="main")
        model = AutoModelForSpeechSeq2Seq.from_pretrained(spec.hf_repo, revision="main").to(device)
        model.eval()
        return processor, model, device

    def _load_faster_whisper(self, model_size: str = "tiny") -> Any:
        from faster_whisper import WhisperModel

        device = self._get_device()
        compute_type = "float16" if device == "cuda" else "int8"
        return WhisperModel(model_size, device=device, compute_type=compute_type)

    def _load_wav2vec2(self, spec: ASRModelSpec) -> tuple[Any, Any, str]:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        device = self._get_device()
        processor = Wav2Vec2Processor.from_pretrained(spec.hf_repo, revision="main")
        model = Wav2Vec2ForCTC.from_pretrained(spec.hf_repo, revision="main").to(device)
        model.eval()
        return processor, model, device

    def _ensure_model(self, model_id: str) -> Any:
        if model_id not in ASR_MODEL_CATALOG:
            raise ValueError(f"Unknown ASR model '{model_id}'. Valid options: {list(ASR_MODEL_CATALOG)}")
        if self.is_cloud_profile:
            raise RuntimeError(
                f"ASR model '{model_id}' is disabled in Profile A (cloud <=512 MB RAM). "
                "Use Profile B local/GPU deployment or browser Web Speech API."
            )
        if model_id in self._models:
            return self._models[model_id]

        with self._lock:
            if model_id in self._models:
                return self._models[model_id]
            spec = ASR_MODEL_CATALOG[model_id]
            logger.info("Lazy loading ASR model %s (%s)...", spec.id, spec.hf_repo)
            if spec.engine == "transformers_whisper":
                loaded = self._load_transformers_whisper(spec)
            elif spec.engine == "faster_whisper":
                loaded = self._load_faster_whisper("tiny")
            elif spec.engine == "transformers_wav2vec2":
                loaded = self._load_wav2vec2(spec)
            else:
                raise ValueError(f"Unsupported engine {spec.engine}")
            self._models[model_id] = loaded
            return loaded

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
        *,
        model_id: str = "faster-whisper",
        language: str = "en",
        denoise: bool = False,
        apply_vad: bool = True,
        reference_text: str | None = None,
    ) -> dict[str, Any]:
        """Run preprocessing, optional VAD, ASR inference, and WER/CER calculation."""
        spec = ASR_MODEL_CATALOG.get(model_id)
        if spec is None:
            raise ValueError(f"Unknown ASR model '{model_id}'.")

        lang = (language or "en").strip().lower()
        if lang not in spec.supported_languages and "auto" not in spec.supported_languages:
            raise ValueError(
                f"Model '{model_id}' supports languages {spec.supported_languages}, got '{language}'."
            )

        cleaned, prep_info = preprocess_audio(
            audio,
            sr=sample_rate,
            apply_highpass=True,
            apply_denoise=denoise,
            normalize=True,
        )
        vad_info = self.vad.detect_segments(cleaned, sample_rate=sample_rate) if apply_vad else None
        audio_duration_s = float(cleaned.size / float(sample_rate)) if sample_rate > 0 else 0.0

        rss_before = get_process_rss_mb()
        t0 = time.perf_counter()

        bundle = self._ensure_model(model_id)
        if spec.engine == "faster_whisper":
            result = self._infer_faster_whisper(bundle, cleaned, lang)
        elif spec.engine == "transformers_whisper":
            result = self._infer_transformers_whisper(bundle, cleaned, sample_rate, lang)
        elif spec.engine == "transformers_wav2vec2":
            result = self._infer_wav2vec2(bundle, cleaned, sample_rate)
        else:
            raise ValueError(f"Unsupported engine {spec.engine}")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        rss_after = get_process_rss_mb()
        rtf = (latency_ms / 1000.0) / audio_duration_s if audio_duration_s > 0 else 0.0

        metrics = (
            compute_wer_cer(reference_text, result["text"])
            if reference_text and reference_text.strip()
            else None
        )

        return {
            "model_id": model_id,
            "display_name": spec.display_name,
            "text": result["text"],
            "language": result["language"],
            "confidence": result["confidence"],
            "segments": result["segments"],
            "audio_duration_s": round(audio_duration_s, 3),
            "inference_latency_ms": round(latency_ms, 2),
            "real_time_factor": round(rtf, 4),
            "memory_rss_mb": rss_after,
            "memory_delta_mb": (
                round(rss_after - rss_before, 2)
                if (rss_before is not None and rss_after is not None)
                else None
            ),
            "preprocessing": prep_info,
            "vad": vad_info,
            "metrics": metrics,
        }

    def _infer_faster_whisper(self, model: Any, audio: np.ndarray, language: str) -> dict[str, Any]:
        lang_arg = None if language == "auto" else language
        segments_iter, info = model.transcribe(
            audio,
            language=lang_arg,
            beam_size=1,
            vad_filter=False,
        )
        segs: list[dict[str, Any]] = []
        texts: list[str] = []
        probs: list[float] = []
        for seg in segments_iter:
            txt = seg.text.strip()
            if txt:
                texts.append(txt)
            prob = float(min(1.0, max(0.0, math.exp(getattr(seg, "avg_logprob", -0.5)))))
            probs.append(prob)
            segs.append(
                {
                    "start_s": round(float(seg.start), 3),
                    "end_s": round(float(seg.end), 3),
                    "text": txt,
                    "confidence": round(prob, 4),
                }
            )
        return {
            "text": " ".join(texts).strip(),
            "language": getattr(info, "language", language),
            "confidence": round(float(np.mean(probs)) if probs else 0.0, 4),
            "segments": segs,
        }

    def _infer_transformers_whisper(
        self,
        bundle: tuple[Any, Any, str],
        audio: np.ndarray,
        sample_rate: int,
        language: str,
    ) -> dict[str, Any]:
        import torch

        processor, model, device = bundle
        inputs = processor(audio, sampling_rate=sample_rate, return_tensors="pt")
        input_features = inputs.input_features.to(device)
        gen_kwargs: dict[str, Any] = {
            "return_timestamps": True,
            "return_dict_in_generate": True,
            "output_scores": True,
        }
        if language != "auto":
            gen_kwargs["language"] = language
            gen_kwargs["task"] = "transcribe"

        with torch.no_grad():
            outputs = model.generate(input_features, **gen_kwargs)

        if isinstance(outputs, dict):
            sequences = outputs["sequences"]
            scores = outputs.get("scores")
            raw_segments = outputs.get("segments")
        else:
            sequences = outputs.sequences
            scores = getattr(outputs, "scores", None)
            raw_segments = getattr(outputs, "segments", None)

        decoded = processor.batch_decode(sequences, skip_special_tokens=True)[0].strip()

        # Estimate token confidence from transition scores if available
        confidence = None
        if scores:
            try:
                transition_scores = model.compute_transition_scores(
                    sequences, scores, normalize_logits=True
                )
                probs = torch.exp(transition_scores[0]).cpu().numpy()
                valid = probs[np.isfinite(probs)]
                if valid.size > 0:
                    confidence = round(float(np.mean(valid)), 4)
            except Exception:
                confidence = None

        segments: list[dict[str, Any]] = []
        if raw_segments and isinstance(raw_segments, list):
            try:
                first_segs = raw_segments[0] if isinstance(raw_segments[0], list) else raw_segments
                for seg in first_segs:
                    if isinstance(seg, dict):
                        txt = processor.tokenizer.decode(seg["tokens"], skip_special_tokens=True).strip()
                        segments.append(
                            {
                                "start_s": round(float(seg.get("start", 0.0)), 3),
                                "end_s": round(float(seg.get("end", 0.0)), 3),
                                "text": txt,
                                "confidence": confidence,
                            }
                        )
            except Exception:
                segments = []

        if not segments:
            try:
                decoded_chunks = processor.tokenizer.decode(sequences[0], output_offsets=True)
                if isinstance(decoded_chunks, dict) and "offsets" in decoded_chunks:
                    for off in decoded_chunks["offsets"]:
                        ts = off.get("timestamp", (0.0, 0.0))
                        segments.append(
                            {
                                "start_s": round(float(ts[0] or 0.0), 3),
                                "end_s": round(float(ts[1] or 0.0), 3),
                                "text": str(off.get("text", "")).strip(),
                                "confidence": confidence,
                            }
                        )
            except Exception:
                pass

        if not segments and decoded:
            segments.append(
                {
                    "start_s": 0.0,
                    "end_s": round(audio.size / float(sample_rate), 3),
                    "text": decoded,
                    "confidence": confidence,
                }
            )

        return {
            "text": decoded,
            "language": language,
            "confidence": confidence,
            "segments": segments,
        }

    def _infer_wav2vec2(
        self,
        bundle: tuple[Any, Any, str],
        audio: np.ndarray,
        sample_rate: int,
    ) -> dict[str, Any]:
        import torch

        processor, model, device = bundle
        inputs = processor(audio, sampling_rate=sample_rate, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = model(inputs.input_values.to(device)).logits
        probs = torch.softmax(logits, dim=-1)
        max_probs, pred_ids = torch.max(probs, dim=-1)
        text = processor.batch_decode(pred_ids)[0].strip()
        # Mean probability across non-blank tokens when available
        blank_id = getattr(processor.tokenizer, "pad_token_id", 0)
        non_blank = max_probs[0][pred_ids[0] != blank_id]
        conf = float(non_blank.mean().item()) if non_blank.numel() > 0 else float(max_probs.mean().item())

        dur_s = round(audio.size / float(sample_rate), 3)
        return {
            "text": text.lower(),
            "language": "en",
            "confidence": round(conf, 4),
            "segments": [{"start_s": 0.0, "end_s": dur_s, "text": text.lower(), "confidence": round(conf, 4)}],
        }
