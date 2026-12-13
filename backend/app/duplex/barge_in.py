"""Barge-in detection, false-interruption recovery, and turn-taking prediction.

False-interruption recovery patterns (RetainedAudio, quiet-gap rewind, fade-in, word gating)
are adapted from Hugging Face speech-to-speech (Apache-2.0). See THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.audio.vad import SileroVADService

_WORD_RE = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*")


def count_interruption_words(text: str) -> int:
    return len(_WORD_RE.findall(text)) if text else 0


def resume_rewind_samples(
    pcm: bytes | bytearray,
    cut_samples: int,
    *,
    sample_rate: int = 16000,
    max_rewind_ms: int = 600,
) -> int:
    """Rewind up to max_rewind_ms before cut_samples to a quiet energy gap."""
    cut = min(max(0, cut_samples), len(pcm) // 2)
    max_rewind = max(0, int(max_rewind_ms * sample_rate / 1000))
    if cut <= 0 or max_rewind == 0:
        return cut
    if cut <= max_rewind:
        return 0
    search_start = cut - max_rewind
    win = max(1, int(0.02 * sample_rate))
    step = max(1, int(0.01 * sample_rate))
    region = np.frombuffer(pcm, dtype=np.int16, count=cut - search_start, offset=search_start * 2).astype(np.float32)
    if region.size < win:
        return search_start
    frames = np.lib.stride_tricks.sliding_window_view(region, win)[::step]
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    quiet = np.flatnonzero(rms <= 150.0)
    idx = int(quiet[-1]) if quiet.size else int(np.argmin(rms))
    return search_start + idx * step + win // 2


def apply_fade_in(pcm: bytes, *, sample_rate: int = 16000, fade_ms: int = 10) -> bytes:
    """Apply short linear fade-in to avoid clicks when resuming a suspended reply."""
    fade = min(len(pcm) // 2, max(0, int(fade_ms * sample_rate / 1000)))
    if fade <= 1:
        return pcm
    samples = np.frombuffer(pcm, dtype=np.int16).copy()
    ramp = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)
    samples[:fade] = np.round(samples[:fade].astype(np.float32) * ramp).astype(np.int16)
    return samples.tobytes()


@dataclass
class RetainedAudio:
    """Retains delivered PCM16 assistant audio so false interruptions can resume cleanly."""

    item_id: str
    pcm: bytearray = field(default_factory=bytearray)
    cut_samples: int = 0

    def append(self, chunk_pcm16: bytes) -> None:
        self.pcm.extend(chunk_pcm16)

    def mark_cut(self, sample_pos: int | None = None) -> None:
        self.cut_samples = len(self.pcm) // 2 if sample_pos is None else max(0, sample_pos)

    def resume_slice(self, sample_rate: int = 16000) -> bytes:
        rewind_pos = resume_rewind_samples(self.pcm, self.cut_samples, sample_rate=sample_rate)
        tail = bytes(self.pcm[rewind_pos * 2 :])
        return apply_fade_in(tail, sample_rate=sample_rate)


class TurnTakingAndBargeInDetector:
    """Detects barge-in during playback and predicts end-of-turn vs continuation."""

    def __init__(
        self,
        vad: SileroVADService | None = None,
        *,
        speech_threshold: float = 0.5,
        barge_in_min_speech_ms: int = 180,
        end_of_turn_silence_ms: int = 450,
        min_interruption_words: int = 2,
    ) -> None:
        self.vad = vad or SileroVADService(allow_hub_download=False)
        self.speech_threshold = speech_threshold
        self.barge_in_min_speech_ms = barge_in_min_speech_ms
        self.end_of_turn_silence_ms = end_of_turn_silence_ms
        self.min_interruption_words = min_interruption_words

    def evaluate_chunk(
        self,
        audio_chunk: np.ndarray,
        sample_rate: int = 16000,
        *,
        assistant_speaking: bool = False,
        trailing_silence_ms: float = 0.0,
        active_speech_ms: float = 0.0,
        partial_transcript: str = "",
    ) -> dict[str, Any]:
        """Evaluate an audio frame/window for barge-in, turn completion, and latency."""
        t0 = time.perf_counter()
        arr = np.asarray(audio_chunk, dtype=np.float32)
        vad_info = self.vad.detect_segments(
            arr,
            sample_rate=sample_rate,
            threshold=self.speech_threshold,
            min_speech_ms=80,
            min_silence_ms=80,
        )
        speech_ms = vad_info["speech_duration_s"] * 1000.0
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size > 0 else 0.0

        barge_in_triggered = bool(
            assistant_speaking and (active_speech_ms + speech_ms) >= self.barge_in_min_speech_ms and speech_ms > 0
        )

        # Heuristic + acoustic turn-taking score (can be augmented by trained Phase 7 model)
        silence_score = float(np.clip(trailing_silence_ms / float(max(self.end_of_turn_silence_ms, 1)), 0.0, 1.0))
        energy_drop_score = float(np.clip(1.0 - (rms / 0.08), 0.0, 1.0))
        turn_complete_prob = round(0.65 * silence_score + 0.35 * energy_drop_score, 4)
        turn_complete = bool((not assistant_speaking) and turn_complete_prob >= 0.65 and speech_ms == 0)

        word_count = count_interruption_words(partial_transcript)
        interruption_confirmed = bool(
            barge_in_triggered and (word_count == 0 or word_count >= self.min_interruption_words)
        )
        detection_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "vad_backend": vad_info["backend"],
            "speech_detected": speech_ms > 0,
            "speech_ms": round(speech_ms, 2),
            "rms": round(rms, 5),
            "assistant_speaking": assistant_speaking,
            "barge_in_triggered": barge_in_triggered,
            "interruption_confirmed": interruption_confirmed,
            "false_interruption_suspected": bool(barge_in_triggered and partial_transcript and word_count < self.min_interruption_words),
            "turn_complete": turn_complete,
            "turn_complete_probability": turn_complete_prob,
            "detection_latency_ms": detection_latency_ms,
        }
