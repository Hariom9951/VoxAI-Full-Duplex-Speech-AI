"""Engine A: Modular Cascaded Conversational AI (VAD -> ASR -> Turn/Barge-In -> LLM -> TTS)."""

from __future__ import annotations

import base64
import time
from typing import Any

import numpy as np

from app.asr.service import ASRService
from app.audio.preprocessing import TARGET_SAMPLE_RATE
from app.duplex.barge_in import TurnTakingAndBargeInDetector
from app.duplex.llm import ConversationalLLM, ConversationContext
from app.tts.service import TTSService


class ModularDuplexEngineA:
    """Cascaded speech-to-speech pipeline supporting half-duplex and barge-in duplex modes."""

    def __init__(
        self,
        asr: ASRService,
        tts: TTSService,
        llm: ConversationalLLM,
    ) -> None:
        self.asr = asr
        self.tts = tts
        self.llm = llm
        self.detector = TurnTakingAndBargeInDetector(vad=asr.vad)
        self.sessions: dict[str, ConversationContext] = {}

    def get_context(self, session_id: str) -> ConversationContext:
        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationContext()
        return self.sessions[session_id]

    def reset_session(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    async def process_turn(
        self,
        *,
        session_id: str,
        user_text: str | None = None,
        audio: np.ndarray | None = None,
        sample_rate: int = TARGET_SAMPLE_RATE,
        asr_model: str = "faster-whisper",
        tts_engine: str = "browser",
        tts_voice: str = "af_heart",
        language: str = "en",
        llm_provider: str = "auto",
        duplex_mode: str = "cascaded_duplex",
        assistant_was_speaking: bool = False,
    ) -> dict[str, Any]:
        """Run one end-to-end Engine A conversational turn with detailed stage latency breakdown."""
        t_start = time.perf_counter()
        ctx = self.get_context(session_id)

        vad_ms = 0.0
        asr_ms = 0.0
        barge_in_info: dict[str, Any] | None = None
        transcript = (user_text or "").strip()

        if audio is not None and audio.size > 0:
            barge_in_info = self.detector.evaluate_chunk(
                audio,
                sample_rate=sample_rate,
                assistant_speaking=assistant_was_speaking and duplex_mode != "half_duplex",
            )
            vad_ms = barge_in_info["detection_latency_ms"]

            if not transcript:
                asr_res = self.asr.transcribe(
                    audio,
                    sample_rate=sample_rate,
                    model_id=asr_model,
                    language=language,
                    apply_vad=True,
                )
                transcript = asr_res["text"]
                asr_ms = asr_res["inference_latency_ms"]

        if not transcript:
            return {
                "engine": "engine_a_modular",
                "duplex_mode": duplex_mode,
                "session_id": session_id,
                "user_text": "",
                "assistant_text": "",
                "barge_in": barge_in_info,
                "latencies_ms": {"vad": vad_ms, "asr": asr_ms, "llm": 0.0, "tts": 0.0, "total_e2e": round((time.perf_counter() - t_start) * 1000.0, 2)},
                "audio_base64": None,
                "tts_mode": "none",
            }

        llm_res = await self.llm.generate(transcript, ctx, provider=llm_provider)
        tts_res = self.tts.synthesize(
            llm_res["text"],
            engine=tts_engine,
            voice=tts_voice,
            language=language,
        )

        total_ms = (time.perf_counter() - t_start) * 1000.0
        audio_b64 = (
            base64.b64encode(tts_res["audio_wav_bytes"]).decode("ascii")
            if tts_res.get("audio_wav_bytes")
            else None
        )

        return {
            "engine": "engine_a_modular",
            "duplex_mode": duplex_mode,
            "session_id": session_id,
            "user_text": transcript,
            "assistant_text": llm_res["text"],
            "llm_provider": llm_res["provider"],
            "llm_model": llm_res["model"],
            "tts_engine": tts_engine,
            "tts_mode": tts_res["mode"],
            "sample_rate": tts_res["sample_rate"],
            "audio_base64": audio_b64,
            "barge_in": barge_in_info,
            "history_turns": llm_res["history_turns"],
            "latencies_ms": {
                "vad": round(vad_ms, 2),
                "asr": round(asr_ms, 2),
                "llm": llm_res["latency_ms"],
                "tts": tts_res["inference_latency_ms"],
                "total_e2e": round(total_ms, 2),
            },
        }
