"""Multi-backend conversational LLM client (Groq, Ollama, and zero-dependency local fallback)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger(__name__)


@dataclass
class ChatTurn:
    role: str  # "system" | "user" | "assistant"
    content: str
    timestamp_s: float = field(default_factory=time.time)


class ConversationContext:
    """Bounded conversation memory for multi-turn voice dialogue."""

    def __init__(self, system_prompt: str | None = None, max_turns: int = 12) -> None:
        self.system_prompt = system_prompt or (
            "You are VoxAI, a concise, helpful, low-latency voice assistant. "
            "Keep spoken replies natural, clear, and under 2-3 sentences unless asked for detail."
        )
        self.max_turns = max_turns
        self.turns: list[ChatTurn] = []

    def add_user(self, text: str) -> None:
        self.turns.append(ChatTurn(role="user", content=text.strip()))
        self._trim()

    def add_assistant(self, text: str) -> None:
        self.turns.append(ChatTurn(role="assistant", content=text.strip()))
        self._trim()

    def _trim(self) -> None:
        max_items = self.max_turns * 2
        if len(self.turns) > max_items:
            self.turns = self.turns[-max_items:]

    def to_messages(self) -> list[dict[str, str]]:
        msgs = [{"role": "system", "content": self.system_prompt}]
        for t in self.turns:
            msgs.append({"role": t.role, "content": t.content})
        return msgs

    def clear(self) -> None:
        self.turns.clear()


class ConversationalLLM:
    """Dispatches turns to Groq, local Ollama, or built-in deterministic fallback."""

    def __init__(
        self,
        *,
        groq_api_key: str = "",
        groq_model: str = "llama-3.1-8b-instant",
        ollama_base_url: str = "http://127.0.0.1:11434",
        ollama_model: str = "llama3.2:1b",
        timeout_s: float = 20.0,
    ) -> None:
        self.groq_api_key = groq_api_key.strip()
        self.groq_model = groq_model
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.ollama_model = ollama_model
        self.timeout_s = timeout_s

    async def generate(
        self,
        user_text: str,
        context: ConversationContext,
        *,
        provider: str = "auto",
    ) -> dict[str, Any]:
        """Generate assistant response with latency measurement."""
        context.add_user(user_text)
        messages = context.to_messages()
        t0 = time.perf_counter()

        chosen = provider
        if provider == "auto":
            chosen = "groq" if self.groq_api_key else "local_fallback"

        reply_text = ""
        used_provider = chosen
        model_name = "voxai-deterministic-v1"

        if chosen == "groq":
            if not self.groq_api_key:
                raise RuntimeError("GROQ_API_KEY is not configured.")
            reply_text = await self._call_groq(messages)
            model_name = self.groq_model
        elif chosen == "ollama":
            try:
                reply_text = await self._call_ollama(messages)
                model_name = self.ollama_model
            except Exception as exc:
                logger.warning("Ollama unavailable (%s), falling back to local responder.", exc)
                used_provider = "local_fallback"
                reply_text = self._deterministic_reply(user_text, context)
        else:
            used_provider = "local_fallback"
            reply_text = self._deterministic_reply(user_text, context)

        context.add_assistant(reply_text)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "text": reply_text,
            "provider": used_provider,
            "model": model_name,
            "latency_ms": round(latency_ms, 2),
            "history_turns": len(context.turns),
        }

    async def _call_groq(self, messages: list[dict[str, str]]) -> str:
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.groq_api_key}"},
                json={
                    "model": self.groq_model,
                    "messages": messages,
                    "temperature": 0.6,
                    "max_tokens": 256,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

    async def _call_ollama(self, messages: list[dict[str, str]]) -> str:
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(
                f"{self.ollama_base_url}/api/chat",
                json={
                    "model": self.ollama_model,
                    "messages": messages,
                    "stream": False,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"].strip()

    @staticmethod
    def _deterministic_reply(user_text: str, context: ConversationContext) -> str:
        lowered = user_text.lower().strip()
        turn_count = sum(1 for t in context.turns if t.role == "user")
        if "moshi" in lowered or "full duplex" in lowered or "full-duplex" in lowered:
            return (
                "Engine A uses a cascaded VAD, ASR, LLM, and TTS pipeline, whereas Engine B "
                "interfaces with Kyutai Moshi for native dual-stream 12.5 Hz full-duplex audio."
            )
        if "barge" in lowered or "interrupt" in lowered:
            return (
                "Barge-in detection is active. While I am speaking, you can talk over me "
                "and Silero VAD plus the interruption detector will pause or cancel my playback."
            )
        if any(g in lowered for g in ("hello", "hi", "hey", "namaste")):
            return (
                "Hello! I am VoxAI running in modular conversational mode. "
                "Ask me about speech recognition, TTS, or test interrupting me mid-sentence."
            )
        return (
            f"Turn {turn_count} received: '{user_text}'. "
            "Configure GROQ_API_KEY or a local Ollama server for generative LLM replies."
        )
