"""FastAPI application entrypoint for VoxAI – Full-Duplex Speech AI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import configure_logging


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.voxai_log_level)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="VoxAI – Full-Duplex Speech AI API",
        version="0.1.0",
        description=(
            "Modular Speech AI research and full-duplex voice assistant backend "
            "supporting Whisper, Faster-Whisper, Wav2Vec2, Kokoro/Piper TTS, "
            "Engine A (Modular ASR+LLM+TTS), Engine B (Kyutai Moshi), and ML training."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()
