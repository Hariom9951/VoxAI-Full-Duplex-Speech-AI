"""FastAPI application entrypoint for VoxAI – Full-Duplex Speech AI."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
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

    cors_kwargs: dict[str, object] = {
        "allow_origins": settings.cors_origin_list,
        "allow_credentials": False,
        "allow_methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization"],
    }
    if settings.voxai_cors_origin_regex.strip():
        cors_kwargs["allow_origin_regex"] = settings.voxai_cors_origin_regex.strip()

    app.add_middleware(CORSMiddleware, **cors_kwargs)  # type: ignore[arg-type]

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    app.include_router(router)
    return app


app = create_app()
