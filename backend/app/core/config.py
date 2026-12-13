"""Environment-driven settings supporting Profile A (cloud) and Profile B (local)."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Deployment profile
    voxai_profile: Literal["cloud", "local"] = Field(default="local", alias="VOXAI_PROFILE")
    voxai_env: str = Field(default="development", alias="VOXAI_ENV")
    voxai_log_level: str = Field(default="INFO", alias="VOXAI_LOG_LEVEL")

    # Server
    voxai_host: str = Field(default="127.0.0.1", alias="VOXAI_HOST")
    voxai_port: int = Field(default=8000, alias="VOXAI_PORT")
    voxai_cors_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        alias="VOXAI_CORS_ORIGINS",
    )
    voxai_cors_origin_regex: str = Field(default="", alias="VOXAI_CORS_ORIGIN_REGEX")
    voxai_max_upload_mb: int = Field(default=10, ge=1, le=100, alias="VOXAI_MAX_UPLOAD_MB")
    voxai_max_audio_duration_s: float = Field(default=120.0, ge=5.0, le=600.0, alias="VOXAI_MAX_AUDIO_DURATION_S")
    voxai_request_timeout_s: float = Field(default=60.0, ge=5.0, le=600.0, alias="VOXAI_REQUEST_TIMEOUT_S")

    # Rate limits & WebSocket resource protection
    voxai_rate_limit_rpm: int = Field(default=60, ge=1, le=5000, alias="VOXAI_RATE_LIMIT_RPM")
    voxai_llm_rate_limit_rpm: int = Field(default=15, ge=1, le=500, alias="VOXAI_LLM_RATE_LIMIT_RPM")
    voxai_max_concurrent_ws: int = Field(default=12, ge=1, le=500, alias="VOXAI_MAX_CONCURRENT_WS")
    voxai_max_ws_per_ip: int = Field(default=3, ge=1, le=50, alias="VOXAI_MAX_WS_PER_IP")
    voxai_ws_max_session_s: float = Field(default=300.0, ge=10.0, le=3600.0, alias="VOXAI_WS_MAX_SESSION_S")
    voxai_ws_max_msg_bytes: int = Field(default=1048576, ge=4096, le=10485760, alias="VOXAI_WS_MAX_MSG_BYTES")
    voxai_ws_max_msgs: int = Field(default=1500, ge=10, le=50000, alias="VOXAI_WS_MAX_MSGS")

    # Privacy: never store user audio recordings permanently by default
    voxai_persist_audio: bool = Field(default=False, alias="VOXAI_PERSIST_AUDIO")

    # Paths & tracking
    voxai_artifact_dir: str = Field(
        default=str(PROJECT_ROOT / "research" / "artifacts"),
        alias="VOXAI_ARTIFACT_DIR",
    )
    voxai_research_dir: str = Field(
        default=str(PROJECT_ROOT / "research"),
        alias="VOXAI_RESEARCH_DIR",
    )
    mlflow_tracking_uri: str = Field(
        default=f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}",
        alias="MLFLOW_TRACKING_URI",
    )

    # Optional LLM backends for Engine A
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model: str = Field(default="llama-3.1-8b-instant", alias="GROQ_MODEL")
    ollama_base_url: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="llama3.2:1b", alias="OLLAMA_MODEL")

    # Native Moshi (Engine B)
    voxai_moshi_mode: Literal["disabled", "remote", "local"] = Field(
        default="disabled", alias="VOXAI_MOSHI_MODE"
    )
    voxai_moshi_ws_url: str = Field(default="", alias="VOXAI_MOSHI_WS_URL")
    voxai_moshi_hf_repo: str = Field(
        default="kyutai/moshiko-pytorch-bf16", alias="VOXAI_MOSHI_HF_REPO"
    )

    @property
    def is_cloud_profile(self) -> bool:
        return self.voxai_profile == "cloud"

    @property
    def is_production(self) -> bool:
        return self.voxai_env.strip().lower() == "production" or self.is_cloud_profile

    @property
    def max_upload_bytes(self) -> int:
        return self.voxai_max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [o.strip().rstrip("/") for o in self.voxai_cors_origins.split(",") if o.strip()]
        if self.is_production:
            # Never permit unrestricted wildcard CORS in production/cloud mode
            origins = [o for o in origins if o != "*"]
        return origins

    def is_origin_allowed(self, origin: str) -> bool:
        norm = origin.strip().rstrip("/")
        if not norm:
            return False
        if not self.is_production and "*" in self.voxai_cors_origins.split(","):
            return True
        if norm in self.cors_origin_list:
            return True
        if self.voxai_cors_origin_regex.strip():
            try:
                return bool(re.fullmatch(self.voxai_cors_origin_regex.strip(), norm))
            except re.error:
                return False
        return False


@lru_cache
def get_settings() -> Settings:
    return Settings()
