"""Environment-driven settings supporting Profile A (cloud) and Profile B (local)."""

from __future__ import annotations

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
    voxai_max_upload_mb: int = Field(default=25, ge=1, le=200, alias="VOXAI_MAX_UPLOAD_MB")
    voxai_request_timeout_s: float = Field(default=60.0, ge=5.0, le=600.0, alias="VOXAI_REQUEST_TIMEOUT_S")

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
    def max_upload_bytes(self) -> int:
        return self.voxai_max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.voxai_cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
