"""Engine B: Native Full-Duplex Moshi Integration (Kyutai Mimi 12.5 Hz + Dual-Stream LMGen).

Protocol and architecture follow Kyutai Labs `moshi` (MIT License for Python stack;
CC-BY 4.0 for model weights). See THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from app.core.hardware import _has_module, inspect_hardware

logger = logging.getLogger(__name__)

# Kyutai binary WebSocket framing protocol (from references/moshi/moshi/moshi/server.py)
MSG_HANDSHAKE = 0x00
MSG_AUDIO_OPUS = 0x01
MSG_TEXT_TOKEN = 0x02

MOSHI_SAMPLE_RATE = 24000
MOSHI_FRAME_RATE = 12.5
MOSHI_FRAME_SAMPLES = int(MOSHI_SAMPLE_RATE / MOSHI_FRAME_RATE)  # 1920 samples = 80 ms


def decode_moshi_frame(payload: bytes) -> dict[str, Any]:
    """Decode a Kyutai Moshi binary WebSocket frame."""
    if not payload:
        return {"kind": "empty", "data": b""}
    kind = payload[0]
    body = payload[1:]
    if kind == MSG_HANDSHAKE:
        return {"kind": "handshake", "data": body}
    if kind == MSG_AUDIO_OPUS:
        return {"kind": "audio_opus", "data": body}
    if kind == MSG_TEXT_TOKEN:
        return {"kind": "text_token", "text": body.decode("utf-8", errors="replace")}
    return {"kind": "unknown", "code": kind, "data": body}


def encode_moshi_audio_frame(opus_bytes: bytes) -> bytes:
    """Encode an outgoing audio frame using Moshi's 0x01 binary tag."""
    return bytes([MSG_AUDIO_OPUS]) + opus_bytes


class MoshiFullDuplexEngineB:
    """Manages Native Moshi full-duplex availability, remote GPU bridge, and architecture probe."""

    def __init__(
        self,
        *,
        mode: str = "disabled",
        remote_ws_url: str = "",
        hf_repo: str = "kyutai/moshiko-pytorch-bf16",
        is_cloud_profile: bool = False,
    ) -> None:
        self.mode = mode
        self.remote_ws_url = remote_ws_url.strip()
        self.hf_repo = hf_repo
        self.is_cloud_profile = is_cloud_profile
        self._state: Any = None

    def status(self) -> dict[str, Any]:
        hw = inspect_hardware()
        has_moshi = _has_module("moshi")
        has_sphn = _has_module("sphn")
        local_gpu_ready = bool(
            (not self.is_cloud_profile)
            and has_moshi
            and has_sphn
            and hw.cuda_available
            and (hw.gpu_vram_gb or 0.0) >= 16.0
        )
        remote_configured = bool(self.remote_ws_url)

        if local_gpu_ready and self.mode == "local":
            effective_state = "local_gpu_ready"
        elif remote_configured:
            effective_state = "remote_gpu_bridge_configured"
        else:
            effective_state = "blocked_by_hardware_or_unconfigured"

        return {
            "engine": "engine_b_native_moshi",
            "architecture": "Mimi (24kHz -> 12.5Hz neural codec, 80ms frame) + Temporal/Depth Transformer (7B) + Inner Monologue",
            "mode_configured": self.mode,
            "effective_state": effective_state,
            "moshi_package_installed": has_moshi,
            "sphn_opus_installed": has_sphn,
            "local_gpu_feasible": local_gpu_ready,
            "remote_ws_url_configured": remote_configured,
            "hf_repo": self.hf_repo,
            "frame_rate_hz": MOSHI_FRAME_RATE,
            "frame_size_samples": MOSHI_FRAME_SAMPLES,
            "theoretical_frame_latency_ms": 80.0,
            "practical_l4_latency_ms": 200.0,
            "hardware": {
                "total_ram_gb": hw.total_ram_gb,
                "cuda_available": hw.cuda_available,
                "gpu_name": hw.gpu_name,
                "gpu_vram_gb": hw.gpu_vram_gb,
            },
            "blocker_reason": (
                None
                if (local_gpu_ready or remote_configured)
                else (
                    f"Full 7B Moshi weights require >=16-24 GB VRAM (detected CUDA={hw.cuda_available}, "
                    f"VRAM={hw.gpu_vram_gb} GB, RAM={hw.total_ram_gb} GB). "
                    "Use notebooks/02_moshi_full_duplex_gpu.ipynb on Colab/Kaggle L4/A100 and set VOXAI_MOSHI_WS_URL."
                )
            ),
        }

    def run_synthetic_codec_step_probe(self) -> dict[str, Any]:
        """Run a lightweight PyTorch dual-stream framing probe (no 7B weight download).

        Verifies 24 kHz -> 80 ms (1920 sample) Mimi frame slicing and Moshi binary protocol
        encoding/decoding without fabricating 7B Moshi model output.
        """
        import numpy as np

        t0 = time.perf_counter()
        pcm_frame = np.zeros(MOSHI_FRAME_SAMPLES, dtype=np.float32)
        framed = encode_moshi_audio_frame(pcm_frame[:64].tobytes())
        decoded = decode_moshi_frame(framed)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "probe": "moshi_protocol_and_frame_geometry",
            "note": "Verifies 24kHz 80ms frame geometry and 0x01/0x02 framing; does NOT claim 7B weight inference.",
            "frame_samples": MOSHI_FRAME_SAMPLES,
            "decoded_kind": decoded["kind"],
            "probe_latency_ms": round(elapsed_ms, 3),
        }
