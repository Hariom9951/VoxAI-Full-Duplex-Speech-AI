"""Security helpers: rate limiting, WebSocket connection limits, origin checks, and audio magic-byte validation."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, WebSocket, status

from app.core.config import Settings


def get_client_ip(request_or_ws: Request | WebSocket) -> str:
    """Extract client IP safely, respecting X-Forwarded-For behind Render's reverse proxy."""
    xff = request_or_ws.headers.get("x-forwarded-for")
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    client = request_or_ws.client
    return client.host if client else "unknown"


class SlidingWindowRateLimiter:
    """Lightweight in-memory per-IP sliding-window rate limiter (60s window)."""

    def __init__(self, window_seconds: int = 60) -> None:
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, max_requests: int) -> None:
        if max_requests <= 0:
            return
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._hits[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= max_requests:
                retry_after = max(1, int(self.window_seconds - (now - dq[0])))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please wait before retrying.",
                    headers={"Retry-After": str(retry_after)},
                )
            dq.append(now)
            # Prune stale keys periodically to bound memory
            if len(self._hits) > 2048:
                stale = [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]
                for k in stale:
                    del self._hits[k]

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


class WebSocketConnectionManager:
    """Enforces global and per-IP concurrent WebSocket limits."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total = 0
        self._per_ip: dict[str, int] = defaultdict(int)

    def try_acquire(self, ip: str, max_total: int, max_per_ip: int) -> tuple[bool, str]:
        with self._lock:
            if self._total >= max_total:
                return False, "Server WebSocket capacity reached. Please retry shortly."
            if self._per_ip[ip] >= max_per_ip:
                return False, "Too many concurrent WebSocket sessions from this client."
            self._total += 1
            self._per_ip[ip] += 1
            return True, ""

    def release(self, ip: str) -> None:
        with self._lock:
            if self._total > 0:
                self._total -= 1
            if self._per_ip.get(ip, 0) > 1:
                self._per_ip[ip] -= 1
            else:
                self._per_ip.pop(ip, None)

    @property
    def active_count(self) -> int:
        with self._lock:
            return self._total


def is_websocket_origin_allowed(websocket: WebSocket, settings: Settings) -> bool:
    """Validate WebSocket Origin header separately from HTTP CORS middleware."""
    origin = websocket.headers.get("origin")
    if not origin:
        # Non-browser clients (CLI, curl, unit tests without Origin) do not send Origin
        return True
    return settings.is_origin_allowed(origin)


def validate_audio_magic_bytes(data: bytes, ext: str) -> bool:
    """Verify basic container magic bytes for uploaded audio files."""
    if len(data) < 4:
        return False
    if ext == ".wav":
        return data[:4] == b"RIFF" and len(data) >= 12 and data[8:12] == b"WAVE"
    if ext == ".flac":
        return data[:4] == b"fLaC"
    if ext == ".ogg":
        return data[:4] == b"OggS"
    if ext == ".webm":
        return data[:4] == b"\x1a\x45\xdf\xa3"
    if ext == ".m4a":
        return len(data) >= 12 and data[4:8] == b"ftyp"
    if ext == ".mp3":
        return data[:3] == b"ID3" or (data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)
    return True
