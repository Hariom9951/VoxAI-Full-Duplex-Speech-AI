"""Audio privacy, upload validation, and ephemeral buffer helpers."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import HTTPException, UploadFile, status

ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm"}


async def read_validated_audio_upload(
    file: UploadFile,
    max_bytes: int,
) -> tuple[bytes, str]:
    """Read an uploaded audio file with strict size and extension validation."""
    filename = file.filename or "audio.wav"
    ext = os.path.splitext(filename)[1].lower()
    if ext and ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported audio format '{ext}'. Allowed: {sorted(ALLOWED_AUDIO_EXTENSIONS)}",
        )

    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 256
    while True:
        data = await file.read(chunk_size)
        if not data:
            break
        total += len(data)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Audio upload exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(data)

    if total == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )

    return b"".join(chunks), filename


@contextmanager
def ephemeral_audio_path(audio_bytes: bytes, suffix: str = ".wav") -> Iterator[str]:
    """Write audio to a temporary file only for decoding, then immediately unlink it."""
    fd, path = tempfile.mkstemp(suffix=suffix, prefix="voxai_ephemeral_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(audio_bytes)
        yield path
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
