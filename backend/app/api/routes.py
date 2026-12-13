"""REST & WebSocket endpoints covering ASR, TTS, Audio Lab, Dual-Engine Duplex, ML Training, and Research."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from app.asr.service import ASRService
from app.audio.features import extract_utterance_features
from app.audio.preprocessing import (
    TARGET_SAMPLE_RATE,
    load_audio_bytes,
    pcm16_to_float32,
    preprocess_audio,
)
from app.core.config import Settings, get_settings
from app.core.hardware import inspect_capabilities
from app.core.privacy import read_validated_audio_upload
from app.duplex.engine_a import ModularDuplexEngineA
from app.duplex.engine_b_moshi import MoshiFullDuplexEngineB
from app.duplex.llm import ConversationalLLM
from app.ml.datasets import list_datasets
from app.research.benchmarks import load_saved_reports, run_asr_benchmark, run_tts_benchmark
from app.tts.service import TTSService

logger = logging.getLogger(__name__)
router = APIRouter()


class ServiceContainer:
    """Singleton lazy container for backend services."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.asr = ASRService(is_cloud_profile=settings.is_cloud_profile)
        self.tts = TTSService(is_cloud_profile=settings.is_cloud_profile)
        self.llm = ConversationalLLM(
            groq_api_key=settings.groq_api_key,
            groq_model=settings.groq_model,
            ollama_base_url=settings.ollama_base_url,
            ollama_model=settings.ollama_model,
        )
        self.engine_a = ModularDuplexEngineA(asr=self.asr, tts=self.tts, llm=self.llm)
        self.engine_b = MoshiFullDuplexEngineB(
            mode=settings.voxai_moshi_mode,
            remote_ws_url=settings.voxai_moshi_ws_url,
            hf_repo=settings.voxai_moshi_hf_repo,
            is_cloud_profile=settings.is_cloud_profile,
        )


_container: ServiceContainer | None = None


def get_services(settings: Settings = Depends(get_settings)) -> ServiceContainer:
    global _container
    if _container is None:
        _container = ServiceContainer(settings)
    return _container


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    engine: str = Field(default="kokoro")
    voice: str = Field(default="af_heart")
    language: str = Field(default="en-us")
    speed: float = Field(default=1.0, ge=0.5, le=2.0)


class DuplexTurnRequest(BaseModel):
    session_id: str = Field(default="default", min_length=1, max_length=64)
    user_text: str = Field(..., min_length=1, max_length=2000)
    tts_engine: str = Field(default="browser")
    tts_voice: str = Field(default="af_heart")
    language: str = Field(default="en")
    llm_provider: str = Field(default="auto")
    duplex_mode: str = Field(default="cascaded_duplex")


class TrainRequest(BaseModel):
    task: str = Field(default="interruption_detection")
    dataset_source: str = Field(default="librispeech_multispeaker")
    max_samples: int = Field(default=60, ge=10, le=200)
    seed: int = Field(default=42)
    lstm_epochs: int = Field(default=10, ge=2, le=50)


class BenchmarkASRRequest(BaseModel):
    models: list[str] = Field(default_factory=lambda: ["faster-whisper", "whisper-tiny", "wav2vec2"])
    num_samples: int = Field(default=5, ge=1, le=30)
    include_noisy: bool = Field(default=True)
    snr_db: float = Field(default=10.0, ge=0.0, le=30.0)


class BenchmarkTTSRequest(BaseModel):
    engines: list[str] = Field(default_factory=lambda: ["kokoro", "piper", "browser"])


@router.get("/health")
def health(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "voxai-backend",
        "profile": settings.voxai_profile,
        "persist_audio": settings.voxai_persist_audio,
    }


@router.get("/api/system/capabilities")
def system_capabilities(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    return inspect_capabilities(is_cloud_profile=settings.is_cloud_profile)


@router.post("/api/audio/analyze")
async def analyze_audio(
    file: UploadFile = File(...),
    denoise: bool = Form(default=False),
    settings: Settings = Depends(get_settings),
    services: ServiceContainer = Depends(get_services),
) -> dict[str, Any]:
    raw, filename = await read_validated_audio_upload(file, settings.max_upload_bytes)
    try:
        audio, sr = load_audio_bytes(raw, target_sr=TARGET_SAMPLE_RATE)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode audio '{filename}': {exc}") from exc

    cleaned, prep_meta = preprocess_audio(audio, sr=sr, apply_highpass=True, apply_denoise=denoise, normalize=True)
    feats = extract_utterance_features(cleaned, sr=sr, vad=services.asr.vad)
    # Downsampled waveform preview (up to 400 points) for UI rendering
    step = max(1, cleaned.size // 400)
    waveform_preview = cleaned[::step][:400].tolist()

    return {
        "filename": filename,
        "sample_rate": sr,
        "preprocessing": prep_meta,
        "vad": feats["vad"],
        "feature_dict": feats["feature_dict"],
        "waveform_preview": waveform_preview,
        "mfcc_preview": feats["mfcc_preview"],
        "mel_spectrogram_preview": feats["mel_spectrogram_preview"],
    }


@router.get("/api/asr/models")
def list_asr_models(services: ServiceContainer = Depends(get_services)) -> dict[str, Any]:
    return {"models": services.asr.list_models()}


@router.post("/api/asr/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    model_id: str = Form(default="faster-whisper"),
    language: str = Form(default="en"),
    denoise: bool = Form(default=False),
    apply_vad: bool = Form(default=True),
    reference_text: str = Form(default=""),
    settings: Settings = Depends(get_settings),
    services: ServiceContainer = Depends(get_services),
) -> dict[str, Any]:
    raw, filename = await read_validated_audio_upload(file, settings.max_upload_bytes)
    try:
        audio, sr = load_audio_bytes(raw, target_sr=TARGET_SAMPLE_RATE)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid audio file '{filename}': {exc}") from exc

    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(
                services.asr.transcribe,
                audio,
                sr,
                model_id=model_id,
                language=language,
                denoise=denoise,
                apply_vad=apply_vad,
                reference_text=reference_text or None,
            ),
            timeout=settings.voxai_request_timeout_s,
        )
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=504, detail="ASR transcription timed out.") from exc


@router.get("/api/tts/engines")
def list_tts_engines(services: ServiceContainer = Depends(get_services)) -> dict[str, Any]:
    return {"engines": services.tts.list_engines()}


@router.post("/api/tts/synthesize")
async def synthesize_speech(
    req: TTSRequest,
    settings: Settings = Depends(get_settings),
    services: ServiceContainer = Depends(get_services),
) -> dict[str, Any]:
    try:
        res = await asyncio.wait_for(
            asyncio.to_thread(
                services.tts.synthesize,
                req.text,
                engine=req.engine,
                voice=req.voice,
                language=req.language,
                speed=req.speed,
            ),
            timeout=settings.voxai_request_timeout_s,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    wav_bytes = res.pop("audio_wav_bytes", None)
    res["audio_base64"] = base64.b64encode(wav_bytes).decode("ascii") if wav_bytes else None
    return res


@router.post("/api/tts/synthesize-wav")
async def synthesize_wav_download(
    req: TTSRequest,
    services: ServiceContainer = Depends(get_services),
) -> Response:
    try:
        res = await asyncio.to_thread(
            services.tts.synthesize,
            req.text,
            engine=req.engine,
            voice=req.voice,
            language=req.language,
            speed=req.speed,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    wav_bytes = res.get("audio_wav_bytes")
    if not wav_bytes:
        raise HTTPException(status_code=400, detail="Selected engine does not produce server WAV bytes.")
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="voxai_tts.wav"'},
    )


@router.post("/api/duplex/turn")
async def duplex_text_or_voice_turn(
    req: DuplexTurnRequest,
    services: ServiceContainer = Depends(get_services),
) -> dict[str, Any]:
    return await services.engine_a.process_turn(
        session_id=req.session_id,
        user_text=req.user_text,
        tts_engine=req.tts_engine,
        tts_voice=req.tts_voice,
        language=req.language,
        llm_provider=req.llm_provider,
        duplex_mode=req.duplex_mode,
    )


@router.post("/api/duplex/voice-turn")
async def duplex_audio_turn(
    file: UploadFile = File(...),
    session_id: str = Form(default="default"),
    asr_model: str = Form(default="faster-whisper"),
    tts_engine: str = Form(default="browser"),
    tts_voice: str = Form(default="af_heart"),
    language: str = Form(default="en"),
    llm_provider: str = Form(default="auto"),
    duplex_mode: str = Form(default="cascaded_duplex"),
    assistant_was_speaking: bool = Form(default=False),
    settings: Settings = Depends(get_settings),
    services: ServiceContainer = Depends(get_services),
) -> dict[str, Any]:
    raw, filename = await read_validated_audio_upload(file, settings.max_upload_bytes)
    try:
        audio, sr = load_audio_bytes(raw, target_sr=TARGET_SAMPLE_RATE)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid audio '{filename}': {exc}") from exc

    try:
        return await services.engine_a.process_turn(
            session_id=session_id,
            audio=audio,
            sample_rate=sr,
            asr_model=asr_model,
            tts_engine=tts_engine,
            tts_voice=tts_voice,
            language=language,
            llm_provider=llm_provider,
            duplex_mode=duplex_mode,
            assistant_was_speaking=assistant_was_speaking,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/api/duplex/moshi/status")
def moshi_status(services: ServiceContainer = Depends(get_services)) -> dict[str, Any]:
    return services.engine_b.status()


@router.post("/api/duplex/moshi/probe")
def moshi_probe(services: ServiceContainer = Depends(get_services)) -> dict[str, Any]:
    return services.engine_b.run_synthetic_codec_step_probe()


@router.get("/api/ml/datasets")
def ml_datasets() -> dict[str, Any]:
    return {"datasets": list_datasets()}


@router.post("/api/ml/train")
async def ml_train(
    req: TrainRequest,
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    if settings.is_cloud_profile:
        raise HTTPException(
            status_code=503,
            detail="Live ML training is disabled in Profile A (512 MB cloud demo). View precomputed runs in Research Reports.",
        )
    from app.ml.trainers import train_classical_and_lstm

    try:
        return await asyncio.to_thread(
            train_classical_and_lstm,
            task=req.task,
            dataset_source=req.dataset_source,
            max_samples=req.max_samples,
            seed=req.seed,
            lstm_epochs=req.lstm_epochs,
            artifact_dir=settings.voxai_artifact_dir,
            mlflow_tracking_uri=settings.mlflow_tracking_uri,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/research/reports")
def get_research_reports(settings: Settings = Depends(get_settings)) -> dict[str, Any]:
    reports = load_saved_reports(settings.voxai_research_dir)
    return {"reports": reports, "count": len(reports)}


@router.get("/api/research/reports/{report_name}/download")
def download_research_report(
    report_name: str,
    fmt: str = Query(default="json", pattern="^(json|csv)$"),
    settings: Settings = Depends(get_settings),
) -> FileResponse:
    safe_name = Path(report_name).name
    target = Path(settings.voxai_research_dir) / "reports" / f"{safe_name}.{fmt}"
    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Report '{safe_name}.{fmt}' not found.")
    media = "text/csv" if fmt == "csv" else "application/json"
    return FileResponse(path=str(target), filename=target.name, media_type=media)


@router.post("/api/research/benchmark/asr")
async def trigger_asr_benchmark(
    req: BenchmarkASRRequest,
    settings: Settings = Depends(get_settings),
    services: ServiceContainer = Depends(get_services),
) -> dict[str, Any]:
    if settings.is_cloud_profile:
        raise HTTPException(status_code=503, detail="ASR benchmark execution is disabled in Profile A cloud mode.")
    return await asyncio.to_thread(
        run_asr_benchmark,
        services.asr,
        models=req.models,
        num_samples=req.num_samples,
        include_noisy=req.include_noisy,
        snr_db=req.snr_db,
        report_dir=Path(settings.voxai_research_dir) / "reports",
    )


@router.post("/api/research/benchmark/tts")
async def trigger_tts_benchmark(
    req: BenchmarkTTSRequest,
    settings: Settings = Depends(get_settings),
    services: ServiceContainer = Depends(get_services),
) -> dict[str, Any]:
    if settings.is_cloud_profile:
        raise HTTPException(status_code=503, detail="TTS benchmark execution is disabled in Profile A cloud mode.")
    return await asyncio.to_thread(
        run_tts_benchmark,
        services.tts,
        engines=req.engines,
        report_dir=Path(settings.voxai_research_dir) / "reports",
    )


@router.websocket("/ws/asr")
async def ws_realtime_asr(websocket: WebSocket) -> None:
    """Real-time microphone PCM16/WAV streaming transcription over WebSocket."""
    await websocket.accept()
    settings = get_settings()
    services = get_services(settings)
    pcm_buffer = bytearray()
    model_id = "faster-whisper"
    language = "en"

    try:
        while True:
            msg = await websocket.receive()
            if "text" in msg and msg["text"]:
                try:
                    ctrl = json.loads(msg["text"])
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "detail": "Invalid JSON control frame."})
                    continue
                action = ctrl.get("type")
                if action == "config":
                    model_id = str(ctrl.get("model_id", model_id))
                    language = str(ctrl.get("language", language))
                    await websocket.send_json({"type": "configured", "model_id": model_id, "language": language})
                elif action == "flush":
                    if not pcm_buffer:
                        await websocket.send_json({"type": "final", "text": "", "vad": None})
                        continue
                    audio = pcm16_to_float32(bytes(pcm_buffer))
                    pcm_buffer.clear()
                    try:
                        res = await asyncio.to_thread(
                            services.asr.transcribe,
                            audio,
                            TARGET_SAMPLE_RATE,
                            model_id=model_id,
                            language=language,
                            apply_vad=True,
                        )
                        await websocket.send_json({"type": "final", **res})
                    except Exception as exc:
                        await websocket.send_json({"type": "error", "detail": str(exc)})
            elif "bytes" in msg and msg["bytes"]:
                chunk = msg["bytes"]
                if len(pcm_buffer) + len(chunk) > settings.max_upload_bytes:
                    await websocket.send_json({"type": "error", "detail": "Audio stream buffer limit exceeded."})
                    pcm_buffer.clear()
                    continue
                pcm_buffer.extend(chunk)
                arr = pcm16_to_float32(chunk)
                prob = services.asr.vad.speech_probability_frame(arr[:512]) if arr.size >= 512 else 0.0
                await websocket.send_json({"type": "vad_level", "speech_probability": round(prob, 4), "buffered_bytes": len(pcm_buffer)})
    except WebSocketDisconnect:
        pass


@router.websocket("/ws/duplex/engine-a")
async def ws_duplex_engine_a(websocket: WebSocket) -> None:
    """Engine A streaming duplex WebSocket: accepts JSON/PCM16 audio and performs barge-in + turn replies."""
    await websocket.accept()
    settings = get_settings()
    services = get_services(settings)
    session_id = "ws_default"
    assistant_speaking = False
    pcm_buffer = bytearray()

    try:
        while True:
            msg = await websocket.receive()
            if "text" in msg and msg["text"]:
                data = json.loads(msg["text"])
                kind = data.get("type")
                if kind == "state":
                    session_id = str(data.get("session_id", session_id))
                    assistant_speaking = bool(data.get("assistant_speaking", assistant_speaking))
                    await websocket.send_json({"type": "state_ack", "assistant_speaking": assistant_speaking})
                elif kind == "text_turn":
                    res = await services.engine_a.process_turn(
                        session_id=session_id,
                        user_text=str(data.get("text", "")),
                        tts_engine=str(data.get("tts_engine", "browser")),
                        tts_voice=str(data.get("tts_voice", "af_heart")),
                        language=str(data.get("language", "en")),
                        llm_provider=str(data.get("llm_provider", "auto")),
                        duplex_mode=str(data.get("duplex_mode", "cascaded_duplex")),
                    )
                    await websocket.send_json({"type": "turn_response", **res})
                elif kind == "audio_commit":
                    if not pcm_buffer:
                        continue
                    arr = pcm16_to_float32(bytes(pcm_buffer))
                    pcm_buffer.clear()
                    res = await services.engine_a.process_turn(
                        session_id=session_id,
                        audio=arr,
                        asr_model=str(data.get("asr_model", "faster-whisper")),
                        tts_engine=str(data.get("tts_engine", "browser")),
                        tts_voice=str(data.get("tts_voice", "af_heart")),
                        language=str(data.get("language", "en")),
                        duplex_mode=str(data.get("duplex_mode", "cascaded_duplex")),
                        assistant_was_speaking=assistant_speaking,
                    )
                    await websocket.send_json({"type": "turn_response", **res})
            elif "bytes" in msg and msg["bytes"]:
                chunk = msg["bytes"]
                pcm_buffer.extend(chunk)
                arr = pcm16_to_float32(chunk)
                eval_res = services.engine_a.detector.evaluate_chunk(
                    arr,
                    sample_rate=TARGET_SAMPLE_RATE,
                    assistant_speaking=assistant_speaking,
                )
                if eval_res["barge_in_triggered"]:
                    assistant_speaking = False
                await websocket.send_json({"type": "duplex_telemetry", **eval_res})
    except WebSocketDisconnect:
        pass


@router.websocket("/ws/duplex/moshi")
async def ws_duplex_moshi_bridge(websocket: WebSocket) -> None:
    """Engine B Native Moshi WebSocket endpoint (bridges to remote GPU Moshi server if configured)."""
    await websocket.accept()
    settings = get_settings()
    services = get_services(settings)
    status_info = services.engine_b.status()

    if not settings.voxai_moshi_ws_url:
        await websocket.send_json(
            {
                "type": "unavailable",
                "detail": status_info["blocker_reason"],
                "status": status_info,
            }
        )
        await websocket.close(code=1008)
        return

    try:
        import websockets

        async with websockets.connect(settings.voxai_moshi_ws_url) as upstream:
            async def _client_to_upstream() -> None:
                while True:
                    msg = await websocket.receive()
                    if "bytes" in msg and msg["bytes"] is not None:
                        await upstream.send(msg["bytes"])
                    elif "text" in msg and msg["text"] is not None:
                        await upstream.send(msg["text"])

            async def _upstream_to_client() -> None:
                async for out in upstream:
                    if isinstance(out, bytes):
                        await websocket.send_bytes(out)
                    else:
                        await websocket.send_text(out)

            await asyncio.gather(_client_to_upstream(), _upstream_to_client())
    except Exception as exc:
        await websocket.send_json({"type": "error", "detail": f"Moshi upstream bridge error: {exc}"})
        await websocket.close(code=1011)
