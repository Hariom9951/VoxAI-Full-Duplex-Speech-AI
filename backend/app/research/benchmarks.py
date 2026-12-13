"""Real experimental benchmark runners and JSON/CSV report storage."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from app.asr.metrics import compute_wer_cer
from app.asr.service import ASRService
from app.core.hardware import inspect_hardware
from app.ml.datasets import load_librispeech_samples
from app.tts.service import TTSService


def add_controlled_noise(audio: np.ndarray, snr_db: float = 10.0, seed: int = 42) -> np.ndarray:
    """Mix white/pink Gaussian noise at a target SNR in dB for clean vs noisy experiments."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(audio, dtype=np.float32)
    sig_power = float(np.mean(arr * arr)) + 1e-12
    noise = rng.standard_normal(arr.size).astype(np.float32)
    noise_power = float(np.mean(noise * noise)) + 1e-12
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scaled_noise = noise * np.sqrt(target_noise_power / noise_power)
    return np.clip(arr + scaled_noise, -1.0, 1.0).astype(np.float32)


def save_report_json_and_csv(
    report_dir: Path,
    stem: str,
    payload: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, str]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / f"{stem}.json"
    csv_path = report_dir / f"{stem}.csv"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_text("", encoding="utf-8")

    return {"json": str(json_path), "csv": str(csv_path)}


def run_asr_benchmark(
    asr_service: ASRService,
    *,
    models: list[str] | None = None,
    num_samples: int = 8,
    include_noisy: bool = True,
    snr_db: float = 10.0,
    report_dir: str | Path = "research/reports",
) -> dict[str, Any]:
    """Run real ASR benchmark across selected models on LibriSpeech clean (and optional noisy) subsets."""
    models_to_run = models or ["faster-whisper", "whisper-tiny", "whisper-base", "wav2vec2"]
    samples = load_librispeech_samples(max_samples=num_samples)
    hw = inspect_hardware()
    rows: list[dict[str, Any]] = []

    conditions = ["clean", f"noisy_{int(snr_db)}db"] if include_noisy else ["clean"]
    for model_id in models_to_run:
        for cond in conditions:
            wers, cers, latencies, rtfs, rss_vals = [], [], [], [], []
            status = "executed"
            error_msg = ""
            for s in samples:
                audio = s["audio"] if cond == "clean" else add_controlled_noise(s["audio"], snr_db=snr_db)
                try:
                    out = asr_service.transcribe(
                        audio,
                        sample_rate=s["sample_rate"],
                        model_id=model_id,
                        language="en",
                        denoise=False,
                        apply_vad=True,
                        reference_text=s["text"],
                    )
                    m = out["metrics"] or compute_wer_cer(s["text"], out["text"])
                    wers.append(m["wer"])
                    cers.append(m["cer"])
                    latencies.append(out["inference_latency_ms"])
                    rtfs.append(out["real_time_factor"])
                    if out["memory_rss_mb"] is not None:
                        rss_vals.append(out["memory_rss_mb"])
                except Exception as exc:
                    status = "failed_or_unavailable"
                    error_msg = str(exc)
                    break

            rows.append(
                {
                    "model_id": model_id,
                    "condition": cond,
                    "device": "cuda" if hw.cuda_available else "cpu",
                    "status": status,
                    "num_samples": len(wers),
                    "mean_wer": round(float(np.mean(wers)), 4) if wers else None,
                    "mean_cer": round(float(np.mean(cers)), 4) if cers else None,
                    "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else None,
                    "mean_rtf": round(float(np.mean(rtfs)), 4) if rtfs else None,
                    "max_rss_mb": round(float(np.max(rss_vals)), 2) if rss_vals else None,
                    "error": error_msg,
                }
            )

    payload = {
        "benchmark": "asr_comparison",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "hf-internal-testing/librispeech_asr_dummy (validation)",
        "hardware": hw.to_dict(),
        "results": rows,
    }
    paths = save_report_json_and_csv(Path(report_dir), "asr_benchmark", payload, rows)
    payload["files"] = paths
    return payload


def run_tts_benchmark(
    tts_service: TTSService,
    *,
    engines: list[str] | None = None,
    prompts: list[str] | None = None,
    report_dir: str | Path = "research/reports",
) -> dict[str, Any]:
    """Run real TTS synthesis latency and RTF benchmark across available engines."""
    test_prompts = prompts or [
        "Welcome to VoxAI, a full-duplex speech research platform.",
        "Voice activity detection and barge-in handling enable natural conversational turn-taking.",
    ]
    engines_to_run = engines or ["kokoro", "piper", "browser"]
    hw = inspect_hardware()
    rows: list[dict[str, Any]] = []

    for eng in engines_to_run:
        if eng == "browser":
            rows.append(
                {
                    "engine": "browser",
                    "status": "client_side_only",
                    "num_prompts": len(test_prompts),
                    "mean_latency_ms": 0.0,
                    "mean_first_chunk_ms": 0.0,
                    "mean_audio_duration_s": None,
                    "mean_rtf": None,
                    "max_rss_mb": hw.process_rss_mb,
                    "notes": "Synthesized in browser via Web Speech API; server overhead 0 ms.",
                }
            )
            continue

        lats, firsts, durs, rtfs, rss_vals = [], [], [], [], []
        status = "executed"
        note = ""
        voice = "af_heart" if eng == "kokoro" else "en_US-lessac-medium"
        for text in test_prompts:
            try:
                res = tts_service.synthesize(text, engine=eng, voice=voice, language="en-us")
                lats.append(res["inference_latency_ms"])
                firsts.append(res["first_chunk_latency_ms"])
                durs.append(res["audio_duration_s"])
                rtfs.append(res["real_time_factor"])
                if res["memory_rss_mb"] is not None:
                    rss_vals.append(res["memory_rss_mb"])
            except Exception as exc:
                status = "not_installed_or_unavailable"
                note = str(exc)
                break

        rows.append(
            {
                "engine": eng,
                "status": status,
                "num_prompts": len(lats),
                "mean_latency_ms": round(float(np.mean(lats)), 2) if lats else None,
                "mean_first_chunk_ms": round(float(np.mean(firsts)), 2) if firsts else None,
                "mean_audio_duration_s": round(float(np.mean(durs)), 3) if durs else None,
                "mean_rtf": round(float(np.mean(rtfs)), 4) if rtfs else None,
                "max_rss_mb": round(float(np.max(rss_vals)), 2) if rss_vals else None,
                "notes": note,
            }
        )

    payload = {
        "benchmark": "tts_comparison",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw.to_dict(),
        "results": rows,
    }
    paths = save_report_json_and_csv(Path(report_dir), "tts_benchmark", payload, rows)
    payload["files"] = paths
    return payload


def load_saved_reports(research_dir: str | Path) -> dict[str, Any]:
    """Load real saved JSON reports from research/reports/ without fabricating defaults."""
    reports_path = Path(research_dir) / "reports"
    loaded: dict[str, Any] = {}
    if reports_path.exists():
        for fp in sorted(reports_path.glob("*.json")):
            try:
                loaded[fp.stem] = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                pass
    return loaded
