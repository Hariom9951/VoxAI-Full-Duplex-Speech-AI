"""Execute real local ASR, TTS, ML training, Whisper FT, and Duplex experiments and save CSV/JSON + plots."""
# ruff: noqa: E402

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

# Redirect Hugging Face / Torch caches to D: if available to preserve C: space
if Path("D:/").exists():
    os.environ.setdefault("HF_HOME", "D:/voxai_cache/huggingface")
    os.environ.setdefault("TORCH_HOME", "D:/voxai_cache/torch")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from app.asr.service import ASRService
from app.core.hardware import inspect_hardware
from app.duplex.engine_a import ModularDuplexEngineA
from app.duplex.engine_b_moshi import MoshiFullDuplexEngineB
from app.duplex.llm import ConversationalLLM
from app.ml.datasets import load_librispeech_samples
from app.ml.trainers import train_classical_and_lstm
from app.ml.whisper_finetune import run_whisper_finetuning
from app.research.benchmarks import (
    run_asr_benchmark,
    run_tts_benchmark,
    save_report_json_and_csv,
)
from app.tts.service import TTSService


def generate_charts(research_dir: Path) -> list[str]:
    plots_dir = research_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    reports_dir = research_dir / "reports"
    saved: list[str] = []

    asr_file = reports_dir / "asr_benchmark.json"
    if asr_file.exists():
        data = json.loads(asr_file.read_text(encoding="utf-8"))["results"]
        valid = [r for r in data if r.get("mean_wer") is not None]
        if valid:
            labels = [f"{r['model_id']}\n({r['condition']})" for r in valid]
            wers = [r["mean_wer"] * 100 for r in valid]
            lats = [r["mean_latency_ms"] for r in valid]

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
            ax1.bar(labels, wers, color="#3b82f6")
            ax1.set_title("ASR Word Error Rate (WER %)")
            ax1.set_ylabel("WER (%)")
            ax1.tick_params(axis="x", rotation=25)

            ax2.bar(labels, lats, color="#10b981")
            ax2.set_title("ASR Mean Inference Latency (ms)")
            ax2.set_ylabel("Latency (ms)")
            ax2.tick_params(axis="x", rotation=25)
            plt.tight_layout()
            p = plots_dir / "asr_comparison.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            saved.append(str(p))

    ml_file = reports_dir / "ml_classifiers_benchmark.json"
    if ml_file.exists():
        data = json.loads(ml_file.read_text(encoding="utf-8"))["results"]
        if data:
            labels = [f"{r['task']}\n{r['model']}" for r in data]
            f1s = [r["f1_score"] * 100 for r in data]
            accs = [r["accuracy"] * 100 for r in data]
            x = np.arange(len(labels))
            width = 0.35
            fig, ax = plt.subplots(figsize=(12, 4.8))
            ax.bar(x - width / 2, accs, width, label="Accuracy (%)", color="#10b981")
            ax.bar(x + width / 2, f1s, width, label="F1-Score (%)", color="#6366f1")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
            ax.set_ylim(0, 105)
            ax.set_title("ML Classifiers (Speaker-Independent Test Split)")
            ax.legend()
            plt.tight_layout()
            p = plots_dir / "ml_classifiers_comparison.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            saved.append(str(p))

    tts_file = reports_dir / "tts_benchmark.json"
    if tts_file.exists():
        data = json.loads(tts_file.read_text(encoding="utf-8"))["results"]
        valid = [r for r in data if r.get("mean_latency_ms") and r["engine"] != "browser"]
        if valid:
            labels = [r["engine"] for r in valid]
            lats = [r["mean_latency_ms"] for r in valid]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(labels, lats, color="#f59e0b")
            ax.set_title("TTS Mean Synthesis Latency (ms)")
            ax.set_ylabel("Latency (ms)")
            plt.tight_layout()
            p = plots_dir / "tts_comparison.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            saved.append(str(p))

    return saved


async def main() -> None:
    research_dir = PROJECT_ROOT / "research"
    reports_dir = research_dir / "reports"
    artifacts_dir = research_dir / "artifacts"
    mlflow_uri = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"

    print("1. Inspecting hardware...")
    hw = inspect_hardware()
    print(json.dumps(hw.to_dict(), indent=2))

    asr = ASRService(is_cloud_profile=False)
    tts = TTSService(is_cloud_profile=False)
    llm = ConversationalLLM()

    print("\n2. Running ASR Benchmark (Faster-Whisper, Whisper Tiny, Whisper Base, Wav2Vec2 | Clean vs 10dB Noisy)...")
    asr_res = run_asr_benchmark(
        asr,
        models=["faster-whisper", "whisper-tiny", "whisper-base", "wav2vec2"],
        num_samples=6,
        include_noisy=True,
        snr_db=10.0,
        report_dir=reports_dir,
    )
    print("ASR rows:", json.dumps(asr_res["results"], indent=2))

    print("\n3. Running TTS Benchmark (Kokoro, Piper, Browser)...")
    tts_res = run_tts_benchmark(
        tts,
        engines=["kokoro", "piper", "browser"],
        report_dir=reports_dir,
    )
    print("TTS rows:", json.dumps(tts_res["results"], indent=2))

    print("\n4. Running ML Classifier Benchmarks (LogReg, RandomForest, LSTM across 3 tasks)...")
    ml_rows = []
    for task in ("interruption_detection", "turn_taking", "speech_activity"):
        summary = train_classical_and_lstm(
            task=task,
            dataset_source="librispeech_multispeaker",
            max_samples=60,
            seed=42,
            lstm_epochs=12,
            artifact_dir=artifacts_dir,
            mlflow_tracking_uri=mlflow_uri,
        )
        for m in summary["models"]:
            tm = m["test_metrics"]
            ml_rows.append(
                {
                    "task": task,
                    "model": m["model"],
                    "accuracy": tm["accuracy"],
                    "precision": tm["precision"],
                    "recall": tm["recall"],
                    "f1_score": tm["f1_score"],
                    "confusion_matrix": json.dumps(tm["confusion_matrix"]),
                    "train_time_s": m["train_time_s"],
                    "mlflow_run_id": m["mlflow_run_id"],
                }
            )
    ml_payload = {
        "benchmark": "ml_classifiers_comparison",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "hf-internal-testing/librispeech_asr_dummy (73 utterances, speaker-independent split)",
        "hardware": hw.to_dict(),
        "results": ml_rows,
    }
    save_report_json_and_csv(reports_dir, "ml_classifiers_benchmark", ml_payload, ml_rows)
    print("ML rows:", json.dumps(ml_rows, indent=2))

    print("\n5. Running Whisper Tiny LoRA Fine-Tuning Experiment...")
    ft_report = run_whisper_finetuning(
        model_name="openai/whisper-tiny",
        max_samples=24,
        epochs=2,
        use_lora=True,
        artifact_dir=artifacts_dir / "whisper_ft",
    )
    ft_rows = [
        {
            "model": ft_report["model_name"],
            "stage": "pretrained",
            "mean_wer": ft_report["pretrained"]["mean_wer"],
            "mean_cer": ft_report["pretrained"]["mean_cer"],
            "num_samples": ft_report["pretrained"]["num_samples"],
            "train_time_s": 0.0,
        },
        {
            "model": ft_report["model_name"],
            "stage": "finetuned_lora" if ft_report["lora_applied"] else "finetuned_full",
            "mean_wer": ft_report["finetuned"]["mean_wer"],
            "mean_cer": ft_report["finetuned"]["mean_cer"],
            "num_samples": ft_report["finetuned"]["num_samples"],
            "train_time_s": ft_report["train_time_s"],
        },
    ]
    ft_payload = {
        "benchmark": "whisper_finetuning",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "details": ft_report,
        "results": ft_rows,
    }
    save_report_json_and_csv(reports_dir, "whisper_finetuning", ft_payload, ft_rows)
    print("Whisper FT:", json.dumps(ft_rows, indent=2))

    print("\n6. Running Half-Duplex vs Cascaded Duplex vs Native Moshi Comparison...")
    engine_a = ModularDuplexEngineA(asr=asr, tts=tts, llm=llm)
    engine_b = MoshiFullDuplexEngineB(mode="disabled", is_cloud_profile=False)
    sample = load_librispeech_samples(max_samples=1)[0]

    # Pick first working neural TTS or browser fallback
    tts_eng = "kokoro"
    try:
        tts.synthesize("hi", engine="kokoro")
    except Exception:
        tts_eng = "browser"

    half_res = await engine_a.process_turn(
        session_id="bench_half",
        audio=sample["audio"],
        asr_model="faster-whisper",
        tts_engine=tts_eng,
        duplex_mode="half_duplex",
    )
    casc_res = await engine_a.process_turn(
        session_id="bench_casc",
        audio=sample["audio"],
        asr_model="faster-whisper",
        tts_engine=tts_eng,
        duplex_mode="cascaded_duplex",
        assistant_was_speaking=True,
    )
    moshi_status = engine_b.status()
    duplex_rows = [
        {
            "engine": "Engine A (Half-Duplex Turn)",
            "status": "executed",
            "vad_barge_in_ms": half_res["latencies_ms"]["vad"],
            "asr_ms": half_res["latencies_ms"]["asr"],
            "llm_ms": half_res["latencies_ms"]["llm"],
            "tts_ms": half_res["latencies_ms"]["tts"],
            "total_e2e_ms": half_res["latencies_ms"]["total_e2e"],
            "simultaneous_listen_speak": False,
        },
        {
            "engine": "Engine A (Cascaded Duplex + Barge-In)",
            "status": "executed",
            "vad_barge_in_ms": casc_res["latencies_ms"]["vad"],
            "asr_ms": casc_res["latencies_ms"]["asr"],
            "llm_ms": casc_res["latencies_ms"]["llm"],
            "tts_ms": casc_res["latencies_ms"]["tts"],
            "total_e2e_ms": casc_res["latencies_ms"]["total_e2e"],
            "simultaneous_listen_speak": True,
        },
        {
            "engine": "Engine B (Native Kyutai Moshi 7B)",
            "status": "not_executed_hardware_gated",
            "vad_barge_in_ms": None,
            "asr_ms": None,
            "llm_ms": None,
            "tts_ms": None,
            "total_e2e_ms": None,
            "simultaneous_listen_speak": True,
        },
    ]
    duplex_payload = {
        "benchmark": "duplex_comparison",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "moshi_status": moshi_status,
        "results": duplex_rows,
    }
    save_report_json_and_csv(reports_dir, "duplex_comparison", duplex_payload, duplex_rows)

    plots = generate_charts(research_dir)
    print("\n7. Saved plots:", plots)


if __name__ == "__main__":
    asyncio.run(main())
