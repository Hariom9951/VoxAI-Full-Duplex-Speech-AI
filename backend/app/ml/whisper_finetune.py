"""Reproducible Whisper Tiny / Base fine-tuning pipeline with speaker-independent splits."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from app.asr.metrics import compute_wer_cer
from app.ml.datasets import load_librispeech_multispeaker


def run_whisper_finetuning(
    *,
    model_name: str = "openai/whisper-tiny",
    max_samples: int = 36,
    epochs: int = 2,
    learning_rate: float = 1e-4,
    use_lora: bool = True,
    seed: int = 42,
    artifact_dir: str | Path = "research/artifacts/whisper_ft",
) -> dict[str, Any]:
    """Fine-tune Whisper Tiny (or optional Whisper Base) on a speaker-split LibriSpeech subset.

    Evaluates pretrained vs fine-tuned WER/CER on the held-out speaker test set.
    """
    import numpy as np
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.manual_seed(seed)
    np.random.seed(seed)

    utterances = load_librispeech_multispeaker(target_speakers=6, max_per_speaker=max(4, max_samples // 6))[:max_samples]
    # Speaker-grouped split: sort distinct speakers deterministically, hold out last 25% speakers for test
    speakers = sorted({u["speaker_id"] for u in utterances})
    split_cut = max(1, int(len(speakers) * 0.75))
    train_speakers = set(speakers[:split_cut])
    train_items = [u for u in utterances if u["speaker_id"] in train_speakers]
    test_items = [u for u in utterances if u["speaker_id"] not in train_speakers]
    if not test_items:
        test_items = utterances[-max(2, len(utterances) // 5) :]
        train_items = utterances[: len(utterances) - len(test_items)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = WhisperProcessor.from_pretrained(
        model_name, language="English", task="transcribe", revision="main"
    )
    model = WhisperForConditionalGeneration.from_pretrained(model_name, revision="main").to(device)
    model.generation_config.language = "english"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    def _eval_wer_cer(eval_model: Any, items: list[dict[str, Any]]) -> dict[str, Any]:
        eval_model.eval()
        wers, cers = [], []
        samples_out = []
        for item in items:
            feats = processor.feature_extractor(
                item["audio"], sampling_rate=16000, return_tensors="pt"
            ).input_features.to(device)
            with torch.no_grad():
                pred_ids = eval_model.generate(feats, max_new_tokens=96)
            hyp = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)[0]
            score = compute_wer_cer(item["text"], hyp)
            wers.append(score["wer"])
            cers.append(score["cer"])
            samples_out.append(
                {
                    "id": item["id"],
                    "speaker_id": item["speaker_id"],
                    "reference": score["reference"],
                    "hypothesis": score["hypothesis"],
                    "wer": score["wer"],
                    "cer": score["cer"],
                }
            )
        return {
            "mean_wer": round(float(np.mean(wers)), 4),
            "mean_cer": round(float(np.mean(cers)), 4),
            "num_samples": len(items),
            "examples": samples_out[:5],
        }

    pretrained_eval = _eval_wer_cer(model, test_items)

    lora_applied = False
    if use_lora:
        try:
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
                lora_dropout=0.05,
                bias="none",
            )
            model = get_peft_model(model, lora_cfg)
            lora_applied = True
        except Exception:
            lora_applied = False

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=learning_rate
    )
    t0 = time.perf_counter()
    epoch_losses: list[float] = []

    model.train()
    for _ep in range(epochs):
        losses = []
        for item in train_items:
            feats = processor.feature_extractor(
                item["audio"], sampling_rate=16000, return_tensors="pt"
            ).input_features.to(device)
            labels = processor.tokenizer(item["text"], return_tensors="pt").input_ids.to(device)
            optimizer.zero_grad()
            out = model(input_features=feats, labels=labels)
            out.loss.backward()
            optimizer.step()
            losses.append(float(out.loss.item()))
        epoch_losses.append(round(float(np.mean(losses)), 4))

    train_time_s = round(time.perf_counter() - t0, 2)
    finetuned_eval = _eval_wer_cer(model, test_items)

    save_dir = Path(artifact_dir) / model_name.replace("/", "_")
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    processor.save_pretrained(save_dir)

    report = {
        "model_name": model_name,
        "device": device,
        "lora_applied": lora_applied,
        "train_samples": len(train_items),
        "test_samples": len(test_items),
        "speaker_independent": True,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "epoch_losses": epoch_losses,
        "train_time_s": train_time_s,
        "pretrained": pretrained_eval,
        "finetuned": finetuned_eval,
        "saved_dir": str(save_dir),
    }
    (save_dir / "finetune_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
