"""CI-safe tests for speaker-independent ML dataset construction and model training."""

from __future__ import annotations

from pathlib import Path

from app.ml.datasets import (
    build_classification_dataset,
    generate_synthetic_calibration_samples,
    speaker_independent_split,
)
from app.ml.trainers import train_classical_and_lstm


def test_speaker_independent_split_has_zero_leakage() -> None:
    utterances = generate_synthetic_calibration_samples(num_speakers=10, samples_per_speaker=4, seed=7)
    ds = build_classification_dataset(utterances, task="interruption_detection", seed=7)
    splits = speaker_independent_split(ds["X_tabular"], ds["X_sequence"], ds["y"], ds["groups"], seed=7)

    train_spk = set(splits["train"][3].tolist())
    val_spk = set(splits["val"][3].tolist())
    test_spk = set(splits["test"][3].tolist())
    assert train_spk.isdisjoint(val_spk)
    assert train_spk.isdisjoint(test_spk)
    assert val_spk.isdisjoint(test_spk)


def test_train_classical_and_lstm_synthetic_ci(tmp_path: Path) -> None:
    mlflow_db = tmp_path / "mlflow.db"
    summary = train_classical_and_lstm(
        task="speech_activity",
        dataset_source="synthetic_ci",
        seed=42,
        lstm_epochs=2,
        artifact_dir=tmp_path / "artifacts",
        mlflow_tracking_uri=f"sqlite:///{mlflow_db.as_posix()}",
    )
    assert summary["split_sizes"]["speaker_independent"] is True
    model_names = {m["model"] for m in summary["models"]}
    assert {"logistic_regression", "random_forest"}.issubset(model_names)
    for m in summary["models"]:
        assert 0.0 <= m["test_metrics"]["accuracy"] <= 1.0
        assert Path(m["artifact_path"]).exists()
