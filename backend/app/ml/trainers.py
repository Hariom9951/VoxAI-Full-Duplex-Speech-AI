"""Reproducible training pipelines for Logistic Regression, Random Forest, and LSTM."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.core.hardware import _has_module
from app.ml.datasets import (
    build_classification_dataset,
    generate_synthetic_calibration_samples,
    load_librispeech_multispeaker,
    load_librispeech_samples,
    speaker_independent_split,
)

logger = logging.getLogger(__name__)


def _compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def _log_mlflow_run(
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    artifact_paths: list[Path],
) -> str | None:
    if not _has_module("mlflow"):
        return None
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            for p in artifact_paths:
                if p.exists():
                    mlflow.log_artifact(str(p))
            return run.info.run_id
    except Exception as exc:
        logger.warning("MLflow logging failed: %s", exc)
        return None


def train_classical_and_lstm(
    *,
    task: str = "interruption_detection",
    dataset_source: str = "librispeech_dummy",
    max_samples: int = 73,
    seed: int = 42,
    lstm_epochs: int = 12,
    artifact_dir: str | Path = "research/artifacts",
    mlflow_tracking_uri: str = "sqlite:///./mlflow.db",
) -> dict[str, Any]:
    """Train Logistic Regression, Random Forest, and LSTM with speaker-independent splits."""
    out_dir = Path(artifact_dir) / task
    out_dir.mkdir(parents=True, exist_ok=True)

    if dataset_source == "librispeech_multispeaker":
        target_spk = max(6, min(10, max_samples // 8))
        utterances = load_librispeech_multispeaker(target_speakers=target_spk, max_per_speaker=10)
    elif dataset_source == "librispeech_dummy":
        utterances = load_librispeech_samples(max_samples=max_samples)
    elif dataset_source == "synthetic_ci":
        utterances = generate_synthetic_calibration_samples(seed=seed)
    else:
        raise ValueError(f"Unsupported dataset_source '{dataset_source}'.")

    ds = build_classification_dataset(utterances, task=task, seed=seed)
    n_distinct_speakers = len(set(ds["groups"].tolist()))
    is_speaker_independent = n_distinct_speakers >= 4
    effective_groups = (
        ds["groups"]
        if is_speaker_independent
        else np.array([f"utt_{i // 2}" for i in range(len(ds["y"]))])
    )
    splits = speaker_independent_split(
        ds["X_tabular"], ds["X_sequence"], ds["y"], effective_groups, seed=seed
    )
    X_tab_tr, X_seq_tr, y_tr, g_tr = splits["train"]
    X_tab_va, X_seq_va, y_va, _ = splits["val"]
    X_tab_te, X_seq_te, y_te, _ = splits["test"]

    results: list[dict[str, Any]] = []

    # 1. Logistic Regression with speaker-grouped CV hyperparameter tuning
    t0 = time.perf_counter()
    best_c = 1.0
    best_val_f1 = -1.0
    n_unique_spk = len(set(g_tr.tolist()))
    if n_unique_spk >= 2:
        cv = GroupKFold(n_splits=min(3, n_unique_spk))
        for c_val in (0.1, 1.0, 10.0):
            fold_f1s = []
            for f_tr, f_va in cv.split(X_tab_tr, y_tr, g_tr):
                pipe = Pipeline(
                    [("scaler", StandardScaler()), ("clf", LogisticRegression(C=c_val, max_iter=1000, random_state=seed))]
                )
                pipe.fit(X_tab_tr[f_tr], y_tr[f_tr])
                pred = pipe.predict(X_tab_tr[f_va])
                fold_f1s.append(f1_score(y_tr[f_va], pred, zero_division=0))
            mean_f1 = float(np.mean(fold_f1s))
            if mean_f1 > best_val_f1:
                best_val_f1 = mean_f1
                best_c = c_val

    lr_model = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(C=best_c, max_iter=1000, random_state=seed))]
    )
    lr_model.fit(X_tab_tr, y_tr)
    lr_val_metrics = _compute_classification_metrics(y_va, lr_model.predict(X_tab_va))
    lr_test_metrics = _compute_classification_metrics(y_te, lr_model.predict(X_tab_te))
    lr_train_s = round(time.perf_counter() - t0, 3)

    lr_path = out_dir / "logistic_regression.joblib"
    joblib.dump(lr_model, lr_path)
    lr_run_id = _log_mlflow_run(
        mlflow_tracking_uri,
        f"voxai-{task}",
        "logistic_regression",
        {"model": "LogisticRegression", "C": best_c, "dataset": dataset_source, "seed": seed},
        {
            "val_f1": lr_val_metrics["f1_score"],
            "test_accuracy": lr_test_metrics["accuracy"],
            "test_precision": lr_test_metrics["precision"],
            "test_recall": lr_test_metrics["recall"],
            "test_f1": lr_test_metrics["f1_score"],
        },
        [lr_path],
    )
    results.append(
        {
            "model": "logistic_regression",
            "best_params": {"C": best_c},
            "val_metrics": lr_val_metrics,
            "test_metrics": lr_test_metrics,
            "train_time_s": lr_train_s,
            "artifact_path": str(lr_path),
            "mlflow_run_id": lr_run_id,
        }
    )

    # 2. Random Forest with hyperparameter tuning
    t0 = time.perf_counter()
    best_rf_params = {"n_estimators": 100, "max_depth": 8}
    best_rf_f1 = -1.0
    for n_est in (50, 120):
        for depth in (4, 8, None):
            rf_cand = RandomForestClassifier(
                n_estimators=n_est, max_depth=depth, random_state=seed, n_jobs=-1
            )
            rf_cand.fit(X_tab_tr, y_tr)
            val_f1 = float(f1_score(y_va, rf_cand.predict(X_tab_va), zero_division=0))
            if val_f1 > best_rf_f1:
                best_rf_f1 = val_f1
                best_rf_params = {"n_estimators": n_est, "max_depth": depth}

    rf_model = RandomForestClassifier(random_state=seed, n_jobs=-1, **best_rf_params)
    rf_model.fit(X_tab_tr, y_tr)
    rf_val_metrics = _compute_classification_metrics(y_va, rf_model.predict(X_tab_va))
    rf_test_metrics = _compute_classification_metrics(y_te, rf_model.predict(X_tab_te))
    rf_train_s = round(time.perf_counter() - t0, 3)

    rf_path = out_dir / "random_forest.joblib"
    joblib.dump(rf_model, rf_path)
    rf_run_id = _log_mlflow_run(
        mlflow_tracking_uri,
        f"voxai-{task}",
        "random_forest",
        {"model": "RandomForest", **best_rf_params, "dataset": dataset_source, "seed": seed},
        {
            "val_f1": rf_val_metrics["f1_score"],
            "test_accuracy": rf_test_metrics["accuracy"],
            "test_precision": rf_test_metrics["precision"],
            "test_recall": rf_test_metrics["recall"],
            "test_f1": rf_test_metrics["f1_score"],
        },
        [rf_path],
    )
    results.append(
        {
            "model": "random_forest",
            "best_params": best_rf_params,
            "val_metrics": rf_val_metrics,
            "test_metrics": rf_test_metrics,
            "train_time_s": rf_train_s,
            "artifact_path": str(rf_path),
            "mlflow_run_id": rf_run_id,
        }
    )

    # 3. PyTorch LSTM sequence classifier (if torch installed)
    if _has_module("torch"):
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        from app.ml.models import AudioSequenceLSTM

        t0 = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Normalize sequence features per channel using training statistics
        seq_mean = X_seq_tr.mean(axis=(0, 1), keepdims=True)
        seq_std = X_seq_tr.std(axis=(0, 1), keepdims=True) + 1e-6
        X_seq_tr_n = (X_seq_tr - seq_mean) / seq_std
        X_seq_va_n = (X_seq_va - seq_mean) / seq_std
        X_seq_te_n = (X_seq_te - seq_mean) / seq_std

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_seq_tr_n), torch.from_numpy(y_tr)),
            batch_size=16,
            shuffle=True,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        lstm = AudioSequenceLSTM(input_dim=X_seq_tr.shape[2], hidden_dim=48, num_layers=2).to(device)
        opt = torch.optim.AdamW(lstm.parameters(), lr=2e-3, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()

        best_state = None
        best_lstm_val_f1 = -1.0
        for _epoch in range(lstm_epochs):
            lstm.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = loss_fn(lstm(xb), yb)
                loss.backward()
                opt.step()

            lstm.eval()
            with torch.no_grad():
                va_logits = lstm(torch.from_numpy(X_seq_va_n).to(device))
                va_pred = va_logits.argmax(dim=-1).cpu().numpy()
                va_f1 = float(f1_score(y_va, va_pred, zero_division=0))
                if va_f1 >= best_lstm_val_f1:
                    best_lstm_val_f1 = va_f1
                    best_state = {k: v.cpu().clone() for k, v in lstm.state_dict().items()}

        if best_state is not None:
            lstm.load_state_dict(best_state)
        lstm.eval()
        with torch.no_grad():
            va_pred = lstm(torch.from_numpy(X_seq_va_n).to(device)).argmax(dim=-1).cpu().numpy()
            te_pred = lstm(torch.from_numpy(X_seq_te_n).to(device)).argmax(dim=-1).cpu().numpy()

        lstm_val_metrics = _compute_classification_metrics(y_va, va_pred)
        lstm_test_metrics = _compute_classification_metrics(y_te, te_pred)
        lstm_train_s = round(time.perf_counter() - t0, 3)

        lstm_path = out_dir / "lstm_classifier.pt"
        torch.save(
            {
                "state_dict": lstm.state_dict(),
                "input_dim": int(X_seq_tr.shape[2]),
                "hidden_dim": 48,
                "num_layers": 2,
                "seq_mean": seq_mean,
                "seq_std": seq_std,
                "class_names": ds["class_names"],
            },
            lstm_path,
        )
        lstm_run_id = _log_mlflow_run(
            mlflow_tracking_uri,
            f"voxai-{task}",
            "lstm_sequence_classifier",
            {"model": "AudioSequenceLSTM", "epochs": lstm_epochs, "hidden_dim": 48, "dataset": dataset_source, "seed": seed},
            {
                "val_f1": lstm_val_metrics["f1_score"],
                "test_accuracy": lstm_test_metrics["accuracy"],
                "test_precision": lstm_test_metrics["precision"],
                "test_recall": lstm_test_metrics["recall"],
                "test_f1": lstm_test_metrics["f1_score"],
            },
            [lstm_path],
        )
        results.append(
            {
                "model": "lstm_sequence_classifier",
                "best_params": {"epochs": lstm_epochs, "hidden_dim": 48, "num_layers": 2, "device": device},
                "val_metrics": lstm_val_metrics,
                "test_metrics": lstm_test_metrics,
                "train_time_s": lstm_train_s,
                "artifact_path": str(lstm_path),
                "mlflow_run_id": lstm_run_id,
            }
        )

    summary = {
        "task": task,
        "dataset_source": dataset_source,
        "class_names": ds["class_names"],
        "split_sizes": {
            "train": int(len(y_tr)),
            "val": int(len(y_va)),
            "test": int(len(y_te)),
            "distinct_speakers": n_distinct_speakers,
            "speaker_independent": is_speaker_independent,
        },
        "models": results,
    }
    summary_path = out_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
