"""Metrics, reports, and probability CSV helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .constants import CLASS_NAMES, EPS


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str] | None = None) -> dict:
    class_names = list(class_names or CLASS_NAMES)
    labels = list(range(len(class_names)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "report": classification_report(y_true, y_pred, labels=labels, target_names=class_names, digits=6, zero_division=0, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def save_metrics(metrics: dict, out_dir: str | Path, class_names: list[str] | None = None, summary_name: str = "metrics_summary.json") -> None:
    class_names = list(class_names or CLASS_NAMES)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics["report"]).transpose().to_csv(out_dir / "classification_report.csv")
    pd.DataFrame(metrics["confusion_matrix"], index=class_names, columns=class_names).to_csv(out_dir / "confusion_matrix.csv")
    pd.Series({k: metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1")}).to_json(out_dir / summary_name, indent=2)


def normalize_probabilities(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    return probs / np.clip(probs.sum(axis=1, keepdims=True), EPS, None)


def save_prediction_csv(
    path: str | Path,
    row_ids: Sequence[int] | np.ndarray,
    probs: np.ndarray,
    *,
    labels: Sequence[str] | np.ndarray | None = None,
    y_true: np.ndarray | None = None,
    y_pred: np.ndarray | None = None,
    class_names: list[str] | None = None,
) -> None:
    class_names = list(class_names or CLASS_NAMES)
    probs = normalize_probabilities(probs)
    pred = probs.argmax(axis=1).astype(np.int64) if y_pred is None else np.asarray(y_pred, dtype=np.int64)
    out = {
        "row_id": np.asarray(row_ids, dtype=np.int64),
        "prediction": [class_names[i] for i in pred],
        "confidence": probs[np.arange(len(pred)), pred],
    }
    if labels is not None:
        out["label"] = list(labels)
    elif y_true is not None:
        out["label"] = [class_names[i] for i in np.asarray(y_true, dtype=np.int64)]
    for idx, name in enumerate(class_names):
        out[f"prob_{name}"] = probs[:, idx]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(path, index=False)


def load_prediction_csv(path: str | Path, class_names: list[str] | None = None) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, list[str] | None]:
    class_names = list(class_names or CLASS_NAMES)
    frame = pd.read_csv(path)
    prob_cols = [f"prob_{name}" for name in class_names]
    missing = [col for col in ["row_id", *prob_cols] if col not in frame.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    probs = normalize_probabilities(frame[prob_cols].to_numpy(dtype=np.float64))
    labels = frame["label"].astype(str).tolist() if "label" in frame.columns else None
    y = None
    if labels is not None:
        label_to_idx = {name: idx for idx, name in enumerate(class_names)}
        y = np.array([label_to_idx[x] for x in labels], dtype=np.int64)
    return frame["row_id"].to_numpy(dtype=np.int64), y, probs, labels

