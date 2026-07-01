#!/usr/bin/env python
"""Fuse cached prediction CSVs with validation-tuned calibration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from wafer_defect.constants import CLASS_NAMES, CLASS_TO_IDX
from wafer_defect.ensemble import calibrate_prob_list, fit_temperatures, search_weights, weighted_average
from wafer_defect.metrics import compute_metrics, save_metrics
from wafer_defect.utils import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-predictions", nargs="+", required=True, help="name=path pairs for validation CSVs.")
    parser.add_argument("--test-predictions", nargs="+", required=True, help="name=path pairs for test CSVs.")
    parser.add_argument("--out-dir", default="outputs/fused_predictions")
    parser.add_argument("--metric", choices=["accuracy", "macro_f1", "weighted_f1"], default="weighted_f1")
    parser.add_argument("--weight-samples", type=int, default=20000)
    parser.add_argument("--weight-grid-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibrate-temperature", action="store_true")
    parser.add_argument("--temperature-min", type=float, default=0.35)
    parser.add_argument("--temperature-max", type=float, default=5.0)
    parser.add_argument("--temperature-steps", type=int, default=91)
    parser.add_argument("--search-bias", action="store_true")
    parser.add_argument("--bias-min", type=float, default=-0.8)
    parser.add_argument("--bias-max", type=float, default=0.8)
    parser.add_argument("--bias-steps", type=int, default=33)
    parser.add_argument("--bias-rounds", type=int, default=3)
    return parser.parse_args()


def project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def parse_named_paths(raw_items: list[str]) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    for raw in raw_items:
        if "=" in raw:
            name, path = raw.split("=", 1)
            name = name.strip()
        else:
            path = raw
            name = Path(path).parents[1].name if Path(path).name == "predictions.csv" else Path(path).stem
        if not name:
            raise ValueError(f"Missing source name in '{raw}'.")
        items.append((name, project_path(path)))
    return items


def load_prediction_set(items: list[tuple[str, Path]]) -> tuple[list[str], np.ndarray, np.ndarray, list[np.ndarray]]:
    row_ids: np.ndarray | None = None
    y_true: np.ndarray | None = None
    labels: np.ndarray | None = None
    names: list[str] = []
    probs: list[np.ndarray] = []
    prob_cols = [f"prob_{name}" for name in CLASS_NAMES]

    for name, path in items:
        frame = pd.read_csv(path)
        missing = [col for col in ["row_id", "label", *prob_cols] if col not in frame.columns]
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        current_rows = frame["row_id"].to_numpy()
        current_labels = frame["label"].astype(str).to_numpy()
        current_y = np.array([CLASS_TO_IDX[label] for label in current_labels], dtype=np.int64)
        if row_ids is None:
            row_ids = current_rows
            labels = current_labels
            y_true = current_y
        elif not np.array_equal(current_rows, row_ids) or not np.array_equal(current_y, y_true):
            raise RuntimeError(f"{path} does not match row_id/label order from the first source.")
        names.append(name)
        probs.append(frame[prob_cols].to_numpy(dtype=np.float32))

    if row_ids is None or y_true is None or labels is None:
        raise ValueError("No prediction CSVs were provided.")
    return names, row_ids, y_true, probs


def metric_score(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    return float(compute_metrics(y_true, y_pred, list(CLASS_NAMES))[metric])


def apply_bias(probs: np.ndarray, bias: np.ndarray) -> np.ndarray:
    logits = np.log(np.clip(probs, 1.0e-12, 1.0)) + bias[None, :]
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)


def search_class_biases(
    probs: np.ndarray,
    y_true: np.ndarray,
    metric: str,
    bias_min: float,
    bias_max: float,
    bias_steps: int,
    rounds: int,
) -> tuple[np.ndarray, float]:
    """Greedy coordinate search over per-class log-probability offsets."""

    grid = np.linspace(float(bias_min), float(bias_max), max(2, int(bias_steps)))
    bias = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    best_score = metric_score(y_true, probs.argmax(axis=1), metric)

    for _ in range(max(1, int(rounds))):
        improved = False
        for class_index in range(len(CLASS_NAMES)):
            local_best_value = bias[class_index]
            local_best_score = best_score
            for value in grid:
                candidate = bias.copy()
                candidate[class_index] = float(value)
                pred = apply_bias(probs, candidate).argmax(axis=1)
                score = metric_score(y_true, pred, metric)
                if score > local_best_score:
                    local_best_score = score
                    local_best_value = float(value)
            if local_best_score > best_score:
                bias[class_index] = local_best_value
                best_score = local_best_score
                improved = True
        if not improved:
            break
    return bias, best_score


def search_two_source_grid(
    probs: list[np.ndarray],
    y_true: np.ndarray,
    metric: str,
    steps: int,
) -> tuple[np.ndarray, float]:
    if len(probs) != 2:
        raise ValueError("Two-source grid search requires exactly two probability arrays.")
    steps = max(2, int(steps))
    grid = np.linspace(0.0, 1.0, steps)
    best_weight = np.array([1.0, 0.0], dtype=np.float64)
    best_score = -1.0

    if metric == "accuracy":
        stack = np.stack(probs, axis=0).astype(np.float32)
        for start in range(0, len(grid), 256):
            w0 = grid[start : start + 256].astype(np.float32)
            weights = np.stack([w0, 1.0 - w0], axis=1)
            ens = np.einsum("sm,mnc->snc", weights, stack, optimize=True)
            preds = ens.argmax(axis=2)
            scores = (preds == y_true[None, :]).mean(axis=1)
            index = int(scores.argmax())
            if float(scores[index]) > best_score:
                best_score = float(scores[index])
                best_weight = weights[index].astype(np.float64)
        return best_weight / best_weight.sum(), best_score

    for value in grid:
        weights = np.array([value, 1.0 - value], dtype=np.float64)
        pred = weighted_average(probs, weights).argmax(axis=1)
        score = metric_score(y_true, pred, metric)
        if score > best_score:
            best_score = score
            best_weight = weights
    return best_weight / best_weight.sum(), best_score


def save_predictions(
    path: Path,
    row_ids: np.ndarray,
    y_true: np.ndarray,
    probs: np.ndarray,
) -> None:
    pred = probs.argmax(axis=1)
    output = pd.DataFrame(
        {
            "row_id": row_ids,
            "label": [CLASS_NAMES[index] for index in y_true],
            "prediction": [CLASS_NAMES[index] for index in pred],
            "confidence": probs.max(axis=1),
        }
    )
    for index, name in enumerate(CLASS_NAMES):
        output[f"prob_{name}"] = probs[:, index]
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    val_items = parse_named_paths(args.val_predictions)
    test_items = parse_named_paths(args.test_predictions)
    val_names, _, val_y, val_probs = load_prediction_set(val_items)
    test_names, test_rows, test_y, test_probs = load_prediction_set(test_items)
    if val_names != test_names:
        raise RuntimeError("Validation and test sources must have the same names and order.")

    temperatures = [1.0] * len(val_probs)
    temperature_summary: dict[str, dict[str, float]] = {}
    if args.calibrate_temperature:
        temperatures, temperature_summary = fit_temperatures(
            val_probs,
            val_y,
            val_names,
            min_temp=float(args.temperature_min),
            max_temp=float(args.temperature_max),
            steps=int(args.temperature_steps),
        )
        val_probs = calibrate_prob_list(val_probs, temperatures)
        test_probs = calibrate_prob_list(test_probs, temperatures)

    if int(args.weight_grid_steps) > 0:
        weights, weight_score = search_two_source_grid(
            val_probs,
            val_y,
            str(args.metric),
            steps=int(args.weight_grid_steps),
        )
    else:
        weights, weight_score = search_weights(
            val_probs,
            val_y,
            list(CLASS_NAMES),
            metric=str(args.metric),
            samples=int(args.weight_samples),
            seed=int(args.seed),
        )
    val_ensemble = weighted_average(val_probs, weights)
    test_ensemble = weighted_average(test_probs, weights)

    bias = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    bias_score = metric_score(val_y, val_ensemble.argmax(axis=1), str(args.metric))
    if args.search_bias:
        bias, bias_score = search_class_biases(
            val_ensemble,
            val_y,
            str(args.metric),
            bias_min=float(args.bias_min),
            bias_max=float(args.bias_max),
            bias_steps=int(args.bias_steps),
            rounds=int(args.bias_rounds),
        )
        val_ensemble = apply_bias(val_ensemble, bias)
        test_ensemble = apply_bias(test_ensemble, bias)

    metrics = compute_metrics(test_y, test_ensemble.argmax(axis=1), list(CLASS_NAMES))
    out_dir = project_path(args.out_dir) / "test"
    save_metrics(metrics, out_dir, list(CLASS_NAMES))
    save_predictions(out_dir / "predictions.csv", test_rows, test_y, test_ensemble)
    save_json(
        {
            "sources": val_names,
            "metric": args.metric,
            "weights": {name: float(weight) for name, weight in zip(val_names, weights.tolist())},
            "weight_grid_steps": int(args.weight_grid_steps),
            "weight_search_score": float(weight_score),
            "temperature_calibration": bool(args.calibrate_temperature),
            "temperatures": {name: float(temp) for name, temp in zip(val_names, temperatures)},
            "temperature_summary": temperature_summary,
            "class_bias": {name: float(value) for name, value in zip(CLASS_NAMES, bias.tolist())},
            "bias_search": bool(args.search_bias),
            "bias_search_score": float(bias_score),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        },
        out_dir / "ensemble_summary.json",
    )
    print(
        f"test fused accuracy={metrics['accuracy']:.5f}, "
        f"macro_f1={metrics['macro_f1']:.5f}, weighted_f1={metrics['weighted_f1']:.5f}"
    )
    print("Weights:", {name: round(float(weight), 4) for name, weight in zip(val_names, weights.tolist())})
    if args.search_bias:
        print("Class bias:", {name: round(float(value), 3) for name, value in zip(CLASS_NAMES, bias.tolist())})


if __name__ == "__main__":
    main()
