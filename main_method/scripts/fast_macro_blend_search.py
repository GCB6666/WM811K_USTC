#!/usr/bin/env python
"""Fast exploratory Macro-F1 blend search over existing prediction CSVs.

This script is intentionally separate from the locked course report. It uses
development OOF rows to select blend weights, class bias, and a few pair rules,
then applies the selected decision once to the sealed holdout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


CLASS_NAMES = [
    "none",
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
PROB_COLS = [f"prob_{name}" for name in CLASS_NAMES]
EPS = 1.0e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="outputs/course_cnn_aux_v1")
    parser.add_argument("--sources", default="all")
    parser.add_argument("--analysis-name", default="fast_macro_blend_search")
    parser.add_argument("--samples", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260628)
    parser.add_argument("--accuracy-floor", type=float, default=0.98)
    parser.add_argument("--bias-rounds", type=int, default=5)
    parser.add_argument("--bias-span", type=float, default=0.65)
    parser.add_argument("--bias-steps", type=int, default=81)
    parser.add_argument("--pair-rules", type=int, default=3)
    parser.add_argument("--pair-steps", type=int, default=101)
    parser.add_argument("--pair-min-count", type=int, default=6)
    return parser.parse_args()


def normalize(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    return probs / np.clip(probs.sum(axis=1, keepdims=True), EPS, None)


def discover_sources(root: Path, raw: str) -> list[str]:
    if raw.strip() != "all":
        return [item.strip() for item in raw.split(",") if item.strip()]
    return sorted([p.name for p in (root / "oof").iterdir() if p.is_dir() and list(p.glob("fold_*/predictions.csv"))])


def load_oof_source(root: Path, source: str) -> tuple[np.ndarray, np.ndarray]:
    frames = [pd.read_csv(path) for path in sorted((root / "oof" / source).glob("fold_*/predictions.csv"))]
    if not frames:
        raise FileNotFoundError(f"No OOF predictions for {source}")
    frame = pd.concat(frames, ignore_index=True).drop_duplicates("row_id").sort_values("row_id")
    return frame["row_id"].to_numpy(dtype=np.int64), normalize(frame[PROB_COLS].to_numpy(dtype=np.float64))


def load_holdout_source(root: Path, source: str) -> tuple[np.ndarray, np.ndarray]:
    path = root / "holdout" / source / "predictions.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path).sort_values("row_id").reset_index(drop=True)
    return frame["row_id"].to_numpy(dtype=np.int64), normalize(frame[PROB_COLS].to_numpy(dtype=np.float64))


def metric_from_cm(cm: np.ndarray) -> dict[str, float]:
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    true_count = cm.sum(axis=-1)
    pred_count = cm.sum(axis=-2)
    precision = np.divide(tp, pred_count, out=np.zeros_like(tp), where=pred_count > 0)
    recall = np.divide(tp, true_count, out=np.zeros_like(tp), where=true_count > 0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    total = np.maximum(cm.sum(axis=(-2, -1)), 1.0)
    accuracy = tp.sum(axis=-1) / total
    weighted = (f1 * true_count).sum(axis=-1) / np.maximum(true_count.sum(axis=-1), 1.0)
    return {
        "accuracy": float(np.asarray(accuracy).reshape(-1)[0]),
        "macro_f1": float(np.asarray(f1.mean(axis=-1)).reshape(-1)[0]),
        "weighted_f1": float(np.asarray(weighted).reshape(-1)[0]),
    }


def batch_confusion(y_true: np.ndarray, preds: np.ndarray) -> np.ndarray:
    preds = np.asarray(preds, dtype=np.int64)
    if preds.ndim == 1:
        codes = y_true * len(CLASS_NAMES) + preds
        return np.bincount(codes, minlength=len(CLASS_NAMES) ** 2).reshape(len(CLASS_NAMES), len(CLASS_NAMES))
    batch = preds.shape[0]
    offsets = np.arange(batch, dtype=np.int64)[:, None] * (len(CLASS_NAMES) ** 2)
    codes = offsets + y_true[None, :] * len(CLASS_NAMES) + preds
    return np.bincount(codes.ravel(), minlength=batch * len(CLASS_NAMES) ** 2).reshape(batch, len(CLASS_NAMES), len(CLASS_NAMES))


def batch_metrics(y_true: np.ndarray, preds: np.ndarray) -> list[dict[str, float]]:
    cms = batch_confusion(y_true, preds)
    if cms.ndim == 2:
        return [metric_from_cm(cms)]
    out = []
    for cm in cms:
        out.append(metric_from_cm(cm))
    return out


def rank_tuple(metrics: dict[str, float], accuracy_floor: float) -> tuple[int, float, float, float]:
    if metrics["accuracy"] >= accuracy_floor:
        return (1, metrics["macro_f1"], metrics["accuracy"], metrics["weighted_f1"])
    return (0, metrics["accuracy"], metrics["macro_f1"], metrics["weighted_f1"])


def blended_probs(stack: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return normalize(np.einsum("m,mnc->nc", weights.astype(np.float64), stack, optimize=True))


def random_weights(rng: np.random.Generator, count: int, source_count: int, anchors: list[np.ndarray]) -> np.ndarray:
    blocks: list[np.ndarray] = [np.eye(source_count), np.full((1, source_count), 1.0 / source_count)]
    if count > 0:
        blocks.append(rng.dirichlet(np.ones(source_count), size=count))
    for anchor in anchors:
        anchor = np.asarray(anchor, dtype=np.float64)
        if anchor.size != source_count:
            continue
        anchor = np.clip(anchor, 0.0, None)
        anchor = anchor / max(float(anchor.sum()), EPS)
        blocks.append(anchor[None, :])
        local_count = max(64, min(512, max(1, count // 8)))
        for scale in (0.01, 0.02, 0.04, 0.08):
            noise = rng.normal(0.0, scale, size=(local_count, source_count))
            local = np.clip(anchor[None, :] + noise, 0.0, None)
            local = local / np.clip(local.sum(axis=1, keepdims=True), EPS, None)
            blocks.append(local)
    weights = np.vstack(blocks)
    return np.unique(np.round(weights, 10), axis=0)


def anchor_weights(source_names: list[str]) -> list[np.ndarray]:
    known: dict[str, float] = {
        "geometry_extratrees_f77_fast": 0.21013123859281846,
        "geometry_lgbm_f77_fast": 0.2862838410452975,
        "round1_swin_l_224_maxacc_fast_seed42": 0.473584920361884,
        "round2_wafer_cnn_128_aux_seed42": 0.03,
        "round2_wafer_cnn_128_aux_seed42_tta8": 0.03,
        "geometry_lgbm_f77_fast_pseudo_w0.25": 0.2662838410452975,
        "geometry_extratrees_f77_fast_pseudo_w0.25": 0.22513123859281847,
    }
    anchors: list[np.ndarray] = []
    base = np.array([known.get(name, 0.0) for name in source_names], dtype=np.float64)
    if base.sum() > 0:
        anchors.append(base / base.sum())
    if "round2_wafer_cnn_128_aux_seed42" in source_names and "round2_wafer_cnn_128_aux_seed42_tta8" in source_names:
        swapped = base.copy()
        i = source_names.index("round2_wafer_cnn_128_aux_seed42")
        j = source_names.index("round2_wafer_cnn_128_aux_seed42_tta8")
        swapped[j] += swapped[i]
        swapped[i] = 0.0
        if swapped.sum() > 0:
            anchors.append(swapped / swapped.sum())
    return anchors


def search_weights(
    stack: np.ndarray,
    y_true: np.ndarray,
    source_names: list[str],
    samples: int,
    batch_size: int,
    seed: int,
    accuracy_floor: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    rng = np.random.default_rng(seed)
    weights = random_weights(rng, int(samples), len(source_names), anchor_weights(source_names))
    best_weights = weights[0]
    best_probs = blended_probs(stack, best_weights)
    best_metrics = batch_metrics(y_true, best_probs.argmax(axis=1))[0]
    for start in range(0, len(weights), int(batch_size)):
        batch = weights[start : start + int(batch_size)]
        probs = np.einsum("bm,mnc->bnc", batch.astype(np.float64), stack, optimize=True)
        probs = probs / np.clip(probs.sum(axis=2, keepdims=True), EPS, None)
        preds = probs.argmax(axis=2)
        for offset, metrics in enumerate(batch_metrics(y_true, preds)):
            if rank_tuple(metrics, accuracy_floor) > rank_tuple(best_metrics, accuracy_floor):
                best_metrics = metrics
                best_weights = batch[offset].copy()
                best_probs = probs[offset].copy()
    return best_weights, best_probs, best_metrics


def softmax_from_scores(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return normalize(exp)


def search_bias(
    probs: np.ndarray,
    y_true: np.ndarray,
    rounds: int,
    span: float,
    steps: int,
    accuracy_floor: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    scores = np.log(np.clip(probs, EPS, 1.0))
    bias = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    best_probs = softmax_from_scores(scores)
    best_metrics = batch_metrics(y_true, best_probs.argmax(axis=1))[0]
    current_span = float(span)
    for _ in range(max(1, int(rounds))):
        changed = False
        grid = np.linspace(-current_span, current_span, max(3, int(steps)))
        for class_index in range(len(CLASS_NAMES)):
            trial_biases = np.repeat(bias[None, :], len(grid), axis=0)
            trial_biases[:, class_index] += grid
            trial_preds = (scores[None, :, :] + trial_biases[:, None, :]).argmax(axis=2)
            metrics_list = batch_metrics(y_true, trial_preds)
            local_best = best_metrics
            local_bias = bias.copy()
            for idx, metrics in enumerate(metrics_list):
                if rank_tuple(metrics, accuracy_floor) > rank_tuple(local_best, accuracy_floor):
                    local_best = metrics
                    local_bias = trial_biases[idx].copy()
            if rank_tuple(local_best, accuracy_floor) > rank_tuple(best_metrics, accuracy_floor):
                best_metrics = local_best
                bias = local_bias
                best_probs = softmax_from_scores(scores + bias[None, :])
                changed = True
        current_span *= 0.5
        if not changed and current_span < 0.01:
            break
    return bias, best_probs, best_metrics


def confusion_pairs(y_true: np.ndarray, y_pred: np.ndarray, min_count: int) -> list[tuple[int, int, int]]:
    pairs: list[tuple[int, int, int]] = []
    for actual in range(len(CLASS_NAMES)):
        for predicted in range(len(CLASS_NAMES)):
            if actual == predicted:
                continue
            count = int(((y_true == actual) & (y_pred == predicted)).sum())
            if count >= int(min_count):
                pairs.append((actual, predicted, count))
    return sorted(pairs, key=lambda item: item[2], reverse=True)


def search_pair_rules(
    probs: np.ndarray,
    y_true: np.ndarray,
    start_pred: np.ndarray,
    max_rules: int,
    steps: int,
    min_count: int,
    accuracy_floor: float,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, float]]:
    pred = start_pred.copy()
    best_metrics = batch_metrics(y_true, pred)[0]
    rules: list[dict[str, Any]] = []
    for _ in range(max(0, int(max_rules))):
        local_pred: np.ndarray | None = None
        local_rule: dict[str, Any] | None = None
        local_metrics: dict[str, float] | None = None
        for target, source, count in confusion_pairs(y_true, pred, int(min_count))[:50]:
            source_mask = pred == source
            if not bool(source_mask.any()):
                continue
            ratio = probs[:, target] / np.clip(probs[:, source], EPS, None)
            thresholds = np.unique(np.quantile(ratio[source_mask], np.linspace(0.0, 1.0, max(3, int(steps)))))
            trial_preds = np.repeat(pred[None, :], len(thresholds), axis=0)
            for idx, threshold in enumerate(thresholds):
                trial_preds[idx, source_mask & (ratio >= float(threshold))] = target
            for idx, metrics in enumerate(batch_metrics(y_true, trial_preds)):
                if local_metrics is None or rank_tuple(metrics, accuracy_floor) > rank_tuple(local_metrics, accuracy_floor):
                    affected = int((source_mask & (ratio >= float(thresholds[idx]))).sum())
                    local_metrics = metrics
                    local_pred = trial_preds[idx].copy()
                    local_rule = {
                        "from": CLASS_NAMES[source],
                        "to": CLASS_NAMES[target],
                        "ratio_threshold": float(thresholds[idx]),
                        "affected": affected,
                        "source_confusion_count": int(count),
                    }
        if local_metrics is None or local_pred is None or local_rule is None:
            break
        if rank_tuple(local_metrics, accuracy_floor) <= rank_tuple(best_metrics, accuracy_floor):
            break
        pred = local_pred
        best_metrics = local_metrics
        rules.append(local_rule)
    return pred, rules, best_metrics


def save_prediction_csv(path: Path, row_ids: np.ndarray, probs: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    frame: dict[str, Any] = {
        "row_id": row_ids.astype(np.int64),
        "label": [CLASS_NAMES[idx] for idx in y_true.astype(np.int64)],
        "prediction": [CLASS_NAMES[idx] for idx in y_pred.astype(np.int64)],
        "confidence": probs[np.arange(len(y_pred)), y_pred],
    }
    for idx, name in enumerate(CLASS_NAMES):
        frame[f"prob_{name}"] = probs[:, idx]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(frame).to_csv(path, index=False)


def save_metrics(path: Path, y_true: np.ndarray, y_pred: np.ndarray, summary_name: str) -> dict[str, Any]:
    metrics = batch_metrics(y_true, y_pred)[0]
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        digits=6,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report).transpose().to_csv(path / "classification_report.csv")
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(path / "confusion_matrix.csv")
    (path / summary_name).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return {"summary": metrics, "report": report, "confusion_matrix": cm.tolist()}


def apply_decision(stack: np.ndarray, weights: np.ndarray, bias: np.ndarray, rules: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    probs = blended_probs(stack, weights)
    probs = softmax_from_scores(np.log(np.clip(probs, EPS, 1.0)) + bias[None, :])
    pred = probs.argmax(axis=1).astype(np.int64)
    for rule in rules:
        source = CLASS_TO_IDX[str(rule["from"])]
        target = CLASS_TO_IDX[str(rule["to"])]
        ratio = probs[:, target] / np.clip(probs[:, source], EPS, None)
        mask = (pred == source) & (ratio >= float(rule["ratio_threshold"]))
        pred[mask] = target
    return probs, pred


def main() -> None:
    args = parse_args()
    root = Path(args.out_dir).resolve()
    analysis_dir = root / "analysis" / str(args.analysis_name)
    oof = pd.read_csv(root / "splits" / "oof_folds.csv").sort_values("row_id").reset_index(drop=True)
    holdout = pd.read_csv(root / "splits" / "holdout.csv").sort_values("row_id").reset_index(drop=True)
    row_ids = oof["row_id"].to_numpy(dtype=np.int64)
    y_true = oof["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    holdout_rows = holdout["row_id"].to_numpy(dtype=np.int64)
    holdout_y = holdout["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    source_names = discover_sources(root, str(args.sources))
    oof_probs = []
    holdout_probs = []
    source_metrics = {}
    for source in source_names:
        rows, probs = load_oof_source(root, source)
        if not np.array_equal(rows, row_ids):
            raise ValueError(f"OOF rows do not align for {source}")
        h_rows, h_probs = load_holdout_source(root, source)
        if not np.array_equal(h_rows, holdout_rows):
            raise ValueError(f"Holdout rows do not align for {source}")
        oof_probs.append(probs)
        holdout_probs.append(h_probs)
        source_metrics[source] = batch_metrics(y_true, probs.argmax(axis=1))[0]
    stack = np.stack(oof_probs, axis=0)
    holdout_stack = np.stack(holdout_probs, axis=0)

    weights, base_probs, base_metrics = search_weights(
        stack,
        y_true,
        source_names,
        int(args.samples),
        int(args.batch_size),
        int(args.seed),
        float(args.accuracy_floor),
    )
    bias, biased_probs, biased_metrics = search_bias(
        base_probs,
        y_true,
        int(args.bias_rounds),
        float(args.bias_span),
        int(args.bias_steps),
        float(args.accuracy_floor),
    )
    pred, rules, final_oof_metrics = search_pair_rules(
        biased_probs,
        y_true,
        biased_probs.argmax(axis=1).astype(np.int64),
        int(args.pair_rules),
        int(args.pair_steps),
        int(args.pair_min_count),
        float(args.accuracy_floor),
    )
    final_oof = save_metrics(analysis_dir / "best_oof", y_true, pred, "metrics_summary.json")
    save_prediction_csv(analysis_dir / "best_oof" / "predictions.csv", row_ids, biased_probs, y_true, pred)

    holdout_final_probs, holdout_pred = apply_decision(holdout_stack, weights, bias, rules)
    holdout_metrics = save_metrics(analysis_dir / "holdout", holdout_y, holdout_pred, "holdout_metrics_summary.json")
    save_prediction_csv(analysis_dir / "holdout" / "predictions.csv", holdout_rows, holdout_final_probs, holdout_y, holdout_pred)

    summary = {
        "protocol": "exploratory_fast_macro_blend_selected_by_oof",
        "sources": source_names,
        "source_oof_metrics": source_metrics,
        "base_weight_search": {
            "samples": int(args.samples),
            "weights": {name: float(weight) for name, weight in zip(source_names, weights)},
            "metrics": base_metrics,
        },
        "class_bias": {
            "bias": {name: float(value) for name, value in zip(CLASS_NAMES, bias)},
            "metrics": biased_metrics,
        },
        "pair_rules": rules,
        "oof": final_oof["summary"],
        "holdout": holdout_metrics["summary"],
    }
    analysis_dir.mkdir(parents=True, exist_ok=True)
    (analysis_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"oof": summary["oof"], "holdout": summary["holdout"], "weights": summary["base_weight_search"]["weights"], "rules": rules}, indent=2), flush=True)


if __name__ == "__main__":
    main()
