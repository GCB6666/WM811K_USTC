#!/usr/bin/env python
"""Evaluate geometry self-training with unlabeled pseudo labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import course_max_macro_pipeline as p


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="outputs/course_cnn_aux_v1")
    parser.add_argument("--geometry-root", default="/home/gcb/python_project/wafer_course_max_macro_v1/outputs/course_strict_holdout_v3")
    parser.add_argument("--pseudo-csv", default="outputs/course_cnn_aux_v1/pseudo/geometry_candidates/pseudo_labels_neither_labeled_lots.csv")
    parser.add_argument("--pseudo-feature-cache", default="outputs/course_cnn_aux_v1/pseudo/geometry_candidates/geometry_unlabeled_neither_labeled_lots_f77.npz")
    parser.add_argument("--pseudo-weight", type=float, default=0.25)
    parser.add_argument("--jobs", type=int, default=128)
    parser.add_argument("--lgbm-trees", type=int, default=300)
    parser.add_argument("--extra-trees", type=int, default=700)
    parser.add_argument("--model-kinds", default="lightgbm,extra_trees")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_labeled_features(geometry_root: Path) -> tuple[np.ndarray, np.ndarray]:
    cache = np.load(geometry_root / "feature_bank" / "geometry_labeled_f77.npz")
    return cache["row_ids"].astype(np.int64), cache["features"].astype(np.float32)


def load_pseudo_features(pseudo_csv: Path, pseudo_feature_cache: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pseudo = pd.read_csv(pseudo_csv).drop_duplicates("row_id").copy()
    pseudo = pseudo[pseudo["pseudo_label"].isin(p.CLASS_NAMES)].copy()
    cache = np.load(pseudo_feature_cache)
    cache_rows = cache["row_ids"].astype(np.int64)
    cache_x = cache["features"].astype(np.float32)
    index = pd.Series(np.arange(len(cache_rows), dtype=np.int64), index=cache_rows)
    missing = sorted(set(pseudo["row_id"].astype(int)) - set(index.index.astype(int)))
    if missing:
        raise ValueError(f"Pseudo rows missing from feature cache: {missing[:10]}")
    pseudo_idx = index.loc[pseudo["row_id"].astype(np.int64).to_numpy()].to_numpy(dtype=np.int64)
    y = pseudo["pseudo_label"].map(p.CLASS_TO_IDX).to_numpy(dtype=np.int64)
    rows = pseudo["row_id"].to_numpy(dtype=np.int64)
    return rows, cache_x[pseudo_idx], y


def fit_model(kind: str, seed: int, jobs: int, trees: int, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None):
    model = p.make_geometry_model(kind, seed, jobs, trees)
    if sample_weight is None:
        model.fit(x, y)
    else:
        model.fit(x, y, sample_weight=sample_weight)
    return model


def aligned_model_proba(model: Any, x: np.ndarray) -> np.ndarray:
    return p.aligned_model_proba(model, x)


def run_kind(
    kind: str,
    root: Path,
    analysis_dir: Path,
    labeled_rows: np.ndarray,
    labeled_x: np.ndarray,
    pseudo_x: np.ndarray,
    pseudo_y: np.ndarray,
    pseudo_weight: float,
    jobs: int,
    trees: int,
    force: bool,
) -> dict[str, Any]:
    source = f"{p.geometry_source_name(kind)}_pseudo_w{pseudo_weight:g}"
    source_dir = analysis_dir / source
    pred_dir = source_dir / "oof"
    holdout_dir = source_dir / "holdout"
    row_index = pd.Series(np.arange(len(labeled_rows), dtype=np.int64), index=labeled_rows)
    oof = pd.read_csv(root / "splits" / "oof_folds.csv").sort_values("row_id").reset_index(drop=True)
    y_oof = oof["label"].map(p.CLASS_TO_IDX).to_numpy(dtype=np.int64)
    oof_rows = oof["row_id"].to_numpy(dtype=np.int64)
    oof_probs = np.zeros((len(oof), len(p.CLASS_NAMES)), dtype=np.float64)
    fold_logs = []
    for fold in sorted(oof["fold"].unique().astype(int).tolist()):
        val_ids = pd.read_csv(root / "splits" / f"fold_{fold}_val.csv")["row_id"].to_numpy(dtype=np.int64)
        train_ids = pd.read_csv(root / "splits" / f"fold_{fold}_train.csv")["row_id"].to_numpy(dtype=np.int64)
        train_idx = row_index.loc[train_ids].to_numpy(dtype=np.int64)
        val_idx = row_index.loc[val_ids].to_numpy(dtype=np.int64)
        x_train = np.vstack([labeled_x[train_idx], pseudo_x]).astype(np.float32)
        y_train = np.concatenate([y_oof[np.searchsorted(oof_rows, train_ids)], pseudo_y]).astype(np.int64)
        # The OOF table is sorted by row_id, but train_ids may not be sorted exactly the same.
        label_lookup = pd.Series(y_oof, index=oof_rows)
        y_train[: len(train_idx)] = label_lookup.loc[train_ids].to_numpy(dtype=np.int64)
        weights = np.concatenate([np.ones(len(train_idx), dtype=np.float32), np.full(len(pseudo_y), float(pseudo_weight), dtype=np.float32)])
        print(f"Training {source} fold={fold}: labeled={len(train_idx)} pseudo={len(pseudo_y)} trees={trees}", flush=True)
        model = fit_model(kind, 20260628 + fold * 97, jobs, trees, x_train, y_train, weights)
        probs = aligned_model_proba(model, labeled_x[val_idx])
        val_lookup = pd.Series(np.arange(len(oof_rows), dtype=np.int64), index=oof_rows)
        out_idx = val_lookup.loc[val_ids].to_numpy(dtype=np.int64)
        oof_probs[out_idx] = probs
        pred = probs.argmax(axis=1)
        metrics = p.compute_metrics(label_lookup.loc[val_ids].to_numpy(dtype=np.int64), pred, p.CLASS_NAMES)
        fold_logs.append({"fold": int(fold), **{key: float(metrics[key]) for key in ("accuracy", "macro_f1", "weighted_f1")}})
        print(f"  fold={fold} accuracy={metrics['accuracy']:.6f} macro_f1={metrics['macro_f1']:.6f}", flush=True)
    oof_pred = oof_probs.argmax(axis=1)
    oof_metrics = p.compute_metrics(y_oof, oof_pred, p.CLASS_NAMES)
    p.save_metrics(oof_metrics, pred_dir, p.CLASS_NAMES)
    p.save_prediction_csv(pred_dir / "predictions.csv", oof_rows, oof_probs, y_true=y_oof, y_pred=oof_pred, class_names=p.CLASS_NAMES)

    dev_ids = pd.read_csv(root / "splits" / "dev.csv")["row_id"].to_numpy(dtype=np.int64)
    holdout = pd.read_csv(root / "splits" / "holdout.csv").sort_values("row_id").reset_index(drop=True)
    holdout_ids = holdout["row_id"].to_numpy(dtype=np.int64)
    y_holdout = holdout["label"].map(p.CLASS_TO_IDX).to_numpy(dtype=np.int64)
    dev_idx = row_index.loc[dev_ids].to_numpy(dtype=np.int64)
    hold_idx = row_index.loc[holdout_ids].to_numpy(dtype=np.int64)
    label_lookup_all = pd.read_csv(root / "splits" / "labeled.csv").set_index("row_id")["label"].map(p.CLASS_TO_IDX)
    y_dev = label_lookup_all.loc[dev_ids].to_numpy(dtype=np.int64)
    x_full = np.vstack([labeled_x[dev_idx], pseudo_x]).astype(np.float32)
    y_full = np.concatenate([y_dev, pseudo_y]).astype(np.int64)
    weights_full = np.concatenate([np.ones(len(y_dev), dtype=np.float32), np.full(len(pseudo_y), float(pseudo_weight), dtype=np.float32)])
    print(f"Training full {source}: dev={len(y_dev)} pseudo={len(pseudo_y)}", flush=True)
    full_model = fit_model(kind, 20260628, jobs, trees, x_full, y_full, weights_full)
    holdout_probs = aligned_model_proba(full_model, labeled_x[hold_idx])
    holdout_pred = holdout_probs.argmax(axis=1)
    holdout_metrics = p.compute_metrics(y_holdout, holdout_pred, p.CLASS_NAMES)
    p.save_metrics(holdout_metrics, holdout_dir, p.CLASS_NAMES, summary_name="holdout_metrics_summary.json")
    p.save_prediction_csv(holdout_dir / "predictions.csv", holdout_ids, holdout_probs, y_true=y_holdout, y_pred=holdout_pred, class_names=p.CLASS_NAMES)
    joblib.dump(full_model, source_dir / "full_dev_pseudo_model.joblib")
    summary = {
        "source": source,
        "kind": kind,
        "pseudo_weight": float(pseudo_weight),
        "pseudo_rows": int(len(pseudo_y)),
        "oof": {key: float(oof_metrics[key]) for key in ("accuracy", "macro_f1", "weighted_f1")},
        "holdout": {key: float(holdout_metrics[key]) for key in ("accuracy", "macro_f1", "weighted_f1")},
        "folds": fold_logs,
        "oof_predictions": str(pred_dir / "predictions.csv"),
        "holdout_predictions": str(holdout_dir / "predictions.csv"),
    }
    (source_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    args = parse_args()
    root = Path(args.out_dir).resolve()
    geometry_root = Path(args.geometry_root).resolve()
    pseudo_csv = Path(args.pseudo_csv)
    if not pseudo_csv.is_absolute():
        pseudo_csv = (ROOT / pseudo_csv).resolve()
    pseudo_feature_cache = Path(args.pseudo_feature_cache)
    if not pseudo_feature_cache.is_absolute():
        pseudo_feature_cache = (ROOT / pseudo_feature_cache).resolve()
    analysis_dir = root / "analysis" / "geometry_selftrain"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    labeled_rows, labeled_x = load_labeled_features(geometry_root)
    pseudo_rows, pseudo_x, pseudo_y = load_pseudo_features(pseudo_csv, pseudo_feature_cache)
    counts = pd.Series([p.CLASS_NAMES[idx] for idx in pseudo_y]).value_counts().reindex(p.CLASS_NAMES, fill_value=0).astype(int).to_dict()
    print(f"Loaded labeled={len(labeled_rows)} pseudo={len(pseudo_rows)} counts={counts}", flush=True)
    summaries = []
    for kind in p.parse_model_kinds(args.model_kinds):
        trees = int(args.lgbm_trees) if kind == "lightgbm" else int(args.extra_trees)
        summaries.append(
            run_kind(
                kind,
                root,
                analysis_dir,
                labeled_rows,
                labeled_x,
                pseudo_x,
                pseudo_y,
                float(args.pseudo_weight),
                int(args.jobs),
                trees,
                bool(args.force),
            )
        )
    (analysis_dir / "summary.json").write_text(json.dumps({"pseudo_counts": counts, "summaries": summaries}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
