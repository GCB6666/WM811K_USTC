#!/usr/bin/env python
"""Strict dev-OOF plus sealed-holdout pipeline for wafer Macro-F1."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from wafer_course.constants import CLASS_NAMES, CLASS_TO_IDX, DEFAULT_DATA, EPS
from wafer_course.dataset import (
    LSWMDDataset,
    UnlabeledLSWMDDataset,
    class_counts,
    frame_from_row_ids,
    labeled_mask,
    load_dataframe,
    make_weighted_sampler,
    row_ids_from_csv,
    split_table,
)
from wafer_course.engine import evaluate, load_checkpoint, predict_proba, save_checkpoint, train_one_epoch
from wafer_course.features import extract_feature_matrix, extract_grid_matrix
from wafer_course.losses import ClassBalancedFocalLoss, LogitAdjustedCrossEntropy, effective_num_class_weights
from wafer_course.metrics import compute_metrics, load_prediction_csv, normalize_probabilities, save_metrics, save_prediction_csv
from wafer_course.models import create_model, is_classifier_parameter
from wafer_course.transforms import WaferMapTransform
from wafer_course.utils import auto_device, enable_fast_training, load_yaml, save_json, set_seed, worker_init_fn


DEFAULT_OUT = ROOT / "outputs" / "course_strict_holdout_v3"
PROB_COLS = [f"prob_{name}" for name in CLASS_NAMES]


@dataclass
class BlendCandidate:
    name: str
    probs: np.ndarray
    y_pred: np.ndarray
    metrics: dict[str, float]
    params: dict[str, Any]


BASE_TRAIN_DEFAULTS: dict[str, Any] = {
    "pretrained": True,
    "epochs": 24,
    "batch_size": 8,
    "grad_accum_steps": 8,
    "eval_batch_size": 16,
    "workers": 12,
    "input_mode": "palette",
    "normalize": "imagenet",
    "lr": 1.2e-5,
    "head_lr_factor": 10.0,
    "min_lr_factor": 0.03,
    "weight_decay": 0.05,
    "warmup_epochs": 3,
    "label_smoothing": 0.03,
    "loss": "class_balanced_focal",
    "focal_gamma": 1.5,
    "logit_adjustment_tau": 0.5,
    "class_weight_beta": 0.9995,
    "max_class_weight": 14.0,
    "weighted_sampler": True,
    "sampler_power": 0.7,
    "mixup_alpha": 0.0,
    "head_dropout": 0.20,
    "random_die_dropout": 0.01,
    "grad_clip": 1.0,
    "amp": True,
    "tta_val": 1,
    "tta_oof": 8,
    "monitor_metric": "macro_f1",
    "model_kwargs": {},
    "class_weight_multipliers": {"Loc": 1.5, "Scratch": 1.7, "Center": 1.2, "Edge-Loc": 1.2},
    "sampler_class_multipliers": {"Loc": 1.8, "Scratch": 2.0, "Center": 1.2, "Edge-Loc": 1.2},
}


MODEL_ZOO: dict[str, dict[str, Any]] = {
    "smoke": {
        "model": "wafer_cnn",
        "pretrained": False,
        "image_size": 64,
        "epochs": 1,
        "batch_size": 32,
        "grad_accum_steps": 1,
        "eval_batch_size": 64,
        "workers": 0,
        "lr": 8.0e-4,
        "head_lr_factor": 1.0,
        "warmup_epochs": 0,
        "model_kwargs": {"width": 16, "dropout": 0.15, "block_drop": 0.0},
        "weighted_sampler": True,
        "sampler_power": 0.5,
        "loss": "cross_entropy",
        "label_smoothing": 0.0,
        "logit_adjustment_tau": 0.0,
        "tta_oof": 1,
    },
    "swin_l_224": {
        "model": "swin_large_patch4_window7_224.ms_in22k_ft_in1k",
        "image_size": 224,
        "batch_size": 16,
        "grad_accum_steps": 4,
        "eval_batch_size": 32,
        "epochs": 24,
        "lr": 8.0e-6,
        "head_lr_factor": 12.0,
    },
    "swin_l_224_maxacc_fast": {
        "model": "swin_large_patch4_window7_224.ms_in22k_ft_in1k",
        "image_size": 224,
        "batch_size": 16,
        "grad_accum_steps": 4,
        "eval_batch_size": 32,
        "workers": 32,
        "epochs": 16,
        "lr": 2.5e-5,
        "head_lr_factor": 10.0,
        "min_lr_factor": 0.03,
        "warmup_epochs": 2,
        "label_smoothing": 0.04,
        "loss": "cross_entropy",
        "class_weight_beta": 0.995,
        "max_class_weight": 4.0,
        "weighted_sampler": True,
        "sampler_power": 0.35,
        "logit_adjustment_tau": 0.0,
        "head_dropout": 0.20,
        "random_die_dropout": 0.01,
        "tta_oof": 1,
        "monitor_metric": "weighted_f1",
        "class_weight_multipliers": {},
        "sampler_class_multipliers": {},
    },
    "wafer_cnn_128_aux": {
        "model": "wafer_cnn",
        "pretrained": False,
        "image_size": 128,
        "batch_size": 96,
        "grad_accum_steps": 1,
        "eval_batch_size": 192,
        "workers": 16,
        "epochs": 6,
        "lr": 7.0e-4,
        "head_lr_factor": 1.0,
        "min_lr_factor": 0.05,
        "warmup_epochs": 1,
        "label_smoothing": 0.02,
        "loss": "class_balanced_focal",
        "focal_gamma": 1.2,
        "class_weight_beta": 0.995,
        "max_class_weight": 6.0,
        "weighted_sampler": True,
        "sampler_power": 0.45,
        "logit_adjustment_tau": 0.0,
        "head_dropout": 0.25,
        "random_die_dropout": 0.005,
        "tta_oof": 1,
        "monitor_metric": "macro_f1",
        "model_kwargs": {"width": 48, "dropout": 0.25, "block_drop": 0.01},
        "class_weight_multipliers": {},
        "sampler_class_multipliers": {},
    },
    "swinv2_l_384": {
        "model": "swinv2_large_window12to24_192to384.ms_in22k_ft_in1k",
        "image_size": 384,
        "batch_size": 4,
        "grad_accum_steps": 16,
        "eval_batch_size": 8,
        "epochs": 28,
        "lr": 1.2e-5,
        "head_lr_factor": 10.0,
        "model_kwargs": {},
        "grad_checkpointing": True,
    },
    "convnextv2_huge_384": {
        "model": "convnextv2_huge.fcmae_ft_in22k_in1k_384",
        "image_size": 384,
        "batch_size": 4,
        "grad_accum_steps": 16,
        "eval_batch_size": 8,
        "epochs": 26,
        "lr": 1.0e-5,
        "head_lr_factor": 8.0,
        "grad_checkpointing": True,
    },
    "maxvit_l_384": {
        "model": "maxvit_large_tf_384.in21k_ft_in1k",
        "image_size": 384,
        "batch_size": 3,
        "grad_accum_steps": 16,
        "eval_batch_size": 6,
        "epochs": 24,
        "lr": 8.0e-6,
        "head_lr_factor": 8.0,
        "grad_checkpointing": True,
    },
    "eva02_l_448": {
        "model": "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
        "image_size": 448,
        "batch_size": 2,
        "grad_accum_steps": 24,
        "eval_batch_size": 4,
        "epochs": 22,
        "lr": 6.0e-6,
        "head_lr_factor": 8.0,
        "grad_checkpointing": True,
    },
}
MAIN_MODEL_KEYS = ["swin_l_224_maxacc_fast"]
CNN_AUX_MODEL_KEYS = ["wafer_cnn_128_aux"]
HEAVY_MODEL_KEYS = ["swin_l_224", "swinv2_l_384", "convnextv2_huge_384", "maxvit_l_384", "eva02_l_448"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("split")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=20260617)
    p.add_argument("--limit-per-class", type=int, default=0)
    p.add_argument("--split-mode", choices=["group", "stratified"], default="group")
    p.add_argument("--holdout-ratio", type=float, default=0.0)

    p = sub.add_parser("train")
    add_run_args(p)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--pseudo-csv", default="")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("predict-oof")
    add_run_args(p)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--tta", type=int, default=0)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("predict-holdout")
    add_run_args(p)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--tta", type=int, default=1)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("pseudo-label")
    add_run_args(p)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--tta", type=int, default=8)
    p.add_argument("--generate", action="store_true")
    p.add_argument("--none-threshold", type=float, default=0.999)
    p.add_argument("--defect-threshold", type=float, default=0.997)
    p.add_argument("--none-cap", type=int, default=30000)
    p.add_argument("--class-cap", type=int, default=10000)

    p = sub.add_parser("features")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--geometry-jobs", type=int, default=64)
    p.add_argument("--geometry-chunksize", type=int, default=128)
    p.add_argument("--grid-size", type=int, default=8)
    p.add_argument("--sources", default="all")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("geometry-oof")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--model-kinds", default="lightgbm,extra_trees")
    p.add_argument("--folds", default="all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--geometry-jobs", type=int, default=64)
    p.add_argument("--geometry-chunksize", type=int, default=128)
    p.add_argument("--lgbm-trees", type=int, default=300)
    p.add_argument("--extra-trees", type=int, default=700)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("blend")
    p.add_argument("--sources", default="all")
    p.add_argument("--accuracy-floor", type=float, default=0.98)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weight-samples", type=int, default=2000)
    p.add_argument("--source-weight-floors", default="", help="Comma-separated source=min_weight constraints.")
    p.add_argument("--source-weight-caps", default="", help="Comma-separated source=max_weight constraints.")
    p.add_argument("--none-gate-steps", type=int, default=201)
    p.add_argument("--bias-rounds", type=int, default=4)
    p.add_argument("--bias-span", type=float, default=0.5)
    p.add_argument("--bias-steps", type=int, default=41)
    p.add_argument("--pair-max-rules", type=int, default=3)
    p.add_argument("--pair-threshold-steps", type=int, default=101)
    p.add_argument("--pair-min-count", type=int, default=8)
    p.add_argument("--apply-holdout", action="store_true")

    p = sub.add_parser("stack")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=20260617)
    p.add_argument("--inner-folds", type=int, default=3)
    p.add_argument("--bias-rounds", type=int, default=4)
    p.add_argument("--bias-span", type=float, default=2.5)
    p.add_argument("--bias-steps", type=int, default=51)
    p.add_argument("--fast", action="store_true")

    p = sub.add_parser("report")
    p.add_argument("--predictions", default="")

    p = sub.add_parser("all")
    add_run_args(p)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=20260617)
    p.add_argument("--holdout-ratio", type=float, default=0.2)
    p.add_argument("--round", type=int, default=1)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-predict", action="store_true")
    p.add_argument("--skip-stack", action="store_true")
    p.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def add_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-keys", default="smoke", help="'main', 'all', or comma-separated model keys.")
    parser.add_argument("--seeds", default="42", help="Comma-separated integer seeds.")
    parser.add_argument("--folds", default="all", help="'all' or comma-separated fold indices.")


def out_dir(args: argparse.Namespace) -> Path:
    return Path(args.out_dir).resolve()


def parse_model_keys(raw: str) -> list[str]:
    raw = str(raw).strip()
    if raw == "main":
        return list(MAIN_MODEL_KEYS)
    if raw == "cnn_aux":
        return list(CNN_AUX_MODEL_KEYS)
    if raw == "heavy":
        return list(HEAVY_MODEL_KEYS)
    if raw == "all":
        return list(MODEL_ZOO)
    keys = [x.strip() for x in raw.split(",") if x.strip()]
    unknown = sorted(set(keys) - set(MODEL_ZOO))
    if unknown:
        raise ValueError(f"Unknown model keys: {unknown}. Available: {sorted(MODEL_ZOO)}")
    return keys


def parse_seeds(raw: str) -> list[int]:
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def parse_folds(raw: str, manifest: dict | None = None) -> list[int]:
    if str(raw).strip() == "all":
        n = int((manifest or {}).get("folds", 5))
        return list(range(n))
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def load_manifest(root: Path) -> dict:
    path = root / "split_manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing split manifest: {path}. Run split first.")
    return json.loads(path.read_text(encoding="utf-8"))


def split_fraction_score(frame: pd.DataFrame, indices: np.ndarray, target_fraction: float) -> float:
    selected = frame.iloc[indices]
    total_counts = frame["_label"].value_counts().reindex(CLASS_NAMES, fill_value=0).astype("float64")
    selected_counts = selected["_label"].value_counts().reindex(CLASS_NAMES, fill_value=0).astype("float64")
    fractions = (selected_counts / total_counts.replace(0, np.nan)).fillna(float(target_fraction))
    class_error = (fractions - float(target_fraction)).abs()
    size_error = abs((len(selected) / max(1, len(frame))) - float(target_fraction))
    return float(size_error * 5.0 + class_error.mean() + class_error.max())


def choose_holdout_indices(
    frame: pd.DataFrame,
    y: np.ndarray,
    split_mode: str,
    holdout_ratio: float,
    seed: int,
) -> np.ndarray:
    outer_folds = int(round(1.0 / float(holdout_ratio)))
    if outer_folds < 2 or not math.isclose(1.0 / outer_folds, float(holdout_ratio), rel_tol=0.0, abs_tol=0.02):
        raise ValueError("holdout-ratio must be close to a reciprocal fold fraction such as 0.2.")
    if split_mode == "group":
        splitter = StratifiedGroupKFold(n_splits=outer_folds, shuffle=True, random_state=int(seed))
        split_iter = splitter.split(np.zeros(len(y)), y, frame["lotName"].astype(str).to_numpy())
    else:
        splitter = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=int(seed))
        split_iter = splitter.split(np.zeros(len(y)), y)
    best_indices: np.ndarray | None = None
    best_score = float("inf")
    for _, candidate in split_iter:
        score = split_fraction_score(frame, candidate, float(holdout_ratio))
        if score < best_score:
            best_score = score
            best_indices = np.asarray(candidate, dtype=np.int64)
    if best_indices is None:
        raise RuntimeError("Could not create the requested holdout split.")
    return best_indices


def split_cmd(args: argparse.Namespace) -> None:
    root = out_dir(args)
    split_dir = root / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataframe(args.data)
    labeled = df[labeled_mask(df)].copy()
    if int(args.limit_per_class) > 0:
        pieces = []
        for name in CLASS_NAMES:
            sub = labeled[labeled["_label"] == name]
            pieces.append(sub.sample(n=min(int(args.limit_per_class), len(sub)), random_state=int(args.seed)))
        labeled = pd.concat(pieces, ignore_index=False).sort_values("_row_id").copy()
    y = np.array([CLASS_TO_IDX[x] for x in labeled["_label"].astype(str).values], dtype=np.int64)
    min_count = int(np.bincount(y, minlength=len(CLASS_NAMES)).min())
    if min_count < int(args.folds):
        raise ValueError(f"Each class needs at least {args.folds} rows, got min_count={min_count}.")
    split_mode = str(getattr(args, "split_mode", "group"))
    holdout_ratio = float(getattr(args, "holdout_ratio", 0.0))
    if not 0.0 <= holdout_ratio < 0.5:
        raise ValueError("holdout-ratio must be in [0.0, 0.5).")
    if split_mode == "group" and "lotName" not in labeled.columns:
        raise ValueError("Group split requires lotName in the dataset.")
    if holdout_ratio > 0.0:
        holdout_idx = choose_holdout_indices(labeled, y, split_mode, holdout_ratio, int(args.seed))
        holdout = labeled.iloc[holdout_idx].copy()
        dev = labeled.drop(labeled.index[holdout_idx]).copy()
        if split_mode == "group":
            overlap = set(dev["lotName"].astype(str)) & set(holdout["lotName"].astype(str))
            if overlap:
                raise RuntimeError(f"dev/holdout lotName overlap: {sorted(overlap)[:5]}")
        protocol = f"all_labeled_{split_mode}_holdout{int(round(holdout_ratio * 100))}_dev{int(args.folds)}_oof"
    else:
        dev = labeled.copy()
        holdout = labeled.iloc[0:0].copy()
        protocol = "all_labeled_group5_oof" if split_mode == "group" else "all_labeled_custom_5fold_oof"
    y_dev = np.array([CLASS_TO_IDX[x] for x in dev["_label"].astype(str).values], dtype=np.int64)
    min_dev_count = int(np.bincount(y_dev, minlength=len(CLASS_NAMES)).min())
    if min_dev_count < int(args.folds):
        raise ValueError(f"Each dev class needs at least {args.folds} rows, got min_count={min_dev_count}.")
    if split_mode == "group":
        splitter = StratifiedGroupKFold(n_splits=int(args.folds), shuffle=True, random_state=int(args.seed))
        split_iter = splitter.split(np.zeros(len(y_dev)), y_dev, dev["lotName"].astype(str).to_numpy())
    else:
        splitter = StratifiedKFold(n_splits=int(args.folds), shuffle=True, random_state=int(args.seed))
        split_iter = splitter.split(np.zeros(len(y_dev)), y_dev)
    oof_rows = []
    all_val_ids: list[int] = []
    for fold, (train_idx, val_idx) in enumerate(split_iter):
        train = dev.iloc[train_idx].copy()
        val = dev.iloc[val_idx].copy()
        if split_mode == "group":
            train_lots = set(train["lotName"].astype(str))
            val_lots = set(val["lotName"].astype(str))
            overlap = train_lots & val_lots
            if overlap:
                raise RuntimeError(f"fold_{fold} train/val lotName overlap: {sorted(overlap)[:5]}")
        split_table(train, "train", fold).to_csv(split_dir / f"fold_{fold}_train.csv", index=False)
        split_table(val, "val", fold).to_csv(split_dir / f"fold_{fold}_val.csv", index=False)
        fold_table = split_table(val, "oof_val", fold)
        oof_rows.append(fold_table)
        all_val_ids.extend(fold_table["row_id"].astype("int64").tolist())
    oof = pd.concat(oof_rows, ignore_index=True).sort_values("row_id").reset_index(drop=True)
    oof.to_csv(split_dir / "oof_folds.csv", index=False)
    split_table(labeled, "labeled").to_csv(split_dir / "labeled.csv", index=False)
    split_table(dev, "dev").to_csv(split_dir / "dev.csv", index=False)
    split_table(holdout, "holdout").to_csv(split_dir / "holdout.csv", index=False)
    unlabeled = df[~labeled_mask(df, include_none=True)].copy()
    split_table(unlabeled, "unlabeled").to_csv(split_dir / "unlabeled.csv", index=False)
    if len(set(all_val_ids)) != len(dev):
        raise RuntimeError("OOF fold union does not equal dev row count.")
    manifest = {
        "protocol": protocol,
        "data_source": str(Path(args.data).resolve()),
        "root": str(root),
        "folds": int(args.folds),
        "seed": int(args.seed),
        "split_mode": split_mode,
        "holdout_ratio_requested": holdout_ratio,
        "holdout_ratio_actual": float(len(holdout) / max(1, len(labeled))),
        "class_names": CLASS_NAMES,
        "counts": class_counts(labeled["_label"]),
        "dev_counts": class_counts(dev["_label"]),
        "holdout_counts": class_counts(holdout["_label"]),
        "rows_labeled": int(len(labeled)),
        "rows_dev": int(len(dev)),
        "rows_holdout": int(len(holdout)),
        "rows_unlabeled": int(len(unlabeled)),
        "limit_per_class": int(args.limit_per_class),
        "note": "Strict course protocol: tune only on dev OOF; evaluate the sealed holdout once after all choices are fixed.",
    }
    save_json(manifest, root / "split_manifest.json")
    print(f"Saved split manifest to {root / 'split_manifest.json'}")


def model_config(model_key: str, seed: int, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = copy.deepcopy(BASE_TRAIN_DEFAULTS)
    cfg.update(copy.deepcopy(MODEL_ZOO[model_key]))
    cfg["model_key"] = model_key
    cfg["seed"] = int(seed)
    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def run_name(round_id: int, model_key: str, seed: int) -> str:
    return f"round{int(round_id)}_{model_key}_seed{int(seed)}"


def run_dir(root: Path, round_id: int, model_key: str, seed: int, fold: int) -> Path:
    return root / "models" / run_name(round_id, model_key, seed) / f"fold_{fold}"


def append_pseudo_labels(train: pd.DataFrame, df: pd.DataFrame, pseudo_csv: str | Path | None) -> pd.DataFrame:
    if not pseudo_csv:
        return train
    pseudo_path = Path(pseudo_csv)
    if not pseudo_path.exists():
        raise FileNotFoundError(pseudo_path)
    pseudo = pd.read_csv(pseudo_path)
    if pseudo.empty:
        return train
    pseudo = pseudo[["row_id", "pseudo_label", "confidence"]].drop_duplicates("row_id")
    add = df.merge(pseudo, left_on="_row_id", right_on="row_id", how="inner")
    add = add[add["pseudo_label"].isin(CLASS_NAMES)].copy()
    add["_label"] = add["pseudo_label"].astype(str)
    add["_split"] = "Pseudo"
    return pd.concat([train, add[train.columns]], ignore_index=True)


def train_cmd(args: argparse.Namespace) -> None:
    root = out_dir(args)
    manifest = load_manifest(root)
    for model_key in parse_model_keys(args.model_keys):
        for seed in parse_seeds(args.seeds):
            for fold in parse_folds(args.folds, manifest):
                train_one_fold(root, manifest, model_key, seed, fold, args)


def train_one_fold(root: Path, manifest: dict, model_key: str, seed: int, fold: int, args: argparse.Namespace) -> None:
    out = run_dir(root, int(args.round), model_key, seed, fold)
    if (out / "training_complete.json").exists() and not bool(args.force):
        print(f"Skip completed {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    cfg = model_config(model_key, seed, {"epochs": int(args.epochs) if int(args.epochs) > 0 else None})
    cfg.update({"fold": int(fold), "round": int(args.round), "out_dir": str(out)})
    save_json(cfg, out / "config_resolved.json")
    set_seed(int(seed) + int(fold) * 1009)
    enable_fast_training()
    device = auto_device()
    df = load_dataframe(manifest["data_source"])
    train = frame_from_row_ids(df, row_ids_from_csv(root / "splits" / f"fold_{fold}_train.csv"))
    val = frame_from_row_ids(df, row_ids_from_csv(root / "splits" / f"fold_{fold}_val.csv"))
    train = append_pseudo_labels(train, df, args.pseudo_csv)
    if int(args.limit_train) > 0 and int(args.limit_train) < len(train):
        train = train.sample(n=int(args.limit_train), random_state=int(seed)).copy()
    if int(args.limit_val) > 0 and int(args.limit_val) < len(val):
        val = val.sample(n=int(args.limit_val), random_state=int(seed)).copy()
    save_json({"train": class_counts(train["_label"]), "val": class_counts(val["_label"])}, out / "split_counts.json")

    train_tf = WaferMapTransform(int(cfg["image_size"]), train=True, input_mode=cfg["input_mode"], normalize=cfg["normalize"], random_die_dropout=float(cfg["random_die_dropout"]))
    val_tf = WaferMapTransform(int(cfg["image_size"]), train=False, input_mode=cfg["input_mode"], normalize=cfg["normalize"])
    train_ds = LSWMDDataset(train, train_tf)
    val_ds = LSWMDDataset(val, val_tf)
    sampler = make_weighted_sampler(train_ds, float(cfg["sampler_power"]), cfg.get("sampler_class_multipliers") or {}) if bool(cfg["weighted_sampler"]) else None
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=sampler is None, sampler=sampler, num_workers=int(cfg["workers"]), pin_memory=device.type == "cuda", worker_init_fn=worker_init_fn, persistent_workers=int(cfg["workers"]) > 0)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["eval_batch_size"]), shuffle=False, num_workers=int(cfg["workers"]), pin_memory=device.type == "cuda", persistent_workers=int(cfg["workers"]) > 0)

    model = create_model(
        cfg["model"],
        num_classes=len(CLASS_NAMES),
        pretrained=bool(cfg["pretrained"]),
        head_dropout=float(cfg["head_dropout"]),
        freeze_backbone=bool(cfg.get("freeze_backbone", False)),
        grad_checkpointing=bool(cfg.get("grad_checkpointing", False)),
        **dict(cfg.get("model_kwargs") or {}),
    ).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, math.ceil(len(train_loader) / max(1, int(cfg["grad_accum_steps"]))), cfg)
    criterion = build_criterion(train_ds.targets, cfg, device)
    scaler = GradScaler(device.type, enabled=bool(cfg["amp"]) and device.type == "cuda")
    best = -1.0
    history: list[dict[str, Any]] = []
    start_epoch = 1
    last_path = out / "last.pth"
    if last_path.exists() and not bool(args.force):
        try:
            checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(last_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"], strict=True)
        if checkpoint.get("optimizer"):
            optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        history = list(checkpoint.get("history") or [])
        best = float(checkpoint.get("best_metric", -1.0))
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        model.to(device)
        print(f"Resuming {out} from epoch {start_epoch} (best={best:.6f})")
    if start_epoch > int(cfg["epochs"]):
        save_json({"ok": True, "best_metric": best, "resumed_already_complete": True}, out / "training_complete.json")
        return

    for epoch in range(start_epoch, int(cfg["epochs"]) + 1):
        train_result = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch, len(CLASS_NAMES), scaler=scaler, scheduler=scheduler, amp=bool(cfg["amp"]), mixup_alpha=float(cfg["mixup_alpha"]), grad_clip=float(cfg["grad_clip"]), grad_accum_steps=int(cfg["grad_accum_steps"]))
        val_result, metrics, _, _ = evaluate(model, val_loader, criterion, device, CLASS_NAMES, amp=bool(cfg["amp"]), tta=int(cfg["tta_val"]))
        score = float(metrics[str(cfg["monitor_metric"])]) if str(cfg["monitor_metric"]) in metrics else float(metrics["macro_f1"])
        row = {"epoch": epoch, "train_loss": train_result.loss, "train_accuracy": train_result.accuracy, "val_loss": val_result.loss, "val_accuracy": metrics["accuracy"], "val_macro_f1": metrics["macro_f1"], "val_weighted_f1": metrics["weighted_f1"], "lr": optimizer.param_groups[0]["lr"]}
        history.append(row)
        save_json(history, out / "history.json")
        print(row)
        if score > best:
            best = score
            save_checkpoint(out / "best.pth", model, optimizer, epoch, CLASS_NAMES, best, cfg, history=history, scheduler=scheduler, scaler=scaler)
            save_metrics(metrics, out / "best_val_metrics", CLASS_NAMES)
        save_checkpoint(out / "last.pth", model, optimizer, epoch, CLASS_NAMES, best, cfg, history=history, scheduler=scheduler, scaler=scaler)
    save_json({"ok": True, "best_metric": best}, out / "training_complete.json")


def build_optimizer(model: nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    lr = float(cfg["lr"])
    head_factor = float(cfg.get("head_lr_factor", 1.0))
    wd = float(cfg["weight_decay"])
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if head_factor == 1.0:
        return torch.optim.AdamW([p for _, p in params], lr=lr, weight_decay=wd)
    head = [p for name, p in params if is_classifier_parameter(name)]
    body = [p for name, p in params if not is_classifier_parameter(name)]
    groups = []
    if body:
        groups.append({"params": body, "lr": lr})
    if head:
        groups.append({"params": head, "lr": lr * head_factor})
    return torch.optim.AdamW(groups, weight_decay=wd)


def build_scheduler(optimizer: torch.optim.Optimizer, steps_per_epoch: int, cfg: dict[str, Any]):
    total = max(1, int(cfg["epochs"]) * max(1, steps_per_epoch))
    warmup = int(float(cfg["warmup_epochs"]) * max(1, steps_per_epoch))
    min_factor = float(cfg["min_lr_factor"])

    def fn(step: int) -> float:
        if warmup > 0 and step < warmup:
            return max(1.0e-6, (step + 1) / warmup)
        progress = (step - warmup) / max(1, total - warmup)
        return min_factor + 0.5 * (1.0 - min_factor) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def build_criterion(targets: np.ndarray, cfg: dict[str, Any], device: torch.device) -> nn.Module:
    weights = effective_num_class_weights(targets, len(CLASS_NAMES), beta=float(cfg["class_weight_beta"]), max_weight=float(cfg["max_class_weight"]))
    for name, multiplier in dict(cfg.get("class_weight_multipliers") or {}).items():
        weights[CLASS_TO_IDX[name]] *= float(multiplier)
    weights = (weights / weights.mean().clamp_min(1.0e-6)).to(device)
    adjustment = None
    tau = float(cfg.get("logit_adjustment_tau", 0.0))
    if tau > 0:
        counts = torch.bincount(torch.as_tensor(targets, dtype=torch.long), minlength=len(CLASS_NAMES)).float()
        priors = counts / counts.sum().clamp_min(1.0)
        adjustment = (tau * torch.log(priors.clamp_min(1.0e-8))).to(device)
    if str(cfg["loss"]) == "class_balanced_focal":
        return ClassBalancedFocalLoss(weights, gamma=float(cfg["focal_gamma"]), label_smoothing=float(cfg["label_smoothing"]), logit_adjustment=adjustment)
    return LogitAdjustedCrossEntropy(weights, label_smoothing=float(cfg["label_smoothing"]), logit_adjustment=adjustment)


def predict_oof_cmd(args: argparse.Namespace) -> None:
    root = out_dir(args)
    manifest = load_manifest(root)
    for model_key in parse_model_keys(args.model_keys):
        for seed in parse_seeds(args.seeds):
            for fold in parse_folds(args.folds, manifest):
                predict_fold(root, manifest, int(args.round), model_key, seed, fold, args)


def predict_fold(root: Path, manifest: dict, round_id: int, model_key: str, seed: int, fold: int, args: argparse.Namespace) -> Path:
    source = run_name(round_id, model_key, seed)
    pred_path = root / "oof" / source / f"fold_{fold}" / "predictions.csv"
    if pred_path.exists() and not bool(args.force):
        print(f"Skip existing {pred_path}")
        return pred_path
    ckpt_dir = run_dir(root, round_id, model_key, seed, fold)
    cfg = json.loads((ckpt_dir / "config_resolved.json").read_text(encoding="utf-8"))
    device = auto_device()
    model = create_model(
        cfg["model"],
        len(CLASS_NAMES),
        pretrained=False,
        head_dropout=float(cfg["head_dropout"]),
        grad_checkpointing=bool(cfg.get("grad_checkpointing", False)),
        **dict(cfg.get("model_kwargs") or {}),
    )
    load_checkpoint(ckpt_dir / "best.pth", model, device)
    df = load_dataframe(manifest["data_source"])
    val = frame_from_row_ids(df, row_ids_from_csv(root / "splits" / f"fold_{fold}_val.csv"))
    tf = WaferMapTransform(int(cfg["image_size"]), train=False, input_mode=cfg["input_mode"], normalize=cfg["normalize"])
    ds = LSWMDDataset(val, tf, return_meta=True)
    loader = DataLoader(ds, batch_size=int(cfg["eval_batch_size"]), shuffle=False, num_workers=int(cfg["workers"]), pin_memory=device.type == "cuda", persistent_workers=int(cfg["workers"]) > 0)
    row_ids, y_true, probs = predict_proba(model, loader, device, amp=bool(cfg["amp"]), tta=int(args.tta or cfg.get("tta_oof", 8)))
    save_prediction_csv(pred_path, row_ids, probs, y_true=y_true, class_names=CLASS_NAMES)
    print(f"Saved {pred_path}")
    return pred_path


def predict_holdout_cmd(args: argparse.Namespace) -> None:
    root = out_dir(args)
    manifest = load_manifest(root)
    holdout_path = root / "splits" / "holdout.csv"
    if not holdout_path.exists() or pd.read_csv(holdout_path, nrows=1).empty:
        raise ValueError("This split manifest has no sealed holdout rows.")
    for model_key in parse_model_keys(args.model_keys):
        for seed in parse_seeds(args.seeds):
            predict_holdout_source(root, manifest, int(args.round), model_key, seed, args)


def predict_holdout_source(
    root: Path,
    manifest: dict,
    round_id: int,
    model_key: str,
    seed: int,
    args: argparse.Namespace,
) -> Path:
    source = run_name(round_id, model_key, seed)
    ensemble_path = root / "holdout" / source / "predictions.csv"
    if ensemble_path.exists() and not bool(args.force):
        print(f"Skip existing {ensemble_path}")
        return ensemble_path
    df = load_dataframe(manifest["data_source"])
    holdout = frame_from_row_ids(df, row_ids_from_csv(root / "splits" / "holdout.csv"))
    fold_probs: list[np.ndarray] = []
    row_ref: np.ndarray | None = None
    for fold in parse_folds(args.folds, manifest):
        fold_path = root / "holdout" / source / f"fold_{fold}" / "predictions.csv"
        if fold_path.exists() and not bool(args.force):
            rows, _, probs, _ = load_prediction_csv(fold_path, CLASS_NAMES)
            print(f"Using cached holdout prediction {fold_path}")
        else:
            ckpt_dir = run_dir(root, round_id, model_key, seed, fold)
            cfg = json.loads((ckpt_dir / "config_resolved.json").read_text(encoding="utf-8"))
            device = auto_device()
            model = create_model(
                cfg["model"],
                len(CLASS_NAMES),
                pretrained=False,
                head_dropout=float(cfg["head_dropout"]),
                grad_checkpointing=bool(cfg.get("grad_checkpointing", False)),
                **dict(cfg.get("model_kwargs") or {}),
            )
            load_checkpoint(ckpt_dir / "best.pth", model, device)
            tf = WaferMapTransform(int(cfg["image_size"]), train=False, input_mode=cfg["input_mode"], normalize=cfg["normalize"])
            ds = LSWMDDataset(holdout, tf, return_meta=True)
            loader = DataLoader(ds, batch_size=int(cfg["eval_batch_size"]), shuffle=False, num_workers=int(cfg["workers"]), pin_memory=device.type == "cuda", persistent_workers=int(cfg["workers"]) > 0)
            rows, _, probs = predict_proba(model, loader, device, amp=bool(cfg["amp"]), tta=int(args.tta or 1))
            save_prediction_csv(fold_path, rows, probs, class_names=CLASS_NAMES)
            print(f"Saved {fold_path}")
        if row_ref is None:
            row_ref = rows
        elif not np.array_equal(row_ref, rows):
            raise ValueError(f"Holdout row IDs do not align for {source} fold={fold}.")
        fold_probs.append(probs)
    if row_ref is None or not fold_probs:
        raise RuntimeError(f"No holdout probabilities produced for {source}.")
    avg = normalize_probabilities(np.mean(fold_probs, axis=0))
    save_prediction_csv(ensemble_path, row_ref, avg, class_names=CLASS_NAMES)
    print(f"Saved holdout ensemble {ensemble_path}")
    return ensemble_path


def pseudo_label_cmd(args: argparse.Namespace) -> None:
    root = out_dir(args)
    manifest = load_manifest(root)
    if bool(args.generate):
        generate_unlabeled_predictions(root, manifest, args)
    merge_pseudo_labels(root, args)


def generate_unlabeled_predictions(root: Path, manifest: dict, args: argparse.Namespace) -> None:
    df = load_dataframe(manifest["data_source"])
    unlabeled = df[~labeled_mask(df, include_none=True)].copy()
    for model_key in parse_model_keys(args.model_keys):
        for seed in parse_seeds(args.seeds):
            for fold in parse_folds(args.folds, manifest):
                ckpt_dir = run_dir(root, int(args.round), model_key, seed, fold)
                cfg = json.loads((ckpt_dir / "config_resolved.json").read_text(encoding="utf-8"))
                source = f"{run_name(int(args.round), model_key, seed)}_fold{fold}"
                pred_path = root / "pseudo" / "unlabeled_predictions" / f"{source}.csv"
                if pred_path.exists():
                    continue
                device = auto_device()
                model = create_model(cfg["model"], len(CLASS_NAMES), pretrained=False, head_dropout=float(cfg["head_dropout"]), grad_checkpointing=bool(cfg.get("grad_checkpointing", False)), **dict(cfg.get("model_kwargs") or {}))
                load_checkpoint(ckpt_dir / "best.pth", model, device)
                tf = WaferMapTransform(int(cfg["image_size"]), train=False, input_mode=cfg["input_mode"], normalize=cfg["normalize"])
                ds = UnlabeledLSWMDDataset(unlabeled, tf)
                loader = DataLoader(ds, batch_size=int(cfg["eval_batch_size"]), shuffle=False, num_workers=int(cfg["workers"]), pin_memory=device.type == "cuda", persistent_workers=int(cfg["workers"]) > 0)
                row_ids, _, probs = predict_proba(model, loader, device, amp=bool(cfg["amp"]), tta=int(args.tta))
                save_prediction_csv(pred_path, row_ids, probs, class_names=CLASS_NAMES)


def merge_pseudo_labels(root: Path, args: argparse.Namespace) -> None:
    paths = sorted((root / "pseudo" / "unlabeled_predictions").glob("*.csv"))
    if not paths:
        raise FileNotFoundError("No unlabeled prediction CSVs found. Re-run pseudo-label with --generate.")
    probs = []
    row_ref = None
    votes = []
    for path in paths:
        row_ids, _, prob, _ = load_prediction_csv(path, CLASS_NAMES)
        if row_ref is None:
            row_ref = row_ids
        elif not np.array_equal(row_ref, row_ids):
            raise ValueError(f"Row IDs do not align: {path}")
        probs.append(prob)
        votes.append(prob.argmax(axis=1))
    avg = normalize_probabilities(np.mean(probs, axis=0))
    pred = avg.argmax(axis=1)
    confidence = avg[np.arange(len(pred)), pred]
    vote_arr = np.stack(votes, axis=0)
    agree = (vote_arr == pred[None, :]).sum(axis=0)
    thresholds = np.where(pred == CLASS_TO_IDX["none"], float(args.none_threshold), float(args.defect_threshold))
    keep = confidence >= thresholds
    frame = pd.DataFrame({"row_id": row_ref, "pseudo_label": [CLASS_NAMES[i] for i in pred], "confidence": confidence, "agree_count": agree, "source_count": len(paths)})
    frame = frame[keep].sort_values(["pseudo_label", "confidence"], ascending=[True, False]).copy()
    pieces = []
    for name in CLASS_NAMES:
        sub = frame[frame["pseudo_label"] == name]
        cap = int(args.none_cap) if name == "none" else int(args.class_cap)
        pieces.append(sub.head(cap))
    out = pd.concat(pieces, ignore_index=True).sort_values("confidence", ascending=False).reset_index(drop=True)
    out_path = root / "pseudo" / "pseudo_labels.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    save_json({"sources": [str(p) for p in paths], "counts": out["pseudo_label"].value_counts().to_dict(), "rows": int(len(out))}, root / "pseudo" / "pseudo_label_summary.json")
    print(f"Saved {len(out)} pseudo labels to {out_path}")


def parse_model_kinds(raw: str) -> list[str]:
    aliases = {"lgbm": "lightgbm", "lightgbm": "lightgbm", "et": "extra_trees", "extra_trees": "extra_trees"}
    kinds = []
    for item in str(raw).split(","):
        key = item.strip()
        if not key:
            continue
        if key not in aliases:
            raise ValueError(f"Unknown geometry model kind: {key}. Use lightgbm,extra_trees.")
        kinds.append(aliases[key])
    return list(dict.fromkeys(kinds))


def geometry_source_name(kind: str) -> str:
    if kind == "lightgbm":
        return "geometry_lgbm_f77_fast"
    if kind == "extra_trees":
        return "geometry_extratrees_f77_fast"
    raise ValueError(f"Unknown geometry model kind: {kind}")


def make_geometry_model(kind: str, seed: int, jobs: int, trees: int):
    if kind == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise RuntimeError("lightgbm is not installed in this environment.") from exc
        return LGBMClassifier(
            objective="multiclass",
            num_class=len(CLASS_NAMES),
            n_estimators=int(trees),
            learning_rate=0.025,
            num_leaves=95,
            min_child_samples=12,
            subsample=0.90,
            subsample_freq=1,
            colsample_bytree=0.88,
            reg_alpha=0.02,
            reg_lambda=0.20,
            class_weight="balanced",
            random_state=int(seed),
            n_jobs=max(1, int(jobs)),
            verbose=-1,
        )
    if kind == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=int(trees),
            max_features=None,
            class_weight="balanced_subsample",
            min_samples_leaf=1,
            n_jobs=max(1, int(jobs)),
            random_state=int(seed),
        )
    raise ValueError(f"Unknown geometry model kind: {kind}")


def aligned_model_proba(model: Any, x: np.ndarray) -> np.ndarray:
    raw = np.asarray(model.predict_proba(x), dtype=np.float64)
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "steps"):
        classes = getattr(model.steps[-1][1], "classes_", None)
    if classes is None:
        return normalize_probabilities(raw)
    out = np.zeros((len(x), len(CLASS_NAMES)), dtype=np.float64)
    for src, cls in enumerate(classes):
        out[:, int(cls)] = raw[:, src]
    return normalize_probabilities(out)


def cached_labeled_geometry(root: Path, manifest: dict, args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    labeled_table = pd.read_csv(root / "splits" / "labeled.csv").sort_values("row_id").reset_index(drop=True)
    row_ids = labeled_table["row_id"].to_numpy(dtype=np.int64)
    cache_path = root / "feature_bank" / "geometry_labeled_f77.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        if np.array_equal(data["row_ids"].astype(np.int64), row_ids):
            x = data["features"].astype(np.float32)
            if x.shape == (len(row_ids), 77):
                print(f"Using cached geometry features: {cache_path}")
                return labeled_table, row_ids, x
    df = load_dataframe(getattr(args, "data", manifest["data_source"]) or manifest["data_source"])
    frame = frame_from_row_ids(df, row_ids)
    x = extract_feature_matrix(frame["waferMap"].to_numpy(), n_jobs=int(args.geometry_jobs), chunksize=int(args.geometry_chunksize))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, row_ids=row_ids, features=x.astype(np.float32))
    return labeled_table, row_ids, x.astype(np.float32)


def geometry_oof_cmd(args: argparse.Namespace) -> None:
    root = out_dir(args)
    manifest = load_manifest(root)
    labeled_table, row_ref, x_all = cached_labeled_geometry(root, manifest, args)
    y_all = labeled_table["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    row_index = pd.Series(np.arange(len(row_ref), dtype=np.int64), index=row_ref)
    folds = parse_folds(args.folds, manifest)
    for kind in parse_model_kinds(args.model_kinds):
        source = geometry_source_name(kind)
        trees = int(args.lgbm_trees) if kind == "lightgbm" else int(args.extra_trees)
        fold_logs = []
        for fold in folds:
            pred_path = root / "oof" / source / f"fold_{fold}" / "predictions.csv"
            model_path = root / "models" / source / f"fold_{fold}" / "model.joblib"
            if pred_path.exists() and model_path.exists() and not bool(args.force):
                print(f"Skip completed geometry fold {source} fold={fold}")
                rows, y_true, probs, _ = load_prediction_csv(pred_path, CLASS_NAMES)
                metrics = compute_metrics(y_true, probs.argmax(axis=1), CLASS_NAMES) if y_true is not None else {}
                fold_logs.append({"fold": int(fold), "status": "skipped", "predictions": str(pred_path), "model": str(model_path), "macro_f1": float(metrics.get("macro_f1", 0.0))})
                continue
            train_ids = pd.read_csv(root / "splits" / f"fold_{fold}_train.csv")["row_id"].to_numpy(dtype=np.int64)
            val_table = pd.read_csv(root / "splits" / f"fold_{fold}_val.csv")
            val_ids = val_table["row_id"].to_numpy(dtype=np.int64)
            train_idx = row_index.loc[train_ids].to_numpy(dtype=np.int64)
            val_idx = row_index.loc[val_ids].to_numpy(dtype=np.int64)
            model = make_geometry_model(kind, int(args.seed) + int(fold) * 97, int(args.geometry_jobs), trees)
            print(f"Training {source} fold={fold}: train={len(train_idx)} val={len(val_idx)} trees={trees}")
            model.fit(x_all[train_idx], y_all[train_idx])
            probs = aligned_model_proba(model, x_all[val_idx])
            pred = probs.argmax(axis=1).astype(np.int64)
            metrics = compute_metrics(y_all[val_idx], pred, CLASS_NAMES)
            save_prediction_csv(pred_path, val_ids, probs, y_true=y_all[val_idx], class_names=CLASS_NAMES)
            save_metrics(metrics, pred_path.parent, CLASS_NAMES)
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, model_path)
            fold_logs.append({"fold": int(fold), "status": "done", "predictions": str(pred_path), "model": str(model_path), "macro_f1": float(metrics["macro_f1"]), "accuracy": float(metrics["accuracy"])})
            print(f"{source} fold={fold} accuracy={metrics['accuracy']:.6f} macro_f1={metrics['macro_f1']:.6f}")
        rows, probs = load_oof_source(root, source)
        oof_lookup = pd.read_csv(root / "splits" / "oof_folds.csv").set_index("row_id")["label"]
        y_true = oof_lookup.loc[rows].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
        pred = probs.argmax(axis=1).astype(np.int64)
        metrics = compute_metrics(y_true, pred, CLASS_NAMES)
        combined_dir = root / "oof" / source / "combined"
        save_metrics(metrics, combined_dir, CLASS_NAMES)
        save_prediction_csv(combined_dir / "predictions.csv", rows, probs, y_true=y_true, class_names=CLASS_NAMES)
        save_json(
            {
                "model_key": source,
                "model": kind,
                "trees": trees,
                "oof": {k: metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1")},
                "folds": fold_logs,
            },
            root / "models" / source / "geometry_summary.json",
        )
        print(f"{source} combined accuracy={metrics['accuracy']:.6f} macro_f1={metrics['macro_f1']:.6f}")
        holdout_table_path = root / "splits" / "holdout.csv"
        if holdout_table_path.exists():
            holdout_table = pd.read_csv(holdout_table_path)
            if not holdout_table.empty:
                full_model_path = root / "models" / source / "full_dev_model.joblib"
                holdout_pred_path = root / "holdout" / source / "predictions.csv"
                if full_model_path.exists() and holdout_pred_path.exists() and not bool(args.force):
                    print(f"Skip completed geometry holdout prediction {source}")
                else:
                    dev_ids = pd.read_csv(root / "splits" / "dev.csv")["row_id"].to_numpy(dtype=np.int64)
                    holdout_ids = holdout_table["row_id"].to_numpy(dtype=np.int64)
                    dev_idx = row_index.loc[dev_ids].to_numpy(dtype=np.int64)
                    holdout_idx = row_index.loc[holdout_ids].to_numpy(dtype=np.int64)
                    full_model = make_geometry_model(kind, int(args.seed), int(args.geometry_jobs), trees)
                    print(f"Training full dev geometry model {source}: dev={len(dev_idx)} holdout={len(holdout_idx)}")
                    full_model.fit(x_all[dev_idx], y_all[dev_idx])
                    holdout_probs = aligned_model_proba(full_model, x_all[holdout_idx])
                    full_model_path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(full_model, full_model_path)
                    save_prediction_csv(holdout_pred_path, holdout_ids, holdout_probs, class_names=CLASS_NAMES)
                    print(f"Saved geometry holdout prediction {holdout_pred_path}")


def features_cmd(args: argparse.Namespace) -> None:
    root = out_dir(args)
    manifest = load_manifest(root)
    out = root / "feature_bank" / "oof_features.npz"
    if out.exists() and not bool(args.force):
        print(f"Skip existing {out}")
        return
    oof = pd.read_csv(root / "splits" / "oof_folds.csv").sort_values("row_id").reset_index(drop=True)
    row_ref = oof["row_id"].to_numpy(dtype=np.int64)
    y = oof["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    labels = oof["label"].astype(str).to_numpy()
    source_names = discover_oof_sources(root, args.sources)
    blocks: list[np.ndarray] = []
    names: list[str] = []
    for source in source_names:
        rows, probs = load_oof_source(root, source)
        if not np.array_equal(rows, row_ref):
            raise ValueError(f"OOF source {source} row IDs do not align with split manifest.")
        block, block_names = probability_features(probs, source)
        blocks.append(block)
        names.extend(block_names)
    df = load_dataframe(args.data)
    frame = frame_from_row_ids(df, row_ref)
    geo_cache = root / "feature_bank" / "geometry_f77.npz"
    if geo_cache.exists():
        data = np.load(geo_cache)
        if np.array_equal(data["row_ids"], row_ref):
            geo = data["features"].astype(np.float32)
        else:
            geo = extract_feature_matrix(frame["waferMap"].to_numpy(), n_jobs=int(args.geometry_jobs), chunksize=int(args.geometry_chunksize))
    else:
        geo = extract_feature_matrix(frame["waferMap"].to_numpy(), n_jobs=int(args.geometry_jobs), chunksize=int(args.geometry_chunksize))
    geo_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(geo_cache, row_ids=row_ref, features=geo.astype(np.float32))
    blocks.append(geo.astype(np.float32))
    names.extend([f"geometry:f{i:02d}" for i in range(geo.shape[1])])
    grid = extract_grid_matrix(frame["waferMap"].to_numpy(), grid_size=int(args.grid_size))
    blocks.append(grid)
    names.extend([f"grid:g{i:03d}" for i in range(grid.shape[1])])
    x = np.column_stack(blocks).astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, x=x, y=y, row_ids=row_ref, labels=labels, feature_names=np.asarray(names, dtype=object), source_names=np.asarray(source_names, dtype=object))
    save_json({"rows": int(len(row_ref)), "features": int(x.shape[1]), "sources": source_names, "path": str(out)}, root / "feature_bank" / "feature_bank_summary.json")
    print(f"Saved feature bank {out}: {x.shape}")


def discover_oof_sources(root: Path, raw: str) -> list[str]:
    if str(raw).strip() != "all":
        return [x.strip() for x in str(raw).split(",") if x.strip()]
    base = root / "oof"
    return sorted([p.name for p in base.iterdir() if p.is_dir() and list(p.glob("fold_*/predictions.csv"))])


def load_oof_source(root: Path, source: str) -> tuple[np.ndarray, np.ndarray]:
    frames = [pd.read_csv(p) for p in sorted((root / "oof" / source).glob("fold_*/predictions.csv"))]
    if not frames:
        raise FileNotFoundError(f"No fold predictions for {source}")
    frame = pd.concat(frames, ignore_index=True).drop_duplicates("row_id").sort_values("row_id")
    return frame["row_id"].to_numpy(dtype=np.int64), normalize_probabilities(frame[PROB_COLS].to_numpy(dtype=np.float64))


def probability_features(probs: np.ndarray, source: str) -> tuple[np.ndarray, list[str]]:
    sorted_prob = np.sort(probs, axis=1)
    top1 = sorted_prob[:, -1]
    top2 = sorted_prob[:, -2]
    margin = top1 - top2
    entropy = -(probs * np.log(np.clip(probs, EPS, 1.0))).sum(axis=1)
    non_none = probs[:, 1:].max(axis=1)
    none_gap = probs[:, 0] - non_none
    top_index = probs.argmax(axis=1).astype(np.float32) / max(1, len(CLASS_NAMES) - 1)
    block = np.column_stack([probs, top1, top2, margin, entropy, non_none, none_gap, top_index]).astype(np.float32)
    names = [f"{source}:prob_{name}" for name in CLASS_NAMES]
    names.extend([f"{source}:{name}" for name in ("top1", "top2", "margin", "entropy", "non_none_max", "none_gap", "top_index_scaled")])
    return block, names


def fast_blend_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    class_count = len(CLASS_NAMES)
    total = max(1, int(y_true.size))
    cm = np.bincount(y_true * class_count + y_pred, minlength=class_count * class_count).reshape(class_count, class_count)
    tp = np.diag(cm).astype(np.float64)
    true_count = cm.sum(axis=1).astype(np.float64)
    pred_count = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, pred_count, out=np.zeros_like(tp), where=pred_count > 0)
    recall = np.divide(tp, true_count, out=np.zeros_like(tp), where=true_count > 0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {
        "accuracy": float(tp.sum() / total),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * true_count).sum() / max(1.0, true_count.sum())),
    }


def blend_metric_rank(metrics: dict[str, float], accuracy_floor: float) -> tuple[int, float, float, float]:
    accuracy = float(metrics["accuracy"])
    macro_f1 = float(metrics["macro_f1"])
    weighted_f1 = float(metrics.get("weighted_f1", 0.0))
    if accuracy >= float(accuracy_floor):
        return (1, macro_f1, accuracy, weighted_f1)
    return (0, accuracy, macro_f1, weighted_f1)


def blend_weighted_average(probs: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    stack = np.stack(probs, axis=0).astype(np.float64)
    return normalize_probabilities(np.einsum("m,mnc->nc", weights.astype(np.float64), stack, optimize=True))


def parse_source_weight_constraints(source_names: list[str], raw: str, default: float) -> np.ndarray:
    values = np.full(len(source_names), float(default), dtype=np.float64)
    raw = str(raw or "").strip()
    if not raw:
        return values
    index = {name: i for i, name in enumerate(source_names)}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Weight constraint must use source=value format: {item!r}")
        name, value = item.split("=", 1)
        name = name.strip()
        if name not in index:
            raise ValueError(f"Unknown source in weight constraint: {name!r}. Available: {source_names}")
        values[index[name]] = float(value)
    return values


def project_weight_bounds(raw_weights: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    raw = np.maximum(np.asarray(raw_weights, dtype=np.float64), 0.0)
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    if raw.shape != lower.shape or raw.shape != upper.shape:
        raise ValueError("Weight bounds must match the number of sources.")
    if np.any(lower < -EPS) or np.any(upper > 1.0 + EPS) or np.any(upper + EPS < lower):
        raise ValueError("Invalid source weight bounds.")
    if lower.sum() > 1.0 + EPS:
        raise ValueError(f"Source weight floors sum to {lower.sum():.6f}, above 1.0.")
    if upper.sum() < 1.0 - EPS:
        raise ValueError(f"Source weight caps sum to {upper.sum():.6f}, below 1.0.")
    if abs(lower.sum() - 1.0) <= EPS:
        return lower / lower.sum()

    weights = lower.copy()
    remaining = 1.0 - float(weights.sum())
    preference = raw.copy()
    if preference.sum() <= EPS:
        preference = upper - lower
    while remaining > 1.0e-12:
        room = np.maximum(upper - weights, 0.0)
        active = room > 1.0e-12
        if not bool(active.any()):
            break
        pref = preference * active
        if pref.sum() <= EPS:
            pref = room * active
        add = remaining * pref / max(float(pref.sum()), EPS)
        trial = weights + add
        over = (trial > upper + 1.0e-12) & active
        if not bool(over.any()):
            weights = trial
            remaining = 0.0
            break
        weights[over] = upper[over]
        remaining = 1.0 - float(weights.sum())
        preference[over] = 0.0
    weights = np.minimum(np.maximum(weights, lower), upper)
    total = float(weights.sum())
    if abs(total - 1.0) > 1.0e-8:
        room = np.maximum(upper - weights, 0.0)
        if room.sum() > EPS:
            weights += (1.0 - total) * room / room.sum()
    return weights / max(float(weights.sum()), EPS)


def make_blend_candidate(
    name: str,
    probs: np.ndarray,
    y_true: np.ndarray,
    params: dict[str, Any],
    y_pred: np.ndarray | None = None,
) -> BlendCandidate:
    probs = normalize_probabilities(probs)
    pred = probs.argmax(axis=1).astype(np.int64) if y_pred is None else np.asarray(y_pred, dtype=np.int64)
    return BlendCandidate(name=name, probs=probs, y_pred=pred, metrics=fast_blend_metrics(y_true, pred), params=params)


def search_blend_weights(
    probs: list[np.ndarray],
    y_true: np.ndarray,
    seed: int,
    samples: int,
    accuracy_floor: float,
    lower_bounds: np.ndarray | None = None,
    upper_bounds: np.ndarray | None = None,
) -> BlendCandidate:
    source_count = len(probs)
    lower = np.zeros(source_count, dtype=np.float64) if lower_bounds is None else np.asarray(lower_bounds, dtype=np.float64)
    upper = np.ones(source_count, dtype=np.float64) if upper_bounds is None else np.asarray(upper_bounds, dtype=np.float64)
    candidates = [np.full(source_count, 1.0 / source_count, dtype=np.float64)]
    candidates.extend(np.eye(source_count, dtype=np.float64))
    if source_count > 1 and int(samples) > 0:
        rng = np.random.default_rng(int(seed))
        candidates.extend(rng.dirichlet(np.ones(source_count), size=int(samples)))
    best: BlendCandidate | None = None
    seen: set[tuple[float, ...]] = set()
    for raw_weights in candidates:
        weights = project_weight_bounds(raw_weights, lower, upper)
        key = tuple(np.round(weights, 10).tolist())
        if key in seen:
            continue
        seen.add(key)
        avg = blend_weighted_average(probs, weights)
        candidate = make_blend_candidate("weighted_argmax", avg, y_true, {"decision": "argmax", "weights": weights.tolist()})
        if best is None or blend_metric_rank(candidate.metrics, accuracy_floor) > blend_metric_rank(best.metrics, accuracy_floor):
            best = candidate
    if best is None:
        raise RuntimeError("No blend candidate was produced.")
    return best


def search_none_gate_candidate(base: BlendCandidate, y_true: np.ndarray, steps: int, accuracy_floor: float) -> BlendCandidate:
    probs = base.probs
    none_index = CLASS_TO_IDX["none"]
    non_none = np.array([idx for idx, name in enumerate(CLASS_NAMES) if name != "none"], dtype=np.int64)
    best = base
    best_non_none = non_none[probs[:, non_none].argmax(axis=1)]
    for threshold in np.linspace(0.0, 1.0, max(2, int(steps))):
        pred = np.where(probs[:, none_index] >= float(threshold), none_index, best_non_none).astype(np.int64)
        candidate = make_blend_candidate(
            "none_gate",
            probs,
            y_true,
            {**base.params, "decision": "none_gate", "none_threshold": float(threshold)},
            y_pred=pred,
        )
        if blend_metric_rank(candidate.metrics, accuracy_floor) > blend_metric_rank(best.metrics, accuracy_floor):
            best = candidate
    return best


def blend_softmax(scores: np.ndarray) -> np.ndarray:
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return normalize_probabilities(exp)


def search_class_bias_candidate(
    base: BlendCandidate,
    y_true: np.ndarray,
    rounds: int,
    span: float,
    steps: int,
    accuracy_floor: float,
) -> BlendCandidate:
    scores = np.log(np.clip(base.probs, EPS, 1.0))
    bias = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    best = make_blend_candidate(
        "class_bias",
        blend_softmax(scores + bias[None, :]),
        y_true,
        {**base.params, "decision": "class_bias", "bias": bias.tolist()},
    )
    current_span = float(span)
    for _ in range(max(1, int(rounds))):
        changed = False
        grid = np.linspace(-current_span, current_span, max(3, int(steps)))
        for class_index in range(len(CLASS_NAMES)):
            original = float(bias[class_index])
            local_best = best
            local_value = original
            for delta in grid:
                bias[class_index] = original + float(delta)
                candidate = make_blend_candidate(
                    "class_bias",
                    blend_softmax(scores + bias[None, :]),
                    y_true,
                    {**base.params, "decision": "class_bias", "bias": bias.tolist()},
                )
                if blend_metric_rank(candidate.metrics, accuracy_floor) > blend_metric_rank(local_best.metrics, accuracy_floor):
                    local_best = candidate
                    local_value = float(bias[class_index])
            bias[class_index] = local_value
            if blend_metric_rank(local_best.metrics, accuracy_floor) > blend_metric_rank(best.metrics, accuracy_floor):
                best = local_best
                changed = True
        current_span *= 0.5
        if not changed and current_span < 0.01:
            break
    return best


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


def search_pair_overrides_candidate(
    base: BlendCandidate,
    y_true: np.ndarray,
    max_rules: int,
    threshold_steps: int,
    min_count: int,
    accuracy_floor: float,
) -> BlendCandidate:
    probs = base.probs
    pred = base.y_pred.copy()
    rules: list[dict[str, Any]] = []
    best = make_blend_candidate(
        "pair_overrides",
        probs,
        y_true,
        {"decision": "pair_overrides", "base_decision": base.params, "rules": rules},
        y_pred=pred,
    )
    for _ in range(max(0, int(max_rules))):
        local_best: BlendCandidate | None = None
        local_rule: dict[str, Any] | None = None
        for target, source, count in confusion_pairs(y_true, pred, int(min_count))[:40]:
            source_mask = pred == source
            if not bool(source_mask.any()):
                continue
            ratio = probs[:, target] / np.clip(probs[:, source], EPS, None)
            grid = np.unique(np.quantile(ratio[source_mask], np.linspace(0.0, 1.0, max(3, int(threshold_steps)))))
            for threshold in grid:
                mask = source_mask & (ratio >= float(threshold))
                if not bool(mask.any()):
                    continue
                trial = pred.copy()
                trial[mask] = target
                rule = {
                    "from": CLASS_NAMES[source],
                    "to": CLASS_NAMES[target],
                    "ratio_threshold": float(threshold),
                    "affected": int(mask.sum()),
                    "source_confusion_count": int(count),
                }
                candidate = make_blend_candidate(
                    "pair_overrides",
                    probs,
                    y_true,
                    {"decision": "pair_overrides", "base_decision": base.params, "rules": [*rules, rule]},
                    y_pred=trial,
                )
                if local_best is None or blend_metric_rank(candidate.metrics, accuracy_floor) > blend_metric_rank(local_best.metrics, accuracy_floor):
                    local_best = candidate
                    local_rule = rule
        if local_best is None or not (blend_metric_rank(local_best.metrics, accuracy_floor) > blend_metric_rank(best.metrics, accuracy_floor)):
            break
        best = local_best
        pred = best.y_pred.copy()
        if local_rule is not None:
            rules.append(local_rule)
    return best


def apply_probability_decision(probs: np.ndarray, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    probs = normalize_probabilities(probs)
    decision = str(params.get("decision", "argmax"))
    if decision == "pair_overrides":
        base_probs, pred = apply_probability_decision(probs, dict(params.get("base_decision") or {"decision": "argmax"}))
        pred = pred.copy()
        for rule in params.get("rules", []):
            source = CLASS_TO_IDX[str(rule["from"])]
            target = CLASS_TO_IDX[str(rule["to"])]
            ratio = base_probs[:, target] / np.clip(base_probs[:, source], EPS, None)
            mask = (pred == source) & (ratio >= float(rule["ratio_threshold"]))
            pred[mask] = target
        return base_probs, pred.astype(np.int64)
    if decision == "class_bias":
        adjusted = blend_softmax(np.log(np.clip(probs, EPS, 1.0)) + np.asarray(params["bias"], dtype=np.float64)[None, :])
        return adjusted, adjusted.argmax(axis=1).astype(np.int64)
    if decision == "none_gate":
        none_index = CLASS_TO_IDX["none"]
        non_none = np.array([idx for idx, name in enumerate(CLASS_NAMES) if name != "none"], dtype=np.int64)
        best_non_none = non_none[probs[:, non_none].argmax(axis=1)]
        pred = np.where(probs[:, none_index] >= float(params["none_threshold"]), none_index, best_non_none)
        return probs, pred.astype(np.int64)
    return probs, probs.argmax(axis=1).astype(np.int64)


def apply_blend_decision(source_probs: list[np.ndarray], params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    weight_params = params
    if "weights" not in weight_params and isinstance(params.get("base_decision"), dict):
        weight_params = params["base_decision"]
    weights = np.asarray(weight_params["weights"], dtype=np.float64)
    if len(weights) != len(source_probs):
        raise ValueError(f"Blend expected {len(weights)} sources, received {len(source_probs)}.")
    blended = blend_weighted_average(source_probs, weights)
    return apply_probability_decision(blended, params)


def apply_blend_to_holdout(root: Path, source_names: list[str], best: BlendCandidate) -> dict[str, float]:
    holdout = pd.read_csv(root / "splits" / "holdout.csv").sort_values("row_id").reset_index(drop=True)
    if holdout.empty:
        raise ValueError("No sealed holdout rows are available.")
    row_ref = holdout["row_id"].to_numpy(dtype=np.int64)
    y_true = holdout["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    source_probs: list[np.ndarray] = []
    for source in source_names:
        path = root / "holdout" / source / "predictions.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing holdout prediction for source {source}: {path}")
        rows, _, probs, _ = load_prediction_csv(path, CLASS_NAMES)
        order = np.argsort(rows)
        rows = rows[order]
        probs = probs[order]
        if not np.array_equal(rows, row_ref):
            raise ValueError(f"Holdout source {source} does not align with holdout.csv.")
        source_probs.append(probs)
    final_probs, y_pred = apply_blend_decision(source_probs, best.params)
    metrics = compute_metrics(y_true, y_pred, CLASS_NAMES)
    holdout_dir = root / "report" / "holdout"
    save_metrics(metrics, holdout_dir, CLASS_NAMES, summary_name="holdout_metrics_summary.json")
    save_prediction_csv(holdout_dir / "predictions.csv", row_ref, final_probs, y_true=y_true, y_pred=y_pred, class_names=CLASS_NAMES)
    save_json(
        {
            "protocol": "sealed_holdout_single_evaluation",
            "source_names": source_names,
            "locked_oof_decision": best.params,
            "metrics": {key: metrics[key] for key in ("accuracy", "macro_f1", "weighted_f1")},
            "rows": int(len(row_ref)),
        },
        holdout_dir / "holdout_summary.json",
    )
    return {key: float(metrics[key]) for key in ("accuracy", "macro_f1", "weighted_f1")}


def blend_cmd(args: argparse.Namespace) -> None:
    root = out_dir(args)
    oof = pd.read_csv(root / "splits" / "oof_folds.csv").sort_values("row_id").reset_index(drop=True)
    row_ref = oof["row_id"].to_numpy(dtype=np.int64)
    y_true = oof["label"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    source_names = discover_oof_sources(root, args.sources)
    if not source_names:
        raise FileNotFoundError("No OOF sources found. Run predict-oof and/or geometry-oof first.")
    source_probs: list[np.ndarray] = []
    for source in source_names:
        rows, probs = load_oof_source(root, source)
        if not np.array_equal(rows, row_ref):
            raise ValueError(f"OOF source {source} does not cover the split manifest exactly.")
        source_probs.append(probs)
    lower_bounds = parse_source_weight_constraints(source_names, args.source_weight_floors, 0.0)
    upper_bounds = parse_source_weight_constraints(source_names, args.source_weight_caps, 1.0)
    base = search_blend_weights(
        source_probs,
        y_true,
        int(args.seed),
        int(args.weight_samples),
        float(args.accuracy_floor),
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
    )
    candidates = [
        base,
        search_none_gate_candidate(base, y_true, int(args.none_gate_steps), float(args.accuracy_floor)),
        search_class_bias_candidate(base, y_true, int(args.bias_rounds), float(args.bias_span), int(args.bias_steps), float(args.accuracy_floor)),
    ]
    candidates.append(
        search_pair_overrides_candidate(
            max(candidates, key=lambda item: blend_metric_rank(item.metrics, float(args.accuracy_floor))),
            y_true,
            int(args.pair_max_rules),
            int(args.pair_threshold_steps),
            int(args.pair_min_count),
            float(args.accuracy_floor),
        )
    )
    best = max(candidates, key=lambda item: blend_metric_rank(item.metrics, float(args.accuracy_floor)))
    best_dir = root / "blend" / "best"
    full_metrics = compute_metrics(y_true, best.y_pred, CLASS_NAMES)
    save_metrics(full_metrics, best_dir, CLASS_NAMES)
    save_prediction_csv(best_dir / "oof_predictions.csv", row_ref, best.probs, y_true=y_true, y_pred=best.y_pred, class_names=CLASS_NAMES)
    summary = {
        "source_names": source_names,
        "accuracy_floor": float(args.accuracy_floor),
        "source_weight_floors": {source: float(value) for source, value in zip(source_names, lower_bounds) if float(value) > 0.0},
        "source_weight_caps": {source: float(value) for source, value in zip(source_names, upper_bounds) if float(value) < 1.0},
        "best": {"name": best.name, **best.metrics, "params": best.params},
        "candidates": [{"name": item.name, **item.metrics, "params": item.params} for item in sorted(candidates, key=lambda item: blend_metric_rank(item.metrics, float(args.accuracy_floor)), reverse=True)],
        "prediction_csv": str(best_dir / "oof_predictions.csv"),
    }
    save_json(summary, root / "blend" / "blend_summary.json")
    save_json(summary, best_dir / "blend_summary.json")
    print(f"Blend best={best.name} accuracy={best.metrics['accuracy']:.6f} macro_f1={best.metrics['macro_f1']:.6f}")
    if bool(getattr(args, "apply_holdout", False)):
        holdout_metrics = apply_blend_to_holdout(root, source_names, best)
        summary["holdout_metrics"] = holdout_metrics
        save_json(summary, root / "blend" / "blend_summary.json")
        save_json(summary, best_dir / "blend_summary.json")
        print(f"Holdout final accuracy={holdout_metrics['accuracy']:.6f} macro_f1={holdout_metrics['macro_f1']:.6f}")


def stack_cmd(args: argparse.Namespace) -> None:
    root = out_dir(args)
    bank = np.load(root / "feature_bank" / "oof_features.npz", allow_pickle=True)
    x = bank["x"].astype(np.float32)
    y = bank["y"].astype(np.int64)
    row_ids = bank["row_ids"].astype(np.int64)
    oof = pd.read_csv(root / "splits" / "oof_folds.csv").sort_values("row_id").reset_index(drop=True)
    folds = oof["fold"].to_numpy(dtype=np.int64)
    probs = np.zeros((len(y), len(CLASS_NAMES)), dtype=np.float64)
    pred = np.zeros(len(y), dtype=np.int64)
    fold_logs = []
    for fold in sorted(np.unique(folds)):
        val_idx = np.flatnonzero(folds == fold)
        train_idx = np.flatnonzero(folds != fold)
        print(f"Stack outer fold {fold}: train={len(train_idx)} val={len(val_idx)}")
        if int(args.inner_folds) > 1:
            inner_prob = inner_oof_stack_probs(x[train_idx], y[train_idx], int(args.inner_folds), int(args.seed), bool(args.fast))
            bias = learn_class_bias(inner_prob, y[train_idx], int(args.bias_rounds), float(args.bias_span), int(args.bias_steps))
        else:
            bias = np.zeros(len(CLASS_NAMES), dtype=np.float64)
        fold_prob = fit_stack_blend(x[train_idx], y[train_idx], x[val_idx], int(args.seed) + int(fold), bool(args.fast))
        fold_prob = apply_class_bias(fold_prob, bias)
        probs[val_idx] = fold_prob
        pred[val_idx] = fold_prob.argmax(axis=1)
        fold_logs.append({"fold": int(fold), "bias": bias.tolist(), "val_rows": int(len(val_idx))})
    metrics = compute_metrics(y, pred, CLASS_NAMES)
    stack_dir = root / "stack" / "oof"
    save_metrics(metrics, stack_dir, CLASS_NAMES)
    save_prediction_csv(stack_dir / "predictions.csv", row_ids, probs, y_true=y, y_pred=pred, class_names=CLASS_NAMES)
    save_json({"protocol": "outer_fold_safe_stacker", "metrics": {k: metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1")}, "fold_logs": fold_logs}, stack_dir / "stack_summary.json")
    print(f"Stack OOF macro_f1={metrics['macro_f1']:.6f} accuracy={metrics['accuracy']:.6f}")


def make_stack_models(seed: int, fast: bool = False) -> dict[str, Any]:
    trees = 250 if fast else 900
    hgb_iter = 80 if fast else 260
    models: dict[str, Any] = {
        "extra_trees": ExtraTreesClassifier(n_estimators=trees, max_features="sqrt", class_weight="balanced_subsample", min_samples_leaf=1, n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(learning_rate=0.04, max_iter=hgb_iter, l2_regularization=0.05, random_state=seed),
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.55, random_state=seed)),
    }
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        LGBMClassifier = None
    if LGBMClassifier is not None and not fast:
        models["lightgbm"] = LGBMClassifier(objective="multiclass", num_class=len(CLASS_NAMES), n_estimators=250 if fast else 800, learning_rate=0.035, num_leaves=95, min_child_samples=14, subsample=0.88, subsample_freq=1, colsample_bytree=0.82, reg_alpha=0.05, reg_lambda=0.35, class_weight="balanced", random_state=seed, n_jobs=-1, verbose=-1)
    return models


def fit_stack_blend(x_train: np.ndarray, y_train: np.ndarray, x_target: np.ndarray, seed: int, fast: bool) -> np.ndarray:
    probs = []
    for name, template in make_stack_models(seed, fast).items():
        model = clone(template)
        kwargs = {}
        if isinstance(model, HistGradientBoostingClassifier):
            kwargs["sample_weight"] = compute_sample_weight("balanced", y_train)
        model.fit(x_train, y_train, **kwargs)
        probs.append(aligned_predict_proba(model, x_target))
    return normalize_probabilities(np.mean(probs, axis=0))


def inner_oof_stack_probs(x: np.ndarray, y: np.ndarray, folds: int, seed: int, fast: bool) -> np.ndarray:
    out = np.zeros((len(y), len(CLASS_NAMES)), dtype=np.float64)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for inner, (tr, va) in enumerate(splitter.split(np.zeros(len(y)), y)):
        out[va] = fit_stack_blend(x[tr], y[tr], x[va], seed + inner * 97, fast)
    return normalize_probabilities(out)


def aligned_predict_proba(model: Any, x: np.ndarray) -> np.ndarray:
    raw = np.asarray(model.predict_proba(x), dtype=np.float64)
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "steps"):
        classes = getattr(model.steps[-1][1], "classes_", None)
    if classes is None:
        return normalize_probabilities(raw)
    out = np.zeros((len(x), len(CLASS_NAMES)), dtype=np.float64)
    for src, cls in enumerate(classes):
        out[:, int(cls)] = raw[:, src]
    return normalize_probabilities(out)


def learn_class_bias(probs: np.ndarray, y_true: np.ndarray, rounds: int, span: float, steps: int) -> np.ndarray:
    scores = np.log(np.clip(probs, EPS, 1.0))
    bias = np.zeros(len(CLASS_NAMES), dtype=np.float64)
    best = compute_metrics(y_true, (scores + bias[None, :]).argmax(axis=1), CLASS_NAMES)
    current_span = float(span)
    for _ in range(max(1, rounds)):
        changed = False
        grid = np.linspace(-current_span, current_span, max(3, steps))
        for cls in range(len(CLASS_NAMES)):
            original = float(bias[cls])
            local_best = best
            local_value = original
            for delta in grid:
                bias[cls] = original + float(delta)
                pred = (scores + bias[None, :]).argmax(axis=1)
                metrics = compute_metrics(y_true, pred, CLASS_NAMES)
                if (metrics["macro_f1"], metrics["accuracy"], metrics["weighted_f1"]) > (local_best["macro_f1"], local_best["accuracy"], local_best["weighted_f1"]):
                    local_best = metrics
                    local_value = float(bias[cls])
            bias[cls] = local_value
            if local_best["macro_f1"] > best["macro_f1"]:
                best = local_best
                changed = True
        current_span *= 0.5
        if not changed and current_span < 0.01:
            break
    return bias


def apply_class_bias(probs: np.ndarray, bias: np.ndarray) -> np.ndarray:
    scores = np.log(np.clip(probs, EPS, 1.0)) + np.asarray(bias, dtype=np.float64)[None, :]
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return normalize_probabilities(exp)


def report_cmd(args: argparse.Namespace) -> None:
    root = out_dir(args)
    pred_path = Path(args.predictions) if args.predictions else root / "stack" / "oof" / "predictions.csv"
    if not pred_path.is_absolute():
        pred_path = ROOT / pred_path
    row_ids, y_true, probs, labels = load_prediction_csv(pred_path, CLASS_NAMES)
    if y_true is None:
        raise ValueError(f"{pred_path} must contain labels for report.")
    pred_frame = pd.read_csv(pred_path, usecols=lambda col: col in {"prediction"})
    if "prediction" in pred_frame.columns:
        y_pred = pred_frame["prediction"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    else:
        y_pred = probs.argmax(axis=1).astype(np.int64)
    metrics = compute_metrics(y_true, y_pred, CLASS_NAMES)
    report_dir = root / "report"
    save_metrics(metrics, report_dir, CLASS_NAMES, summary_name="oof_metrics_summary.json")
    save_prediction_csv(report_dir / "oof_predictions.csv", row_ids, probs, labels=labels, y_pred=y_pred, class_names=CLASS_NAMES)
    manifest = load_manifest(root)
    save_json(
        {
            "protocol": manifest["protocol"],
            "data_source": manifest["data_source"],
            "prediction_source": str(pred_path),
            "primary_metric": "macro_f1",
            "metrics": {k: metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1")},
            "note": "Development OOF tuning report only; use report/holdout for the sealed final evaluation.",
        },
        report_dir / "leaderboard_summary.json",
    )
    print(f"Report macro_f1={metrics['macro_f1']:.6f} accuracy={metrics['accuracy']:.6f}")


def all_cmd(args: argparse.Namespace) -> None:
    root = out_dir(args)
    split_args = argparse.Namespace(out_dir=str(root), data=args.data, folds=args.n_folds, seed=args.seed, limit_per_class=8 if args.smoke else 0, split_mode="stratified" if args.smoke else "group", holdout_ratio=float(args.holdout_ratio))
    split_cmd(split_args)
    if args.smoke:
        args.model_keys = "swin_l_224_maxacc_fast"
        args.seeds = "42"
        args.folds = "all"
    if not bool(args.skip_train):
        train_args = argparse.Namespace(**vars(args), pseudo_csv="", epochs=1 if args.smoke else 0, limit_train=0, limit_val=0, force=False)
        train_cmd(train_args)
    if not bool(args.skip_predict):
        pred_args = argparse.Namespace(**vars(args), tta=1 if args.smoke else 0, force=False)
        predict_oof_cmd(pred_args)
        predict_holdout_cmd(pred_args)
    if not bool(args.skip_stack):
        geo_args = argparse.Namespace(out_dir=str(root), data=args.data, model_kinds="lightgbm,extra_trees", folds="all", seed=42, geometry_jobs=1 if args.smoke else 64, geometry_chunksize=128, lgbm_trees=10 if args.smoke else 300, extra_trees=10 if args.smoke else 700, force=False)
        geometry_oof_cmd(geo_args)
        blend_args = argparse.Namespace(out_dir=str(root), sources="all", accuracy_floor=0.0 if args.smoke else 0.98, seed=42, weight_samples=50 if args.smoke else 2000, source_weight_floors="", source_weight_caps="", none_gate_steps=21 if args.smoke else 201, bias_rounds=1 if args.smoke else 4, bias_span=0.5, bias_steps=11 if args.smoke else 41, pair_max_rules=1 if args.smoke else 3, pair_threshold_steps=21 if args.smoke else 101, pair_min_count=1 if args.smoke else 8, apply_holdout=True)
        blend_cmd(blend_args)
        report_cmd(argparse.Namespace(out_dir=str(root), predictions=str(root / "blend" / "best" / "oof_predictions.csv")))


def main() -> None:
    args = parse_args()
    command = args.command.replace("-", "_")
    globals()[f"{command}_cmd"](args)


if __name__ == "__main__":
    main()
