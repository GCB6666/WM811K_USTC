#!/usr/bin/env python
"""Evaluate a probability ensemble of wafer-map classifiers."""

from __future__ import annotations

import argparse
import gc
import pickle
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from wafer_defect.constants import CLASS_NAMES
from wafer_defect.dataset import LSWMDDataset, load_dataframe, make_splits
from wafer_defect.engine import load_checkpoint
from wafer_defect.ensemble import calibrate_prob_list, fit_temperatures
from wafer_defect.features import extract_feature_matrix
from wafer_defect.metrics import compute_metrics, save_metrics
from wafer_defect.models import create_model
from wafer_defect.transforms import WaferMapTransform, d4_tensor_batch
from wafer_defect.utils import auto_device, enable_fast_training, save_json, worker_init_fn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument("--geometric-calibrator", default="")
    parser.add_argument("--data", default="../dataset/LSWMD.pkl")
    parser.add_argument("--split", choices=["test", "val", "train"], default="test")
    parser.add_argument("--out-dir", default="outputs/ensemble")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--tta", type=int, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--weights", default="")
    parser.add_argument("--weight-search", action="store_true")
    parser.add_argument("--weight-search-split", choices=["val", "train"], default="val")
    parser.add_argument("--weight-search-metric", choices=["accuracy", "macro_f1", "weighted_f1"], default="accuracy")
    parser.add_argument("--weight-search-samples", type=int, default=5000)
    parser.add_argument("--weight-search-limit", type=int, default=0)
    parser.add_argument("--weight-search-tta", type=int, default=1)
    parser.add_argument("--calibrate-temperature", action="store_true")
    parser.add_argument("--calibration-split", choices=["val", "train"], default="val")
    parser.add_argument("--calibration-limit", type=int, default=0)
    parser.add_argument("--calibration-tta", type=int, default=1)
    parser.add_argument("--temperature-min", type=float, default=0.35)
    parser.add_argument("--temperature-max", type=float, default=5.0)
    parser.add_argument("--temperature-steps", type=int, default=91)
    parser.add_argument("--geometric-jobs", type=int, default=64)
    parser.add_argument("--geometric-chunksize", type=int, default=128)
    return parser.parse_args()


def project_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def model_kwargs_from_config(cfg: dict[str, Any]) -> dict[str, Any]:
    model_kwargs = dict(cfg.get("model_kwargs") or {})
    if cfg.get("stochastic_depth_prob") is not None:
        model_kwargs["stochastic_depth_prob"] = float(cfg["stochastic_depth_prob"])
    return model_kwargs


def source_name(path: str | Path) -> str:
    path = Path(path)
    if path.name in {"best.pth", "last.pth"}:
        return path.parent.name
    return path.stem


def split_frame(
    df: pd.DataFrame,
    split: str,
    seed: int,
    val_ratio: float,
    limit: int,
) -> pd.DataFrame:
    splits = make_splits(df, val_ratio=val_ratio, seed=seed)
    frame = getattr(splits, split).copy()
    if limit > 0 and limit < len(frame):
        frame = frame.sample(n=limit, random_state=seed).copy()
        print(f"Debug limit: evaluating {len(frame)} {split} samples.")
    return frame


@torch.inference_mode()
def predict_checkpoint(
    checkpoint_path: Path,
    frame: pd.DataFrame,
    split: str,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    cfg = checkpoint.get("config", {})
    class_names = list(checkpoint.get("class_names", CLASS_NAMES))
    checkpoint_pretrained = checkpoint.get("model_format") == "trainable_only"
    model = create_model(
        cfg.get("model", "swin_t"),
        num_classes=len(class_names),
        pretrained=checkpoint_pretrained,
        head_dropout=float(cfg.get("head_dropout", 0.0)),
        freeze_backbone=bool(cfg.get("freeze_backbone", False)),
        grad_checkpointing=bool(cfg.get("grad_checkpointing", False)),
        **model_kwargs_from_config(cfg),
    ).to(device)
    load_checkpoint(checkpoint_path, model, device)
    model.eval()

    transform = WaferMapTransform(
        image_size=int(cfg.get("image_size", 224)),
        train=False,
        input_mode=cfg.get("input_mode", "palette"),
        normalize=cfg.get("normalize", "imagenet"),
        resize_mode=cfg.get("resize_mode", "stretch"),
    )
    dataset = LSWMDDataset(frame, transform)
    workers = args.workers if args.workers is not None else int(cfg.get("workers", 8))
    batch_size = args.batch_size or int(cfg.get("eval_batch_size", cfg.get("batch_size", 128)))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
        persistent_workers=workers > 0,
    )
    default_tta = int(cfg.get("tta_test" if split == "test" else "tta_val", 1))
    tta = args.tta if args.tta is not None else default_tta

    probs: list[np.ndarray] = []
    y_true: list[np.ndarray] = []
    for x, y in tqdm(loader, desc=f"predict {checkpoint_path.parent.name}/{split}", leave=False):
        x = x.to(device, non_blocking=True)
        logits = []
        for op in range(max(1, min(int(tta), 8))):
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits.append(model(d4_tensor_batch(x, op)))
        prob = torch.softmax(torch.stack(logits).mean(dim=0), dim=1)
        probs.append(prob.cpu().numpy())
        y_true.append(y.numpy())

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return class_names, np.concatenate(y_true), np.concatenate(probs)


def predict_geometric(
    calibrator_path: Path,
    frame: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    with calibrator_path.open("rb") as handle:
        payload = pickle.load(handle)
    model = payload["model"]
    class_names = list(payload.get("class_names", CLASS_NAMES))
    x = extract_feature_matrix(
        frame["waferMap"].to_numpy(),
        n_jobs=int(args.geometric_jobs),
        chunksize=int(args.geometric_chunksize),
    )
    y_true = np.array([class_names.index(label) for label in frame["_label"].values], dtype=np.int64)
    prob = model.predict_proba(x)
    if prob.shape[1] != len(class_names):
        raise RuntimeError("Geometric calibrator probability shape does not match class_names.")
    return class_names, y_true, prob.astype("float32")


def parse_weights(raw: str, source_count: int) -> np.ndarray | None:
    if not raw:
        return None
    weights = np.array([float(x.strip()) for x in raw.split(",") if x.strip()], dtype="float64")
    if len(weights) != source_count:
        raise ValueError(f"--weights expected {source_count} comma-separated values, got {len(weights)}.")
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("--weights must be non-negative and sum to a positive value.")
    return weights / weights.sum()


def metric_value(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], metric: str) -> float:
    metrics = compute_metrics(y_true, y_pred, class_names)
    return float(metrics[metric])


def search_weights(
    probs: list[np.ndarray],
    y_true: np.ndarray,
    class_names: list[str],
    metric: str,
    samples: int,
    seed: int,
) -> tuple[np.ndarray, float]:
    source_count = len(probs)
    stack = np.stack(probs, axis=0).astype("float32")
    candidates = [np.full(source_count, 1.0 / source_count, dtype="float64")]
    candidates.extend(np.eye(source_count, dtype="float64"))
    if samples > 0:
        rng = np.random.default_rng(seed)
        candidates.extend(rng.dirichlet(np.ones(source_count), size=samples))

    best_weight = candidates[0]
    best_score = -1.0
    for start in range(0, len(candidates), 256):
        weights = np.asarray(candidates[start : start + 256], dtype="float32")
        ens = np.einsum("sm,mnc->snc", weights, stack, optimize=True)
        preds = ens.argmax(axis=2)
        if metric == "accuracy":
            scores = (preds == y_true[None, :]).mean(axis=1)
            index = int(scores.argmax())
            if float(scores[index]) > best_score:
                best_score = float(scores[index])
                best_weight = weights[index].astype("float64")
        else:
            for offset, pred in enumerate(preds):
                score = metric_value(y_true, pred, class_names, metric)
                if score > best_score:
                    best_score = score
                    best_weight = weights[offset].astype("float64")
    return best_weight / best_weight.sum(), best_score


def weighted_average(probs: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    stack = np.stack(probs, axis=0).astype("float32")
    return np.einsum("m,mnc->nc", weights.astype("float32"), stack, optimize=True)


def collect_predictions(
    checkpoints: list[Path],
    calibrator_path: Path | None,
    frame: pd.DataFrame,
    split: str,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[str], np.ndarray, list[str], list[np.ndarray]]:
    class_names: list[str] | None = None
    y_true: np.ndarray | None = None
    names: list[str] = []
    probs: list[np.ndarray] = []

    for checkpoint_path in checkpoints:
        ckpt_class_names, ckpt_y_true, ckpt_prob = predict_checkpoint(checkpoint_path, frame, split, args, device)
        if class_names is None:
            class_names = ckpt_class_names
            y_true = ckpt_y_true
        elif ckpt_class_names != class_names or not np.array_equal(ckpt_y_true, y_true):
            raise RuntimeError(f"Checkpoint {checkpoint_path} does not match ensemble class/order.")
        names.append(source_name(checkpoint_path))
        probs.append(ckpt_prob)

    if calibrator_path is not None:
        geo_class_names, geo_y_true, geo_prob = predict_geometric(calibrator_path, frame, args)
        if class_names is None:
            class_names = geo_class_names
            y_true = geo_y_true
        elif geo_class_names != class_names or not np.array_equal(geo_y_true, y_true):
            raise RuntimeError(f"Calibrator {calibrator_path} does not match ensemble class/order.")
        names.append(source_name(calibrator_path))
        probs.append(geo_prob)

    if class_names is None or y_true is None or not probs:
        raise ValueError("Provide at least one checkpoint or --geometric-calibrator.")
    return class_names, y_true, names, probs


def save_predictions(
    path: Path,
    frame: pd.DataFrame,
    y_true: np.ndarray,
    prob: np.ndarray,
    class_names: list[str],
) -> None:
    pred = prob.argmax(axis=1)
    output = pd.DataFrame(
        {
            "row_id": frame["_row_id"].to_numpy(),
            "label": [class_names[i] for i in y_true],
            "prediction": [class_names[i] for i in pred],
            "confidence": prob.max(axis=1),
        }
    )
    for index, name in enumerate(class_names):
        output[f"prob_{name}"] = prob[:, index]
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    enable_fast_training()
    device = auto_device()
    checkpoint_paths = [project_path(path) for path in args.checkpoints]
    calibrator_path = project_path(args.geometric_calibrator) if args.geometric_calibrator else None

    first_cfg: dict[str, Any] = {}
    if checkpoint_paths:
        first_cfg = torch.load(checkpoint_paths[0], map_location="cpu").get("config", {})
    seed = int(args.seed if args.seed is not None else first_cfg.get("seed", 42))
    val_ratio = float(args.val_ratio if args.val_ratio is not None else first_cfg.get("val_ratio", 0.1))
    df = load_dataframe(project_path(args.data))

    target_frame = split_frame(df, args.split, seed=seed, val_ratio=val_ratio, limit=int(args.limit))
    class_names, y_true, names, probs = collect_predictions(
        checkpoint_paths,
        calibrator_path,
        target_frame,
        args.split,
        args,
        device,
    )

    temperatures = [1.0] * len(probs)
    temperature_summary: dict[str, dict[str, float]] = {}
    if args.calibrate_temperature:
        calibration_frame = split_frame(
            df,
            args.calibration_split,
            seed=seed,
            val_ratio=val_ratio,
            limit=int(args.calibration_limit),
        )
        original_tta = args.tta
        args.tta = int(args.calibration_tta)
        _, calibration_y, calibration_names, calibration_probs = collect_predictions(
            checkpoint_paths,
            calibrator_path,
            calibration_frame,
            args.calibration_split,
            args,
            device,
        )
        args.tta = original_tta
        if calibration_names != names:
            raise RuntimeError("Temperature calibration sources do not match target sources.")
        temperatures, temperature_summary = fit_temperatures(
            calibration_probs,
            calibration_y,
            names,
            min_temp=float(args.temperature_min),
            max_temp=float(args.temperature_max),
            steps=int(args.temperature_steps),
        )
        probs = calibrate_prob_list(probs, temperatures)

    weights = parse_weights(args.weights, len(probs))
    search_score = None
    if weights is None and args.weight_search:
        search_frame = split_frame(
            df,
            args.weight_search_split,
            seed=seed,
            val_ratio=val_ratio,
            limit=int(args.weight_search_limit),
        )
        original_tta = args.tta
        args.tta = int(args.weight_search_tta)
        _, search_y, search_names, search_probs = collect_predictions(
            checkpoint_paths,
            calibrator_path,
            search_frame,
            args.weight_search_split,
            args,
            device,
        )
        args.tta = original_tta
        if search_names != names:
            raise RuntimeError("Weight-search sources do not match target sources.")
        if args.calibrate_temperature:
            search_probs = calibrate_prob_list(search_probs, temperatures)
        weights, search_score = search_weights(
            search_probs,
            search_y,
            class_names,
            metric=str(args.weight_search_metric),
            samples=int(args.weight_search_samples),
            seed=seed,
        )
    elif weights is None:
        weights = np.full(len(probs), 1.0 / len(probs), dtype="float64")

    ensemble_prob = weighted_average(probs, weights)
    y_pred = ensemble_prob.argmax(axis=1)
    metrics = compute_metrics(y_true, y_pred, class_names)

    out_dir = project_path(args.out_dir) / args.split
    save_metrics(metrics, out_dir, class_names)
    save_predictions(out_dir / "predictions.csv", target_frame, y_true, ensemble_prob, class_names)
    save_json(
        {
            "split": args.split,
            "sources": names,
            "weights": {name: float(weight) for name, weight in zip(names, weights.tolist())},
            "weight_search": bool(args.weight_search),
            "weight_search_metric": args.weight_search_metric,
            "weight_search_score": search_score,
            "temperature_calibration": bool(args.calibrate_temperature),
            "temperatures": {name: float(temp) for name, temp in zip(names, temperatures)},
            "temperature_summary": temperature_summary,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        },
        out_dir / "ensemble_summary.json",
    )
    print(
        f"{args.split} ensemble accuracy={metrics['accuracy']:.5f}, "
        f"macro_f1={metrics['macro_f1']:.5f}, weighted_f1={metrics['weighted_f1']:.5f}"
    )
    print("Weights:", {name: round(float(weight), 4) for name, weight in zip(names, weights.tolist())})


if __name__ == "__main__":
    main()
