#!/usr/bin/env python
"""Train a Swin Transformer on the labeled WM-811K wafer maps."""

from __future__ import annotations

import argparse
import math
import random
import signal
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from wafer_defect.constants import CLASS_NAMES
from wafer_defect.dataset import (
    LSWMDDataset,
    class_counts,
    load_dataframe,
    make_splits,
    make_weighted_sampler,
)
from wafer_defect.engine import evaluate, load_checkpoint, save_checkpoint, train_one_epoch
from wafer_defect.losses import effective_num_class_weights
from wafer_defect.metrics import save_metrics
from wafer_defect.models import create_model, is_classifier_parameter, trainable_parameter_summary
from wafer_defect.transforms import WaferMapTransform
from wafer_defect.utils import (
    auto_device,
    enable_fast_training,
    load_config,
    save_json,
    set_seed,
    worker_init_fn,
)


DEFAULTS: dict[str, Any] = {
    "data": "../dataset/LSWMD.pkl",
    "out_dir": "outputs/swin_tiny",
    "model": "swin_t",
    "pretrained": True,
    "epochs": 30,
    "batch_size": 128,
    "grad_accum_steps": 1,
    "eval_batch_size": 256,
    "workers": 8,
    "image_size": 224,
    "input_mode": "palette",
    "normalize": "imagenet",
    "resize_mode": "pad",
    "val_ratio": 0.1,
    "seed": 42,
    "lr": 5.0e-5,
    "head_lr_factor": 1.0,
    "min_lr_factor": 0.05,
    "weight_decay": 0.05,
    "warmup_epochs": 3,
    "label_smoothing": 0.05,
    "class_weight_beta": 0.999,
    "max_class_weight": 10.0,
    "weighted_sampler": True,
    "sampler_power": 0.5,
    "mixup_alpha": 0.0,
    "head_dropout": 0.2,
    "stochastic_depth_prob": None,
    "freeze_backbone": False,
    "grad_checkpointing": False,
    "random_die_dropout": 0.02,
    "amp": True,
    "grad_clip": 1.0,
    "tta_val": 1,
    "tta_test": 8,
    "test_every": 0,
    "monitor_metric": "accuracy",
    "limit_train": 0,
    "limit_val": 0,
    "limit_test": 0,
    "resume": "",
    "checkpoint_every_steps": 0,
    "resume_checkpoint_name": "resume.pth",
    "pseudo_label_csv": "",
    "pseudo_label_min_conf": 0.995,
    "train_on_all_labeled": False,
    "save_trainable_only": False,
    "save_optimizer": True,
    "save_resume_optimizer": True,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/swin_tiny.yaml")
    for key, default in DEFAULTS.items():
        arg = "--" + key.replace("_", "-")
        if isinstance(default, bool):
            parser.add_argument(arg, dest=key, action="store_true", default=None)
            parser.add_argument("--no-" + key.replace("_", "-"), dest=key, action="store_false")
        elif isinstance(default, int):
            parser.add_argument(arg, type=int, default=None)
        elif isinstance(default, float) or default is None:
            parser.add_argument(arg, type=float, default=None)
        else:
            parser.add_argument(arg, default=None)
    return parser.parse_args()


def merged_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    cfg.update(load_config(args.config))
    for key in DEFAULTS:
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    return cfg


def maybe_append_pseudo_labels(train: pd.DataFrame, unlabeled: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    csv_path = str(cfg.get("pseudo_label_csv") or "")
    if not csv_path:
        return train
    pseudo = pd.read_csv(csv_path)
    min_conf = float(cfg.get("pseudo_label_min_conf", 0.995))
    pseudo = pseudo[pseudo["confidence"] >= min_conf].copy()
    if pseudo.empty:
        print(f"No pseudo labels above confidence {min_conf:.3f}; using supervised data only.")
        return train

    pseudo = pseudo[["row_id", "pseudo_label", "confidence"]].drop_duplicates("row_id")
    add = unlabeled.merge(pseudo, left_on="_row_id", right_on="row_id", how="inner")
    add = add[add["pseudo_label"].isin(CLASS_NAMES)].copy()
    add["_label"] = add["pseudo_label"]
    add["_split"] = "Pseudo"
    merged = pd.concat([train, add[train.columns]], ignore_index=True)
    print(f"Added {len(add)} pseudo-labeled samples with confidence >= {min_conf:.3f}.")
    return merged


def maybe_limit_frame(frame: pd.DataFrame, limit: int, seed: int, name: str) -> pd.DataFrame:
    if limit <= 0 or limit >= len(frame):
        return frame
    limited = frame.sample(n=limit, random_state=seed).copy()
    print(f"Debug limit: using {len(limited)} {name} samples instead of {len(frame)}.")
    return limited


def build_scheduler(optimizer: torch.optim.Optimizer, steps_per_epoch: int, cfg: dict[str, Any]):
    total_steps = max(1, int(cfg["epochs"]) * max(1, steps_per_epoch))
    warmup_steps = int(float(cfg["warmup_epochs"]) * max(1, steps_per_epoch))
    min_factor = float(cfg["min_lr_factor"])

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1.0e-6, (step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_factor + 0.5 * (1.0 - min_factor) * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_optimizer(model: torch.nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    lr = float(cfg["lr"])
    head_lr_factor = float(cfg.get("head_lr_factor", 1.0))
    weight_decay = float(cfg["weight_decay"])
    trainable_params = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
    if not trainable_params:
        raise ValueError("Model has no trainable parameters.")
    if head_lr_factor == 1.0:
        return torch.optim.AdamW([param for _, param in trainable_params], lr=lr, weight_decay=weight_decay)

    head_params = []
    backbone_params = []
    for name, param in trainable_params:
        if is_classifier_parameter(name):
            head_params.append(param)
        else:
            backbone_params.append(param)
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr * head_lr_factor})
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    try:
        if "python" in state:
            random.setstate(state["python"])
        if "numpy" in state:
            np.random.set_state(state["numpy"])
        if "torch" in state:
            torch.set_rng_state(state["torch"])
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
    except Exception as exc:  # pragma: no cover - defensive for older checkpoints.
        print(f"Warning: failed to restore RNG state: {exc}")


def resolve_project_path(path: str | Path) -> Path:
    resolved = Path(str(path))
    if resolved.is_absolute():
        return resolved
    return ROOT / resolved


def resolve_output_path(path: str | Path, out_dir: Path) -> Path:
    resolved = Path(str(path))
    if resolved.is_absolute():
        return resolved
    return out_dir / resolved


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def main() -> None:
    args = parse_args()
    cfg = merged_config(args)
    out_dir = ROOT / str(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg, out_dir / "config_resolved.json")
    resume_checkpoint_name = str(cfg.get("resume_checkpoint_name") or "")
    resume_checkpoint_path = resolve_output_path(resume_checkpoint_name, out_dir) if resume_checkpoint_name else None
    stop_state: dict[str, Any] = {"requested": False, "signal": None}

    def request_stop(signum: int, _frame: Any) -> None:
        stop_state["requested"] = True
        stop_state["signal"] = signum
        print(f"\nReceived signal {signum}; saving a resume checkpoint at the next optimizer step.")

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    set_seed(int(cfg["seed"]))
    enable_fast_training()
    device = auto_device()
    print(f"Device: {device}")

    data_path = ROOT / str(cfg["data"])
    print(f"Loading dataset: {data_path}")
    df = load_dataframe(data_path)
    splits = make_splits(
        df,
        val_ratio=float(cfg["val_ratio"]),
        seed=int(cfg["seed"]),
        train_on_all_labeled=bool(cfg["train_on_all_labeled"]),
    )
    train_frame = maybe_append_pseudo_labels(splits.train, splits.unlabeled, cfg)
    train_frame = maybe_limit_frame(train_frame, int(cfg["limit_train"]), int(cfg["seed"]), "train")
    val_frame = maybe_limit_frame(splits.val, int(cfg["limit_val"]), int(cfg["seed"]), "val")
    test_frame = maybe_limit_frame(splits.test, int(cfg["limit_test"]), int(cfg["seed"]), "test")
    print("Train counts:", class_counts(train_frame["_label"]))
    print("Val counts:", class_counts(val_frame["_label"]) if len(val_frame) else {})
    print("Test counts:", class_counts(test_frame["_label"]))
    save_json(
        {
            "train": class_counts(train_frame["_label"]),
            "val": class_counts(val_frame["_label"]) if len(val_frame) else {},
            "test": class_counts(test_frame["_label"]),
            "unlabeled": int(len(splits.unlabeled)),
        },
        out_dir / "split_counts.json",
    )

    train_tf = WaferMapTransform(
        image_size=int(cfg["image_size"]),
        train=True,
        input_mode=str(cfg["input_mode"]),
        normalize=str(cfg["normalize"]),
        resize_mode=str(cfg["resize_mode"]),
        random_die_dropout=float(cfg["random_die_dropout"]),
    )
    eval_tf = WaferMapTransform(
        image_size=int(cfg["image_size"]),
        train=False,
        input_mode=str(cfg["input_mode"]),
        normalize=str(cfg["normalize"]),
        resize_mode=str(cfg["resize_mode"]),
    )
    train_ds = LSWMDDataset(train_frame, train_tf)
    val_ds = LSWMDDataset(val_frame, eval_tf)
    test_ds = LSWMDDataset(test_frame, eval_tf)

    sampler = make_weighted_sampler(train_ds, power=float(cfg["sampler_power"])) if cfg["weighted_sampler"] else None
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["batch_size"]),
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=int(cfg["workers"]),
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
        persistent_workers=int(cfg["workers"]) > 0,
    )
    eval_batch_size = int(cfg["eval_batch_size"] or cfg["batch_size"])
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=int(cfg["workers"]),
        pin_memory=device.type == "cuda",
        persistent_workers=int(cfg["workers"]) > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=int(cfg["workers"]),
        pin_memory=device.type == "cuda",
        persistent_workers=int(cfg["workers"]) > 0,
    )

    model_kwargs = dict(cfg.get("model_kwargs") or {})
    if cfg.get("stochastic_depth_prob") is not None:
        model_kwargs["stochastic_depth_prob"] = float(cfg["stochastic_depth_prob"])
    model = create_model(
        str(cfg["model"]),
        num_classes=len(CLASS_NAMES),
        pretrained=bool(cfg["pretrained"]),
        head_dropout=float(cfg["head_dropout"]),
        freeze_backbone=bool(cfg.get("freeze_backbone", False)),
        grad_checkpointing=bool(cfg.get("grad_checkpointing", False)),
        **model_kwargs,
    ).to(device)
    param_summary = trainable_parameter_summary(model)
    save_json(param_summary, out_dir / "parameter_summary.json")
    print(
        "Parameters: "
        f"trainable={param_summary['trainable']:,} / total={param_summary['total']:,} "
        f"({param_summary['trainable_pct']:.2f}%)"
    )

    optimizer = build_optimizer(model, cfg)
    optimizer_steps_per_epoch = math.ceil(len(train_loader) / max(1, int(cfg["grad_accum_steps"])))
    scheduler = build_scheduler(optimizer, optimizer_steps_per_epoch, cfg)

    weights = effective_num_class_weights(
        train_ds.targets,
        num_classes=len(CLASS_NAMES),
        beta=float(cfg["class_weight_beta"]),
        max_weight=float(cfg["max_class_weight"]),
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(cfg["label_smoothing"]))
    scaler = GradScaler(device.type, enabled=bool(cfg["amp"]) and device.type == "cuda")

    start_epoch = 1
    start_step = 0
    global_step = 0
    best_metric = -1.0
    history: list[dict[str, Any]] = []
    resume_running_train: dict[str, Any] = {}
    if cfg["resume"]:
        resume_path = resolve_project_path(str(cfg["resume"]))
        checkpoint = load_checkpoint(resume_path, model, device)
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        else:
            print("Warning: checkpoint has no optimizer state; resume will not be optimizer-exact.")
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        if "rng_state" in checkpoint:
            restore_rng_state(checkpoint["rng_state"])
        history = list(checkpoint.get("history", []))
        checkpoint_epoch = int(checkpoint.get("epoch", 0))
        checkpoint_step = int(checkpoint.get("epoch_step", 0))
        complete_epoch = bool(checkpoint.get("complete_epoch", True))
        global_step = int(checkpoint.get("global_step", 0))
        best_metric = float(checkpoint.get("best_metric", -1.0))
        if not complete_epoch and checkpoint_step > 0:
            start_epoch = checkpoint_epoch
            start_step = checkpoint_step
            resume_running_train = dict(checkpoint.get("running_train") or {})
            print(
                f"Resumed from {display_path(resume_path)}: "
                f"epoch {start_epoch}, batch {start_step}/{len(train_loader)}, global_step {global_step}."
            )
        else:
            start_epoch = checkpoint_epoch + 1
            print(
                f"Resumed from {display_path(resume_path)}: "
                f"completed epoch {checkpoint_epoch}, next epoch {start_epoch}, global_step {global_step}."
            )
        del checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()

    monitor_loader = val_loader if len(val_ds) else test_loader
    monitor_name = "val" if len(val_ds) else "test"
    checkpoint_every_steps = int(cfg.get("checkpoint_every_steps", 0))
    save_resume_optimizer = bool(cfg.get("save_resume_optimizer", True))

    def save_resume_checkpoint(state: dict[str, Any]) -> None:
        if resume_checkpoint_path is None:
            return
        reason = str(state.get("reason", "periodic"))
        running_train = {
            "loss_sum": float(state.get("running_loss_sum", 0.0)),
            "correct": int(state.get("running_correct", 0)),
            "total": int(state.get("running_total", 0)),
        }
        print(f"Saving {reason} checkpoint to {display_path(resume_checkpoint_path)} ...", flush=True)
        save_checkpoint(
            resume_checkpoint_path,
            model,
            optimizer,
            int(state["epoch"]),
            CLASS_NAMES,
            best_metric,
            cfg,
            scheduler=scheduler,
            scaler=scaler,
            history=history,
            epoch_step=int(state.get("epoch_step", 0)),
            global_step=int(state.get("global_step", 0)),
            rng_state=capture_rng_state(),
            running_train=running_train,
            complete_epoch=bool(state.get("complete_epoch", False)),
            reason=reason,
            force_optimizer=save_resume_optimizer,
        )
        print(f"Saved {reason} checkpoint: {display_path(resume_checkpoint_path)}", flush=True)

    for epoch in range(start_epoch, int(cfg["epochs"]) + 1):
        epoch_start_step = start_step if epoch == start_epoch else 0
        epoch_running_train = resume_running_train if epoch_start_step > 0 else {}
        train_result = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch=epoch,
            num_classes=len(CLASS_NAMES),
            scaler=scaler,
            scheduler=scheduler,
            amp=bool(cfg["amp"]),
            mixup_alpha=float(cfg["mixup_alpha"]),
            grad_clip=float(cfg["grad_clip"]),
            grad_accum_steps=int(cfg["grad_accum_steps"]),
            start_step=epoch_start_step,
            global_step=global_step,
            running_loss_sum=float(epoch_running_train.get("loss_sum", 0.0)),
            running_correct=int(epoch_running_train.get("correct", 0)),
            running_total=int(epoch_running_train.get("total", 0)),
            checkpoint_callback=save_resume_checkpoint,
            checkpoint_every_steps=checkpoint_every_steps,
            stop_requested=lambda: bool(stop_state["requested"]),
        )
        global_step = train_result.global_step
        start_step = 0
        resume_running_train = {}
        if train_result.stopped_early:
            if resume_checkpoint_path is not None:
                print(
                    "Training paused. Resume with: "
                    f"python scripts/train.py --config {args.config} --resume {display_path(resume_checkpoint_path)}"
                )
            else:
                print("Training paused, but resume_checkpoint_name is empty so no resume checkpoint was written.")
            return
        eval_result, eval_metrics, _, _ = evaluate(
            model,
            monitor_loader,
            criterion,
            device,
            CLASS_NAMES,
            amp=bool(cfg["amp"]),
            tta=int(cfg["tta_val"]),
        )
        current = {
            "epoch": epoch,
            "train_loss": train_result.loss,
            "train_accuracy": train_result.accuracy,
            f"{monitor_name}_loss": eval_result.loss,
            f"{monitor_name}_accuracy": eval_result.accuracy,
            f"{monitor_name}_macro_f1": eval_metrics["macro_f1"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        if device.type == "cuda":
            current["cuda_max_memory_gb"] = torch.cuda.max_memory_allocated(device) / (1024**3)
        history.append(current)
        save_json(history, out_dir / "history.json")
        print(current)

        monitor_metric = str(cfg.get("monitor_metric", "accuracy"))
        if monitor_metric == "macro_f1":
            score = eval_metrics["macro_f1"]
        elif monitor_metric == "weighted_f1":
            score = eval_metrics["weighted_f1"]
        elif monitor_metric == "accuracy":
            score = eval_metrics["accuracy"]
        else:
            raise ValueError("monitor_metric must be one of: accuracy, macro_f1, weighted_f1")
        if score > best_metric:
            best_metric = score
            save_checkpoint(out_dir / "best.pth", model, optimizer, epoch, CLASS_NAMES, best_metric, cfg)
            save_metrics(eval_metrics, out_dir / f"best_{monitor_name}_metrics", CLASS_NAMES)
            print(f"New best {monitor_name} {monitor_metric}={best_metric:.5f}")

        save_checkpoint(
            out_dir / "last.pth",
            model,
            optimizer,
            epoch,
            CLASS_NAMES,
            best_metric,
            cfg,
            scheduler=scheduler,
            scaler=scaler,
            history=history,
            epoch_step=0,
            global_step=global_step,
            rng_state=capture_rng_state(),
            running_train={"loss_sum": 0.0, "correct": 0, "total": 0},
            complete_epoch=True,
            reason="epoch_end",
        )
        save_resume_checkpoint(
            {
                "epoch": epoch,
                "epoch_step": 0,
                "global_step": global_step,
                "running_loss_sum": 0.0,
                "running_correct": 0,
                "running_total": 0,
                "complete_epoch": True,
                "reason": "epoch_end",
            }
        )
        if stop_state["requested"]:
            print(
                "Training paused after completing the epoch. Resume with: "
                f"python scripts/train.py --config {args.config} --resume "
                f"{display_path(resume_checkpoint_path) if resume_checkpoint_path else display_path(out_dir / 'last.pth')}"
            )
            return

        if int(cfg["test_every"]) > 0 and epoch % int(cfg["test_every"]) == 0:
            test_result, test_metrics, _, _ = evaluate(
                model,
                test_loader,
                criterion,
                device,
                CLASS_NAMES,
                amp=bool(cfg["amp"]),
                tta=1,
            )
            save_metrics(test_metrics, out_dir / f"test_epoch_{epoch:03d}", CLASS_NAMES)
            print(f"Test epoch {epoch}: acc={test_result.accuracy:.5f}, macro_f1={test_metrics['macro_f1']:.5f}")

    best_path = out_dir / "best.pth"
    if best_path.exists():
        load_checkpoint(best_path, model, device)
    test_result, test_metrics, _, _ = evaluate(
        model,
        test_loader,
        criterion,
        device,
        CLASS_NAMES,
        amp=bool(cfg["amp"]),
        tta=int(cfg["tta_test"]),
    )
    save_metrics(test_metrics, out_dir / "test_metrics", CLASS_NAMES)
    print(f"Final test accuracy={test_result.accuracy:.5f}, macro_f1={test_metrics['macro_f1']:.5f}")


if __name__ == "__main__":
    main()
