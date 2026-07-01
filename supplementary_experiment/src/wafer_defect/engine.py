"""Training and evaluation loops."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from .losses import SoftTargetCrossEntropy, mixup_batch
from .metrics import compute_metrics
from .transforms import d4_tensor_batch


@dataclass
class EpochResult:
    loss: float
    accuracy: float
    steps: int = 0
    global_step: int = 0
    stopped_early: bool = False


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    num_classes: int,
    scaler: GradScaler | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    amp: bool = True,
    mixup_alpha: float = 0.0,
    grad_clip: float = 1.0,
    grad_accum_steps: int = 1,
    start_step: int = 0,
    global_step: int = 0,
    running_loss_sum: float = 0.0,
    running_correct: int = 0,
    running_total: int = 0,
    checkpoint_callback: Callable[[dict[str, Any]], None] | None = None,
    checkpoint_every_steps: int = 0,
    stop_requested: Callable[[], bool] | None = None,
) -> EpochResult:
    model.train()
    total_loss = float(running_loss_sum)
    total_correct = int(running_correct)
    total = int(running_total)
    use_mixup = mixup_alpha > 0
    soft_criterion = SoftTargetCrossEntropy()
    grad_accum_steps = max(1, int(grad_accum_steps))
    start_step = max(0, int(start_step))
    global_step = max(0, int(global_step))
    checkpoint_every_steps = max(0, int(checkpoint_every_steps))

    def save_progress(step: int, reason: str) -> None:
        if checkpoint_callback is None:
            return
        checkpoint_callback(
            {
                "epoch": epoch,
                "epoch_step": step,
                "global_step": global_step,
                "running_loss_sum": total_loss,
                "running_correct": total_correct,
                "running_total": total,
                "reason": reason,
                "complete_epoch": False,
            }
        )

    progress = tqdm(loader, desc=f"train {epoch}", leave=False)
    optimizer.zero_grad(set_to_none=True)
    for step, (x, y) in enumerate(progress, start=1):
        if step <= start_step:
            continue

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer_updated = False

        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            if use_mixup:
                mixed_x, mixed_y = mixup_batch(x, y, num_classes, mixup_alpha)
                logits = model(mixed_x)
                loss = soft_criterion(logits, mixed_y)
            else:
                logits = model(x)
                loss = criterion(logits, y)
            backward_loss = loss / grad_accum_steps

        should_step = step % grad_accum_steps == 0 or step == len(loader)
        if scaler is not None and amp and device.type == "cuda":
            scaler.scale(backward_loss).backward()
            if should_step:
                scale_before = scaler.get_scale()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                optimizer_updated = scaler.get_scale() >= scale_before
                if scheduler is not None and optimizer_updated:
                    scheduler.step()
        else:
            backward_loss.backward()
            if should_step:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()
                optimizer_updated = True

        batch_size = y.size(0)
        total += batch_size
        total_loss += float(loss.detach()) * batch_size
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        progress.set_postfix(loss=total_loss / total, acc=total_correct / total)

        if should_step:
            if optimizer_updated:
                global_step += 1
            if stop_requested is not None and stop_requested():
                save_progress(step, "interrupt")
                return EpochResult(
                    loss=total_loss / max(total, 1),
                    accuracy=total_correct / max(total, 1),
                    steps=step,
                    global_step=global_step,
                    stopped_early=True,
                )
            if (
                optimizer_updated
                and checkpoint_every_steps > 0
                and global_step > 0
                and global_step % checkpoint_every_steps == 0
            ):
                save_progress(step, "periodic")

    return EpochResult(
        loss=total_loss / max(total, 1),
        accuracy=total_correct / max(total, 1),
        steps=len(loader),
        global_step=global_step,
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
    amp: bool = True,
    tta: int = 1,
) -> tuple[EpochResult, dict, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total = 0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []

    progress = tqdm(loader, desc="eval", leave=False)
    for x, y in progress:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = _forward_tta(model, x, max(1, tta))
            loss = criterion(logits, y)

        pred = logits.argmax(dim=1)
        batch_size = y.size(0)
        total += batch_size
        total_loss += float(loss.detach()) * batch_size
        all_true.append(y.detach().cpu().numpy())
        all_pred.append(pred.detach().cpu().numpy())
        progress.set_postfix(loss=total_loss / total)

    y_true = np.concatenate(all_true) if all_true else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_pred) if all_pred else np.array([], dtype=np.int64)
    metrics = compute_metrics(y_true, y_pred, class_names)
    return EpochResult(total_loss / max(total, 1), metrics["accuracy"]), metrics, y_true, y_pred


def _forward_tta(model: nn.Module, x: torch.Tensor, tta: int) -> torch.Tensor:
    if tta <= 1:
        return model(x)
    logits = []
    for op in range(min(tta, 8)):
        logits.append(model(d4_tensor_batch(x, op)))
    return torch.stack(logits, dim=0).mean(dim=0)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    class_names: list[str],
    best_metric: float,
    config: dict,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: GradScaler | None = None,
    history: list[dict[str, Any]] | None = None,
    epoch_step: int = 0,
    global_step: int = 0,
    rng_state: dict[str, Any] | None = None,
    running_train: dict[str, Any] | None = None,
    complete_epoch: bool = True,
    reason: str = "epoch_end",
    force_optimizer: bool = False,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_trainable_only = bool(config.get("save_trainable_only", False))
    payload = {
        "epoch": epoch,
        "class_names": class_names,
        "best_metric": best_metric,
        "config": config,
        "model_format": "trainable_only" if save_trainable_only else "full",
        "epoch_step": int(epoch_step),
        "global_step": int(global_step),
        "complete_epoch": bool(complete_epoch),
        "reason": reason,
    }
    if history is not None:
        payload["history"] = history
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    if rng_state is not None:
        payload["rng_state"] = rng_state
    if running_train is not None:
        payload["running_train"] = running_train
    if force_optimizer or bool(config.get("save_optimizer", True)):
        payload["optimizer"] = optimizer.state_dict()
        payload["optimizer_included"] = True
    else:
        payload["optimizer_included"] = False
    if save_trainable_only:
        trainable_names = {name for name, param in model.named_parameters() if param.requires_grad}
        payload["model_trainable"] = {
            name: tensor for name, tensor in model.state_dict().items() if name in trainable_names
        }
        payload["model_trainable_names"] = sorted(trainable_names)
    else:
        payload["model"] = model.state_dict()
    tmp_path = path.with_name(f"{path.name}.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(path: str | Path, model: nn.Module, device: torch.device) -> dict:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if "model_trainable" in checkpoint:
        model.load_state_dict(checkpoint["model_trainable"], strict=False)
    else:
        state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
        model.load_state_dict(state_dict, strict=True)
    return checkpoint
