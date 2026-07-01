"""Training and prediction loops."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
) -> EpochResult:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0
    soft_criterion = SoftTargetCrossEntropy()
    grad_accum_steps = max(1, int(grad_accum_steps))
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(loader, desc=f"train {epoch}", leave=False)
    for step, (x, y) in enumerate(progress, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            if mixup_alpha > 0:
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
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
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
        batch = y.size(0)
        total += batch
        total_loss += float(loss.detach()) * batch
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        progress.set_postfix(loss=total_loss / max(1, total), acc=total_correct / max(1, total))
    return EpochResult(total_loss / max(1, total), total_correct / max(1, total), steps=len(loader))


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool = True, tta: int = 1) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    model.eval()
    probs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    row_ids: list[np.ndarray] = []
    for batch in tqdm(loader, desc="predict", leave=False):
        if len(batch) == 3:
            x, y, meta = batch
            ys.append(y.numpy())
            row_ids.append(np.asarray(meta["row_id"], dtype=np.int64))
        elif len(batch) == 2 and torch.is_tensor(batch[1]):
            x, y = batch
            ys.append(y.numpy())
        else:
            x, rid = batch
            row_ids.append(np.asarray(rid, dtype=np.int64))
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = forward_tta(model, x, max(1, int(tta)))
        probs.append(torch.softmax(logits, dim=1).detach().cpu().numpy())
    y_arr = np.concatenate(ys).astype(np.int64) if ys else None
    row_arr = np.concatenate(row_ids).astype(np.int64) if row_ids else np.arange(sum(len(p) for p in probs), dtype=np.int64)
    return row_arr, y_arr, np.concatenate(probs).astype(np.float64)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, class_names: list[str], amp: bool = True, tta: int = 1) -> tuple[EpochResult, dict, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total = 0
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    for x, y in tqdm(loader, desc="eval", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = forward_tta(model, x, max(1, int(tta)))
            loss = criterion(logits, y)
        pred = logits.argmax(dim=1)
        total += y.size(0)
        total_loss += float(loss.detach()) * y.size(0)
        y_true.append(y.detach().cpu().numpy())
        y_pred.append(pred.detach().cpu().numpy())
    yt = np.concatenate(y_true).astype(np.int64) if y_true else np.array([], dtype=np.int64)
    yp = np.concatenate(y_pred).astype(np.int64) if y_pred else np.array([], dtype=np.int64)
    metrics = compute_metrics(yt, yp, class_names)
    return EpochResult(total_loss / max(1, total), metrics["accuracy"]), metrics, yt, yp


def forward_tta(model: nn.Module, x: torch.Tensor, tta: int) -> torch.Tensor:
    if tta <= 1:
        return model(x)
    logits = [model(d4_tensor_batch(x, op)) for op in range(min(8, int(tta)))]
    return torch.stack(logits, dim=0).mean(dim=0)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    class_names: list[str],
    best_metric: float,
    config: dict,
    history: list[dict[str, Any]] | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: GradScaler | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": int(epoch),
            "class_names": class_names,
            "best_metric": float(best_metric),
            "config": config,
            "history": history or [],
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
        },
        path,
    )


def load_checkpoint(path: str | Path, model: nn.Module, device: torch.device) -> dict:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state, strict=True)
    model.to(device)
    return checkpoint if isinstance(checkpoint, dict) else {}
