#!/usr/bin/env python
"""Evaluate a saved Swin checkpoint on the official WM-811K split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from wafer_defect.constants import CLASS_NAMES
from wafer_defect.dataset import LSWMDDataset, load_dataframe, make_splits
from wafer_defect.engine import evaluate, load_checkpoint
from wafer_defect.losses import effective_num_class_weights
from wafer_defect.metrics import save_metrics
from wafer_defect.models import create_model
from wafer_defect.transforms import WaferMapTransform
from wafer_defect.utils import auto_device, enable_fast_training, worker_init_fn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/swin_tiny/best.pth")
    parser.add_argument("--data", default="../dataset/LSWMD.pkl")
    parser.add_argument("--split", choices=["test", "val", "train"], default="test")
    parser.add_argument("--out-dir", default="outputs/eval")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--tta", type=int, default=None)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    enable_fast_training()
    device = auto_device()

    checkpoint_path = ROOT / args.checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    cfg = checkpoint.get("config", {})
    class_names = checkpoint.get("class_names", CLASS_NAMES)
    checkpoint_pretrained = checkpoint.get("model_format") == "trainable_only"

    model_kwargs = dict(cfg.get("model_kwargs") or {})
    if cfg.get("stochastic_depth_prob") is not None:
        model_kwargs["stochastic_depth_prob"] = float(cfg["stochastic_depth_prob"])
    model = create_model(
        cfg.get("model", "swin_t"),
        num_classes=len(class_names),
        pretrained=checkpoint_pretrained,
        head_dropout=float(cfg.get("head_dropout", 0.0)),
        freeze_backbone=bool(cfg.get("freeze_backbone", False)),
        grad_checkpointing=bool(cfg.get("grad_checkpointing", False)),
        **model_kwargs,
    ).to(device)
    load_checkpoint(checkpoint_path, model, device)

    df = load_dataframe(ROOT / args.data)
    splits = make_splits(df, val_ratio=float(cfg.get("val_ratio", 0.1)), seed=int(cfg.get("seed", 42)))
    frame = getattr(splits, args.split)
    if args.limit > 0 and args.limit < len(frame):
        frame = frame.sample(n=args.limit, random_state=int(cfg.get("seed", 42))).copy()
        print(f"Debug limit: evaluating {len(frame)} samples.")
    transform = WaferMapTransform(
        image_size=int(cfg.get("image_size", 224)),
        train=False,
        input_mode=cfg.get("input_mode", "palette"),
        normalize=cfg.get("normalize", "imagenet"),
        resize_mode=cfg.get("resize_mode", "stretch"),
    )
    dataset = LSWMDDataset(frame, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size or int(cfg.get("eval_batch_size", cfg.get("batch_size", 128))),
        shuffle=False,
        num_workers=args.workers if args.workers is not None else int(cfg.get("workers", 8)),
        pin_memory=device.type == "cuda",
        worker_init_fn=worker_init_fn,
        persistent_workers=(args.workers if args.workers is not None else int(cfg.get("workers", 8))) > 0,
    )
    weights = effective_num_class_weights(dataset.targets, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    result, metrics, _, _ = evaluate(
        model,
        loader,
        criterion,
        device,
        class_names,
        amp=bool(cfg.get("amp", True)),
        tta=args.tta if args.tta is not None else int(cfg.get("tta_test", 8)),
    )
    out_dir = ROOT / args.out_dir / args.split
    save_metrics(metrics, out_dir, class_names)
    print(f"{args.split} accuracy={result.accuracy:.5f}, macro_f1={metrics['macro_f1']:.5f}")


if __name__ == "__main__":
    main()
