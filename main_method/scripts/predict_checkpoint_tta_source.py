#!/usr/bin/env python
"""Create an alternate TTA prediction source from existing fold checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import course_max_macro_pipeline as p


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="outputs/course_cnn_aux_v1")
    parser.add_argument("--checkpoint-root", default="")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--source-name", required=True)
    parser.add_argument("--folds", default="all")
    parser.add_argument("--splits", default="oof,holdout")
    parser.add_argument("--tta", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=0)
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def parse_csv_list(raw: str) -> list[str]:
    return [item.strip() for item in str(raw).split(",") if item.strip()]


def predict_table(
    frame,
    cfg: dict,
    checkpoint_path: Path,
    device,
    *,
    tta: int,
    eval_batch_size: int,
    workers: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    model = p.create_model(
        cfg["model"],
        len(p.CLASS_NAMES),
        pretrained=False,
        head_dropout=float(cfg["head_dropout"]),
        grad_checkpointing=bool(cfg.get("grad_checkpointing", False)),
        **dict(cfg.get("model_kwargs") or {}),
    )
    p.load_checkpoint(checkpoint_path, model, device)
    tf = p.WaferMapTransform(
        int(cfg["image_size"]),
        train=False,
        input_mode=cfg["input_mode"],
        normalize=cfg["normalize"],
    )
    ds = p.LSWMDDataset(frame, tf, return_meta=True)
    loader = p.DataLoader(
        ds,
        batch_size=int(eval_batch_size or cfg["eval_batch_size"]),
        shuffle=False,
        num_workers=int(workers if workers >= 0 else cfg["workers"]),
        pin_memory=device.type == "cuda",
        persistent_workers=int(workers if workers >= 0 else cfg["workers"]) > 0,
    )
    return p.predict_proba(model, loader, device, amp=bool(cfg["amp"]), tta=int(tta))


def main() -> None:
    args = parse_args()
    out_root = Path(args.out_dir).resolve()
    checkpoint_root = Path(args.checkpoint_root).resolve() if args.checkpoint_root else out_root
    manifest = p.load_manifest(out_root)
    folds = p.parse_folds(args.folds, manifest)
    df = p.load_dataframe(manifest["data_source"])
    device = p.auto_device()
    print(f"Using device: {device}", flush=True)
    if device.type == "cuda":
        import torch

        print(f"CUDA device: {torch.cuda.get_device_name(0)}", flush=True)

    splits = set(parse_csv_list(args.splits))
    source_name = str(args.source_name)

    if "oof" in splits:
        for fold in folds:
            pred_path = out_root / "oof" / source_name / f"fold_{fold}" / "predictions.csv"
            if pred_path.exists() and not args.force:
                print(f"Skip existing {pred_path}", flush=True)
                continue
            cfg_path = checkpoint_root / "models" / args.run_name / f"fold_{fold}" / "config_resolved.json"
            ckpt_path = checkpoint_root / "models" / args.run_name / f"fold_{fold}" / "best.pth"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            val_ids = p.row_ids_from_csv(out_root / "splits" / f"fold_{fold}_val.csv")
            frame = p.frame_from_row_ids(df, val_ids)
            print(f"Predict OOF fold={fold} rows={len(frame)} tta={args.tta}", flush=True)
            row_ids, y_true, probs = predict_table(
                frame,
                cfg,
                ckpt_path,
                device,
                tta=args.tta,
                eval_batch_size=args.eval_batch_size,
                workers=args.workers,
            )
            p.save_prediction_csv(pred_path, row_ids, probs, y_true=y_true, class_names=p.CLASS_NAMES)
            print(f"Saved {pred_path}", flush=True)

    if "holdout" in splits:
        holdout_ids = p.row_ids_from_csv(out_root / "splits" / "holdout.csv")
        holdout_frame = p.frame_from_row_ids(df, holdout_ids)
        fold_probs: list[np.ndarray] = []
        row_ref: np.ndarray | None = None
        for fold in folds:
            pred_path = out_root / "holdout" / source_name / f"fold_{fold}" / "predictions.csv"
            if pred_path.exists() and not args.force:
                rows, _, probs, _ = p.load_prediction_csv(pred_path, p.CLASS_NAMES)
                print(f"Using cached {pred_path}", flush=True)
            else:
                cfg_path = checkpoint_root / "models" / args.run_name / f"fold_{fold}" / "config_resolved.json"
                ckpt_path = checkpoint_root / "models" / args.run_name / f"fold_{fold}" / "best.pth"
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                print(f"Predict holdout fold={fold} rows={len(holdout_frame)} tta={args.tta}", flush=True)
                rows, _, probs = predict_table(
                    holdout_frame,
                    cfg,
                    ckpt_path,
                    device,
                    tta=args.tta,
                    eval_batch_size=args.eval_batch_size,
                    workers=args.workers,
                )
                p.save_prediction_csv(pred_path, rows, probs, class_names=p.CLASS_NAMES)
                print(f"Saved {pred_path}", flush=True)
            if row_ref is None:
                row_ref = rows
            elif not np.array_equal(row_ref, rows):
                raise ValueError(f"Holdout rows differ at fold {fold}")
            fold_probs.append(probs)
        if row_ref is None:
            raise RuntimeError("No holdout folds were predicted.")
        ensemble = p.normalize_probabilities(np.mean(fold_probs, axis=0))
        out_path = out_root / "holdout" / source_name / "predictions.csv"
        p.save_prediction_csv(out_path, row_ref, ensemble, class_names=p.CLASS_NAMES)
        print(f"Saved holdout ensemble {out_path}", flush=True)


if __name__ == "__main__":
    main()
