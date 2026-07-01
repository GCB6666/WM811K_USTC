#!/usr/bin/env python
"""Build high-confidence geometry pseudo-label candidates for unlabeled wafers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wafer_course.constants import CLASS_NAMES, CLASS_TO_IDX, EPS
from wafer_course.dataset import labeled_mask, load_dataframe
from wafer_course.features import extract_feature_matrix
from wafer_course.metrics import normalize_probabilities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="outputs/course_cnn_aux_v1")
    parser.add_argument(
        "--geometry-root",
        default="/home/gcb/python_project/wafer_course_max_macro_v1/outputs/course_strict_holdout_v3",
    )
    parser.add_argument("--data", default="")
    parser.add_argument("--selection", choices=["neither_labeled_lots", "exclude_holdout_lots", "all_unlabeled"], default="neither_labeled_lots")
    parser.add_argument("--jobs", type=int, default=128)
    parser.add_argument("--chunksize", type=int, default=512)
    parser.add_argument("--none-threshold", type=float, default=0.9995)
    parser.add_argument("--defect-threshold", type=float, default=0.985)
    parser.add_argument("--none-cap", type=int, default=10000)
    parser.add_argument("--class-cap", type=int, default=8000)
    parser.add_argument("--force-features", action="store_true")
    return parser.parse_args()


def aligned_predict_proba(model, x: np.ndarray) -> np.ndarray:
    raw = np.asarray(model.predict_proba(x), dtype=np.float64)
    classes = getattr(model, "classes_", None)
    out = np.zeros((len(x), len(CLASS_NAMES)), dtype=np.float64)
    if classes is None:
        out[:, : raw.shape[1]] = raw
    else:
        for src, cls in enumerate(classes):
            out[:, int(cls)] = raw[:, src]
    return normalize_probabilities(out)


def selected_unlabeled(df: pd.DataFrame, root: Path, selection: str) -> pd.DataFrame:
    unlabeled = df[~labeled_mask(df, include_none=True)].copy()
    if selection == "all_unlabeled":
        return unlabeled.sort_values("_row_id").reset_index(drop=True)
    holdout = pd.read_csv(root / "splits" / "holdout.csv")
    holdout_lots = set(holdout["lotName"].astype(str))
    if selection == "exclude_holdout_lots":
        keep = ~unlabeled["lotName"].astype(str).isin(holdout_lots)
        return unlabeled[keep].sort_values("_row_id").reset_index(drop=True)
    labeled = pd.read_csv(root / "splits" / "labeled.csv")
    labeled_lots = set(labeled["lotName"].astype(str))
    keep = ~unlabeled["lotName"].astype(str).isin(labeled_lots | holdout_lots)
    return unlabeled[keep].sort_values("_row_id").reset_index(drop=True)


def cache_name(selection: str) -> str:
    return f"geometry_unlabeled_{selection}_f77.npz"


def main() -> None:
    args = parse_args()
    root = Path(args.out_dir).resolve()
    geometry_root = Path(args.geometry_root).resolve()
    manifest = json.loads((root / "split_manifest.json").read_text(encoding="utf-8"))
    data_path = args.data or manifest["data_source"]
    df = load_dataframe(data_path)
    unlabeled = selected_unlabeled(df, root, args.selection)
    row_ids = unlabeled["_row_id"].to_numpy(dtype=np.int64)
    out_dir = root / "pseudo" / "geometry_candidates"
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_path = out_dir / cache_name(args.selection)
    if feature_path.exists() and not args.force_features:
        cache = np.load(feature_path)
        if np.array_equal(cache["row_ids"].astype(np.int64), row_ids):
            x = cache["features"].astype(np.float32)
            print(f"Using cached features {feature_path}: {x.shape}", flush=True)
        else:
            raise ValueError(f"Feature cache row IDs do not match selection: {feature_path}")
    else:
        print(f"Extracting geometry features for {len(unlabeled)} unlabeled rows selection={args.selection}", flush=True)
        x = extract_feature_matrix(unlabeled["waferMap"].to_numpy(), n_jobs=int(args.jobs), chunksize=int(args.chunksize))
        np.savez_compressed(feature_path, row_ids=row_ids, features=x.astype(np.float32))
        print(f"Saved {feature_path}: {x.shape}", flush=True)

    lgbm = joblib.load(geometry_root / "models" / "geometry_lgbm_f77_fast" / "full_dev_model.joblib")
    extra = joblib.load(geometry_root / "models" / "geometry_extratrees_f77_fast" / "full_dev_model.joblib")
    lgbm_probs = aligned_predict_proba(lgbm, x)
    extra_probs = aligned_predict_proba(extra, x)
    avg = normalize_probabilities((lgbm_probs + extra_probs) * 0.5)
    pred = avg.argmax(axis=1)
    confidence = avg[np.arange(len(pred)), pred]
    agree = pred == lgbm_probs.argmax(axis=1)
    agree &= pred == extra_probs.argmax(axis=1)
    threshold = np.where(pred == CLASS_TO_IDX["none"], float(args.none_threshold), float(args.defect_threshold))
    keep = agree & (confidence >= threshold)
    candidates = pd.DataFrame(
        {
            "row_id": row_ids,
            "pseudo_label": [CLASS_NAMES[idx] for idx in pred],
            "confidence": confidence,
            "lgbm_confidence": lgbm_probs[np.arange(len(pred)), pred],
            "extra_confidence": extra_probs[np.arange(len(pred)), pred],
            "agreement": agree.astype(int),
            "lotName": unlabeled["lotName"].astype(str).to_numpy(),
            "waferIndex": unlabeled["waferIndex"].astype(str).to_numpy(),
            "dieSize": unlabeled["dieSize"].astype(str).to_numpy(),
        }
    )
    selected = candidates[keep].sort_values(["pseudo_label", "confidence"], ascending=[True, False]).copy()
    pieces = []
    for name in CLASS_NAMES:
        sub = selected[selected["pseudo_label"] == name]
        cap = int(args.none_cap) if name == "none" else int(args.class_cap)
        pieces.append(sub.head(cap))
    capped = pd.concat(pieces, ignore_index=True).sort_values("confidence", ascending=False).reset_index(drop=True)
    raw_path = out_dir / f"all_candidates_{args.selection}.csv"
    selected_path = out_dir / f"pseudo_labels_{args.selection}.csv"
    candidates.to_csv(raw_path, index=False)
    capped.to_csv(selected_path, index=False)
    summary = {
        "selection": args.selection,
        "rows_unlabeled_selected": int(len(unlabeled)),
        "feature_cache": str(feature_path),
        "none_threshold": float(args.none_threshold),
        "defect_threshold": float(args.defect_threshold),
        "none_cap": int(args.none_cap),
        "class_cap": int(args.class_cap),
        "agree_counts": candidates.loc[candidates["agreement"] == 1, "pseudo_label"].value_counts().reindex(CLASS_NAMES, fill_value=0).astype(int).to_dict(),
        "selected_counts": capped["pseudo_label"].value_counts().reindex(CLASS_NAMES, fill_value=0).astype(int).to_dict(),
        "rows_selected": int(len(capped)),
        "raw_candidates": str(raw_path),
        "selected_csv": str(selected_path),
    }
    (out_dir / f"summary_{args.selection}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
