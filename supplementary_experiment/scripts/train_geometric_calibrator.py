#!/usr/bin/env python
"""Train a geometry-feature calibrator for wafer-map classification."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from wafer_defect.constants import CLASS_NAMES, CLASS_TO_IDX
from wafer_defect.dataset import load_dataframe, make_splits
from wafer_defect.features import FEATURE_SIZE, extract_feature_matrix
from wafer_defect.metrics import compute_metrics, save_metrics
from wafer_defect.utils import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="../dataset/LSWMD.pkl")
    parser.add_argument("--out-dir", default="outputs/geometric_calibrator")
    parser.add_argument("--n-jobs", type=int, default=64)
    parser.add_argument("--forest-jobs", type=int, default=-1)
    parser.add_argument("--chunksize", type=int, default=128)
    parser.add_argument("--trees", type=int, default=800)
    parser.add_argument("--max-features", default="none", choices=["sqrt", "log2", "none"])
    parser.add_argument("--class-weight", default="balanced_subsample", choices=["balanced_subsample", "balanced", "none"])
    parser.add_argument("--val-ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(vars(args), out_dir / "config_resolved.json")

    df = load_dataframe(ROOT / args.data)
    splits = make_splits(df, val_ratio=float(args.val_ratio), seed=args.seed)
    train = splits.train
    val = splits.val
    test = splits.test

    print(f"Extracting features with n_jobs={args.n_jobs} ...")
    x_train = extract_feature_matrix(train["waferMap"].to_numpy(), n_jobs=args.n_jobs, chunksize=args.chunksize)
    x_val = (
        extract_feature_matrix(val["waferMap"].to_numpy(), n_jobs=args.n_jobs, chunksize=args.chunksize)
        if len(val)
        else None
    )
    x_test = extract_feature_matrix(test["waferMap"].to_numpy(), n_jobs=args.n_jobs, chunksize=args.chunksize)
    if x_train.shape[1] != FEATURE_SIZE or x_test.shape[1] != FEATURE_SIZE:
        raise RuntimeError("Unexpected feature size.")
    if x_val is not None and x_val.shape[1] != FEATURE_SIZE:
        raise RuntimeError("Unexpected feature size.")

    y_train = np.array([CLASS_TO_IDX[label] for label in train["_label"].values], dtype=np.int64)
    y_val = np.array([CLASS_TO_IDX[label] for label in val["_label"].values], dtype=np.int64) if len(val) else None
    y_test = np.array([CLASS_TO_IDX[label] for label in test["_label"].values], dtype=np.int64)

    max_features = None if args.max_features == "none" else args.max_features
    class_weight = None if args.class_weight == "none" else args.class_weight
    clf = ExtraTreesClassifier(
        n_estimators=args.trees,
        max_features=max_features,
        class_weight=class_weight,
        n_jobs=args.forest_jobs,
        random_state=args.seed,
        min_samples_leaf=1,
    )
    print("Training ExtraTrees calibrator ...")
    clf.fit(x_train, y_train)
    if x_val is not None and y_val is not None:
        val_pred = clf.predict(x_val)
        val_metrics = compute_metrics(y_val, val_pred, CLASS_NAMES)
        save_metrics(val_metrics, out_dir / "val_metrics", CLASS_NAMES)
        print(
            f"Val accuracy={val_metrics['accuracy']:.5f}, "
            f"macro_f1={val_metrics['macro_f1']:.5f}, weighted_f1={val_metrics['weighted_f1']:.5f}"
        )
    pred = clf.predict(x_test)
    metrics = compute_metrics(y_test, pred, CLASS_NAMES)
    save_metrics(metrics, out_dir / "test_metrics", CLASS_NAMES)

    with (out_dir / "geometric_calibrator.pkl").open("wb") as handle:
        pickle.dump(
            {
                "model": clf,
                "class_names": CLASS_NAMES,
                "feature_size": FEATURE_SIZE,
                "config": vars(args),
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    np.save(out_dir / "feature_importances.npy", clf.feature_importances_)
    print(f"Test accuracy={metrics['accuracy']:.5f}, macro_f1={metrics['macro_f1']:.5f}, weighted_f1={metrics['weighted_f1']:.5f}")


if __name__ == "__main__":
    main()
