#!/usr/bin/env python
"""Inspect LSWMD.pkl and save split/class summaries."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wafer_defect.constants import CLASS_NAMES
from wafer_defect.dataset import class_counts, load_dataframe, make_splits
from wafer_defect.utils import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="../dataset/LSWMD.pkl")
    parser.add_argument("--out-dir", default="outputs/dataset_inspection")
    parser.add_argument("--samples-per-class", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataframe(ROOT / args.data)
    splits = make_splits(df, val_ratio=0.1, seed=42)

    summary = {
        "num_rows": int(len(df)),
        "num_labeled_9class": int(df["_label"].isin(CLASS_NAMES).sum()),
        "num_unlabeled": int((df["_label"] == "").sum()),
        "label_counts_all": class_counts(df[df["_label"].isin(CLASS_NAMES)]["_label"]),
        "train_counts": class_counts(splits.train["_label"]),
        "val_counts": class_counts(splits.val["_label"]),
        "test_counts": class_counts(splits.test["_label"]),
        "unlabeled_rows": int(len(splits.unlabeled)),
    }
    save_json(summary, out_dir / "dataset_summary.json")

    crosstab = pd.crosstab(df["_label"], df["_split"])
    crosstab.to_csv(out_dir / "label_split_crosstab.csv")

    shapes = Counter(str(np.asarray(x).shape) for x in df["waferMap"].values)
    pd.Series(dict(shapes.most_common())).to_csv(out_dir / "wafer_shape_counts.csv")

    plot_counts(summary["label_counts_all"], out_dir / "class_distribution.png")
    plot_samples(df[df["_label"].isin(CLASS_NAMES)], out_dir / "sample_grid.png", args.samples_per_class)

    print("Saved inspection outputs to", out_dir)
    print(pd.Series(summary["label_counts_all"]).to_string())


def plot_counts(counts: dict[str, int], path: Path) -> None:
    names = list(counts.keys())
    values = [counts[name] for name in names]
    plt.figure(figsize=(10, 4))
    plt.bar(names, values, color="#31688e")
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_samples(frame: pd.DataFrame, path: Path, samples_per_class: int) -> None:
    rows = len(CLASS_NAMES)
    cols = samples_per_class
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.4, rows * 1.3))
    palette = np.array([[0.02, 0.02, 0.02], [0.18, 0.62, 0.90], [0.96, 0.22, 0.12]])
    for r, label in enumerate(CLASS_NAMES):
        subset = frame[frame["_label"] == label].head(cols)
        for c in range(cols):
            ax = axes[r, c]
            ax.axis("off")
            if c == 0:
                ax.set_title(label, fontsize=8)
            if c < len(subset):
                arr = np.clip(np.asarray(subset.iloc[c]["waferMap"], dtype=np.uint8), 0, 2)
                ax.imshow(palette[arr], interpolation="nearest")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


if __name__ == "__main__":
    main()
