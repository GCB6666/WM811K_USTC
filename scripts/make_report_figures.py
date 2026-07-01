#!/usr/bin/env python
"""Generate publication-style figures for REPORT.md.

The script intentionally uses the lightweight reference_results directory
bundled with the submission package. It does not require model checkpoints or
the WM-811K pickle file.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reference_results"
FIGURES = ROOT / "figures"

CLASSES = [
    "none",
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Near-full",
    "Random",
    "Scratch",
]

PALETTE = {
    "navy": "#16324F",
    "blue": "#2D6DA3",
    "teal": "#2A9D8F",
    "green": "#5BA85B",
    "gold": "#D9A441",
    "orange": "#E07A3F",
    "red": "#B94E48",
    "purple": "#7A5C99",
    "gray_1": "#F3F4F5",
    "gray_2": "#D6D8DB",
    "gray_3": "#777D84",
    "gray_4": "#3E444A",
}

CLASS_COLORS = {
    "none": "#4D4D4D",
    "Center": "#2D6DA3",
    "Donut": "#7A5C99",
    "Edge-Loc": "#E07A3F",
    "Edge-Ring": "#B94E48",
    "Loc": "#2A9D8F",
    "Near-full": "#5BA85B",
    "Random": "#D9A441",
    "Scratch": "#8C6D31",
}


# Mandatory editable-SVG text settings from the figure workflow.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_report(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    return df.loc[CLASSES]


def percent(values):
    return np.asarray(values, dtype=float) * 100.0


def save_fig(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    base = FIGURES / name
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=320, bbox_inches="tight")
    plt.close(fig)


def add_panel_label(ax, label: str, x=-0.08, y=1.03, color="black") -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        color=color,
    )


def short_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def draw_box(ax, xy, wh, text, fc="white", ec=None, lw=1.0, fontsize=8, bold=False):
    ec = ec or PALETTE["gray_3"]
    x, y = xy
    w, h = wh
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=0.018",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=PALETTE["gray_4"],
    )
    return box


def draw_arrow(ax, start, end, color=None, lw=1.1, style="-|>") -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=10,
            linewidth=lw,
            color=color or PALETTE["gray_3"],
        )
    )


def figure_class_distribution() -> None:
    manifest = read_json(RESULTS / "main_method" / "split_manifest.json")
    counts = pd.Series(manifest["counts"]).loc[CLASSES]
    dev = pd.Series(manifest["dev_counts"]).loc[CLASSES]
    holdout = pd.Series(manifest["holdout_counts"]).loc[CLASSES]
    total = counts.sum()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.4, 3.7),
        gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.45},
    )

    ax = axes[0]
    y = np.arange(len(CLASSES))
    colors = [CLASS_COLORS[c] for c in CLASSES]
    ax.barh(y, counts.values, color=colors, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(CLASSES)
    ax.invert_yaxis()
    ax.set_xlabel("labeled samples (log scale)")
    ax.grid(axis="x", color=PALETTE["gray_2"], linewidth=0.5, alpha=0.75)
    ax.set_title("Nine-class long-tail distribution", loc="left", fontsize=9, fontweight="bold")
    for yi, cls in enumerate(CLASSES):
        ax.text(
            counts[cls] * 1.08,
            yi,
            f"{counts[cls]:,} ({counts[cls] / total * 100:.2f}%)",
            va="center",
            fontsize=6.8,
            color=PALETTE["gray_4"],
        )
    add_panel_label(ax, "a")

    ax = axes[1]
    dev_prop = dev / dev.sum() * 100
    holdout_prop = holdout / holdout.sum() * 100
    x = np.arange(len(CLASSES))
    width = 0.38
    ax.bar(
        x - width / 2,
        dev_prop.values,
        width,
        label="development",
        color=PALETTE["blue"],
        edgecolor="white",
        linewidth=0.6,
    )
    ax.bar(
        x + width / 2,
        holdout_prop.values,
        width,
        label="sealed holdout",
        color=PALETTE["orange"],
        edgecolor="white",
        linewidth=0.6,
    )
    ax.set_yscale("log")
    ax.set_ylabel("class share (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.grid(axis="y", color=PALETTE["gray_2"], linewidth=0.5, alpha=0.75)
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title("Grouped split preserves the tail", loc="left", fontsize=9, fontweight="bold")
    add_panel_label(ax, "b")

    fig.suptitle(
        "WM-811K labeled set is dominated by `none`, with rare defect classes.",
        x=0.01,
        y=1.04,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    save_fig(fig, "fig01_class_distribution")


def make_wafer_pattern(kind: str, n: int = 72, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-1:1:complex(n), -1:1:complex(n)]
    rr = np.sqrt(xx**2 + yy**2)
    theta = np.arctan2(yy, xx)
    arr = np.zeros((n, n), dtype=int)
    inside = rr <= 0.92
    arr[inside] = 1

    defect = np.zeros_like(inside)
    if kind == "none":
        defect = inside & (rng.random((n, n)) < 0.0025)
    elif kind == "Center":
        defect = inside & (rr < 0.24) & (rng.random((n, n)) < 0.8)
    elif kind == "Donut":
        defect = inside & (rr > 0.34) & (rr < 0.50) & (rng.random((n, n)) < 0.75)
    elif kind == "Edge-Loc":
        angle = np.abs(np.angle(np.exp(1j * (theta - 0.75))))
        defect = inside & (rr > 0.68) & (angle < 0.42) & (rng.random((n, n)) < 0.85)
    elif kind == "Edge-Ring":
        defect = inside & (rr > 0.74) & (rng.random((n, n)) < 0.72)
    elif kind == "Loc":
        blob = ((xx - 0.28) ** 2 / 0.055 + (yy + 0.24) ** 2 / 0.035) < 1
        defect = inside & blob & (rng.random((n, n)) < 0.86)
    elif kind == "Near-full":
        defect = inside & (rng.random((n, n)) < 0.78)
    elif kind == "Random":
        defect = inside & (rng.random((n, n)) < 0.08)
    elif kind == "Scratch":
        line = np.abs(yy - 0.46 * xx + 0.06) < 0.035
        defect = inside & line & (xx > -0.68) & (xx < 0.73) & (rng.random((n, n)) < 0.82)
    arr[defect] = 2
    return arr


def figure_class_schematic() -> None:
    wafer_cmap = ListedColormap(["#111111", "#3B9DD6", "#E64B35"])
    fig, axes = plt.subplots(3, 3, figsize=(6.5, 6.2))
    for ax, cls in zip(axes.flat, CLASSES):
        arr = make_wafer_pattern(cls)
        ax.imshow(arr, cmap=wafer_cmap, vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(cls, fontsize=9, fontweight="bold", color=CLASS_COLORS[cls])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    legend_ax = fig.add_axes([0.16, 0.02, 0.68, 0.04])
    legend_ax.axis("off")
    labels = [("outside", "#111111"), ("normal die", "#3B9DD6"), ("failed die", "#E64B35")]
    for i, (label, color) in enumerate(labels):
        x = 0.06 + i * 0.32
        legend_ax.add_patch(Rectangle((x, 0.2), 0.045, 0.45, facecolor=color, edgecolor="none"))
        legend_ax.text(x + 0.06, 0.42, label, va="center", ha="left", fontsize=8)
    fig.suptitle(
        "Schematic wafer-map prototypes used to explain the nine labels.",
        x=0.02,
        y=0.995,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.03, right=0.98, top=0.92, bottom=0.08, wspace=0.08, hspace=0.22)
    save_fig(fig, "fig02_class_schematic")


def figure_protocol() -> None:
    manifest = read_json(RESULTS / "main_method" / "split_manifest.json")
    rows_labeled = manifest["rows_labeled"]
    rows_dev = manifest["rows_dev"]
    rows_holdout = manifest["rows_holdout"]
    rows_unlabeled = manifest["rows_unlabeled"]

    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_box(
        ax,
        (0.03, 0.58),
        (0.20, 0.22),
        f"Raw records\n811,457 rows\nunlabeled: {rows_unlabeled:,}",
        fc="#F7F7F7",
        ec=PALETTE["gray_3"],
        bold=True,
    )
    draw_box(
        ax,
        (0.30, 0.58),
        (0.21, 0.22),
        f"Labeled subset\n{rows_labeled:,} wafers\n9 classes",
        fc="#EAF3F9",
        ec=PALETTE["blue"],
        bold=True,
    )
    draw_box(
        ax,
        (0.59, 0.70),
        (0.18, 0.16),
        f"Development\n{rows_dev:,}\n8,607 lots",
        fc="#E9F6F2",
        ec=PALETTE["teal"],
        bold=True,
    )
    draw_box(
        ax,
        (0.59, 0.43),
        (0.18, 0.16),
        f"Sealed holdout\n{rows_holdout:,}\n2,155 lots",
        fc="#FFF1E7",
        ec=PALETTE["orange"],
        bold=True,
    )
    draw_box(
        ax,
        (0.83, 0.70),
        (0.14, 0.16),
        "5-fold\nGroup OOF\nfor tuning",
        fc="white",
        ec=PALETTE["teal"],
        bold=True,
    )
    draw_box(
        ax,
        (0.83, 0.43),
        (0.14, 0.16),
        "Locked\nsingle final\nevaluation",
        fc="white",
        ec=PALETTE["orange"],
        bold=True,
    )
    draw_box(
        ax,
        (0.38, 0.13),
        (0.34, 0.16),
        "All split boundaries use lotName groups\ntrain/validation and dev/holdout lot intersections = 0",
        fc="#F7F7F7",
        ec=PALETTE["gray_3"],
        fontsize=7.6,
    )

    draw_arrow(ax, (0.23, 0.69), (0.30, 0.69))
    draw_arrow(ax, (0.51, 0.69), (0.59, 0.78), color=PALETTE["teal"])
    draw_arrow(ax, (0.51, 0.67), (0.59, 0.51), color=PALETTE["orange"])
    draw_arrow(ax, (0.77, 0.78), (0.83, 0.78), color=PALETTE["teal"])
    draw_arrow(ax, (0.77, 0.51), (0.83, 0.51), color=PALETTE["orange"])
    draw_arrow(ax, (0.90, 0.70), (0.72, 0.29), color=PALETTE["gray_3"], lw=0.9, style="->")
    draw_arrow(ax, (0.90, 0.43), (0.72, 0.22), color=PALETTE["gray_3"], lw=0.9, style="->")

    ax.text(
        0.03,
        0.93,
        "Batch-safe evaluation protocol separates model selection from final testing.",
        ha="left",
        va="center",
        fontsize=10,
        fontweight="bold",
    )
    save_fig(fig, "fig03_batch_safe_protocol")


def figure_model_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.25))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_box(ax, (0.04, 0.44), (0.15, 0.20), "waferMap\n0/1/2 matrix", fc="#F7F7F7", ec=PALETTE["gray_3"], bold=True)
    draw_box(ax, (0.27, 0.73), (0.19, 0.14), "palette image\n224 x 224", fc="#EAF3F9", ec=PALETTE["blue"])
    draw_box(ax, (0.51, 0.73), (0.18, 0.14), "Swin-Large\n5 folds", fc="#EAF3F9", ec=PALETTE["blue"], bold=True)
    draw_box(ax, (0.27, 0.43), (0.19, 0.14), "77 geometry\nfeatures", fc="#E9F6F2", ec=PALETTE["teal"])
    draw_box(ax, (0.51, 0.51), (0.18, 0.12), "LightGBM", fc="#E9F6F2", ec=PALETTE["teal"], bold=True)
    draw_box(ax, (0.51, 0.32), (0.18, 0.12), "ExtraTrees", fc="#E9F6F2", ec=PALETTE["teal"], bold=True)
    draw_box(ax, (0.27, 0.15), (0.19, 0.13), "128 x 128\nCNN input", fc="#F7F0FA", ec=PALETTE["purple"])
    draw_box(ax, (0.51, 0.15), (0.18, 0.13), "WaferCNN\nauxiliary", fc="#F7F0FA", ec=PALETTE["purple"], bold=True)
    draw_box(ax, (0.77, 0.44), (0.17, 0.20), "OOF weight search\nclass bias\npair rules", fc="#FFF1E7", ec=PALETTE["orange"], bold=True)
    draw_box(ax, (0.77, 0.16), (0.17, 0.12), "final\n9-class prediction", fc="#F7F7F7", ec=PALETTE["gray_4"], bold=True)

    for start, end, color in [
        ((0.19, 0.55), (0.27, 0.80), PALETTE["blue"]),
        ((0.46, 0.80), (0.51, 0.80), PALETTE["blue"]),
        ((0.19, 0.54), (0.27, 0.50), PALETTE["teal"]),
        ((0.46, 0.50), (0.51, 0.57), PALETTE["teal"]),
        ((0.46, 0.48), (0.51, 0.38), PALETTE["teal"]),
        ((0.19, 0.48), (0.27, 0.21), PALETTE["purple"]),
        ((0.46, 0.21), (0.51, 0.21), PALETTE["purple"]),
        ((0.69, 0.80), (0.77, 0.58), PALETTE["blue"]),
        ((0.69, 0.57), (0.77, 0.55), PALETTE["teal"]),
        ((0.69, 0.38), (0.77, 0.50), PALETTE["teal"]),
        ((0.69, 0.21), (0.77, 0.47), PALETTE["purple"]),
        ((0.855, 0.44), (0.855, 0.28), PALETTE["gray_3"]),
    ]:
        draw_arrow(ax, start, end, color=color)

    ax.text(0.03, 0.94, "Multi-branch system combines learned visual and explicit geometric evidence.", fontsize=10, fontweight="bold")
    ax.text(0.51, 0.07, "CNN branch is used as a restricted-weight auxiliary branch for course alignment.", fontsize=7, color=PALETTE["gray_3"], ha="center")
    save_fig(fig, "fig04_model_pipeline")


def figure_geometry_features() -> None:
    groups = [
        ("size+density", 5, PALETTE["gray_3"]),
        ("row/col/diag projections", 12, PALETTE["blue"]),
        ("connected components", 6, PALETTE["teal"]),
        ("center+radius stats", 12, PALETTE["orange"]),
        ("covariance shape", 3, PALETTE["purple"]),
        ("bounding box", 3, PALETTE["gold"]),
        ("radial histogram", 10, "#79B6D9"),
        ("angular histogram", 16, "#76B7A9"),
        ("radial-band density", 10, "#E6A36A"),
    ]
    names = [g[0] for g in groups]
    dims = np.array([g[1] for g in groups])
    colors = [g[2] for g in groups]

    fig, ax = plt.subplots(figsize=(7.1, 3.7))
    y = np.arange(len(names))
    ax.barh(y, dims, color=colors, edgecolor="white", linewidth=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("feature dimensions")
    ax.set_xlim(0, 18)
    ax.grid(axis="x", color=PALETTE["gray_2"], linewidth=0.5, alpha=0.75)
    for yi, val in enumerate(dims):
        ax.text(val + 0.4, yi, f"{val}", va="center", fontsize=8)
    ax.text(
        0.98,
        0.08,
        "total = 77",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        color=PALETTE["gray_4"],
    )
    ax.set_title("The geometry branch converts spatial priors into 77 explicit features.", loc="left", fontsize=10, fontweight="bold")
    save_fig(fig, "fig05_geometry_feature_groups")


def figure_fusion_calibration() -> None:
    main_blend = read_json(RESULTS / "main_method" / "blend" / "blend_summary.json")["best"]["params"]
    aux_blend = read_json(RESULTS / "main_method_cnn_aux" / "blend" / "blend_summary.json")["best"]["params"]
    main_weights = main_blend["base_decision"]["weights"]
    aux_weights = aux_blend["base_decision"]["weights"]
    aux_bias = aux_blend["base_decision"]["bias"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.4, 3.5),
        gridspec_kw={"width_ratios": [1.0, 1.1], "wspace": 0.38},
    )
    ax = axes[0]
    labels_aux = ["ET", "ET pseudo", "LGBM", "LGBM pseudo", "Swin", "CNN", "CNN TTA8"]
    x0 = np.arange(len(labels_aux))
    main_aligned = [main_weights[0], np.nan, main_weights[1], np.nan, main_weights[2], np.nan, np.nan]
    width = 0.36
    ax.bar(x0 - width / 2, main_aligned, width, label="main", color=PALETTE["blue"], edgecolor="white")
    ax.bar(x0 + width / 2, aux_weights, width, label="enhanced", color=PALETTE["purple"], edgecolor="white")
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("locked fusion weight")
    ax.set_xticks(x0)
    ax.set_xticklabels(labels_aux, rotation=30, ha="right")
    ax.grid(axis="y", color=PALETTE["gray_2"], linewidth=0.5, alpha=0.75)
    ax.legend(fontsize=7, loc="upper left")
    for i, val in enumerate(main_aligned):
        if np.isfinite(val):
            ax.text(i - width / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=6.8)
    for i, val in enumerate(aux_weights):
        ax.text(i + width / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_title("Branch contribution", loc="left", fontsize=9, fontweight="bold")
    add_panel_label(ax, "a")

    ax = axes[1]
    y = np.arange(len(CLASSES))
    bias_colors = [PALETTE["red"] if v < 0 else PALETTE["teal"] if v > 0 else PALETTE["gray_3"] for v in aux_bias]
    ax.axvline(0, color=PALETTE["gray_3"], linewidth=0.8)
    ax.hlines(y, 0, aux_bias, color=bias_colors, linewidth=2)
    ax.scatter(aux_bias, y, s=32, color=bias_colors, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(CLASSES)
    ax.invert_yaxis()
    ax.set_xlabel("class-bias logit offset")
    ax.set_xlim(-0.47, 0.08)
    ax.grid(axis="x", color=PALETTE["gray_2"], linewidth=0.5, alpha=0.75)
    ax.set_title("OOF-selected decision calibration", loc="left", fontsize=9, fontweight="bold")
    add_panel_label(ax, "b")

    fig.suptitle(
        "Fusion uses OOF-locked branch weights plus class-specific bias.",
        x=0.01,
        y=1.03,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    save_fig(fig, "fig06_fusion_weights_bias")


def figure_metric_comparison() -> None:
    oof_steps = pd.DataFrame(
        {
            "method": ["Swin-Large", "3-branch fusion", "Enhanced fusion"],
            "Accuracy": [0.982705, 0.983782, 0.985104],
            "Macro-F1": [0.916302, 0.924513, 0.930050],
            "Weighted-F1": [0.982709, 0.983641, 0.985000],
        }
    )
    holdout = pd.DataFrame(
        {
            "method": ["ExtraTrees", "LightGBM", "Swin-Large", "3-branch", "Enhanced"],
            "Accuracy": [0.966376, 0.966809, 0.984070, 0.984417, 0.984908],
            "Macro-F1": [0.826880, 0.851145, 0.929742, 0.926615, 0.930466],
            "Weighted-F1": [0.962743, 0.968026, 0.984006, 0.984226, 0.984784],
        }
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.5, 3.85),
        gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.35},
    )

    ax = axes[0]
    x = np.arange(len(oof_steps))
    ax.plot(x, percent(oof_steps["Accuracy"]), marker="o", color=PALETTE["blue"], label="Accuracy")
    ax.plot(x, percent(oof_steps["Macro-F1"]), marker="o", color=PALETTE["orange"], label="Macro-F1")
    ax.plot(x, percent(oof_steps["Weighted-F1"]), marker="o", color=PALETTE["teal"], label="Weighted-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(oof_steps["method"], rotation=30, ha="right")
    ax.set_ylabel("OOF score (%)")
    ax.set_ylim(90.5, 99.0)
    ax.grid(axis="y", color=PALETTE["gray_2"], linewidth=0.5, alpha=0.75)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Development OOF search", loc="left", fontsize=9, fontweight="bold")
    add_panel_label(ax, "a")

    ax = axes[1]
    x = np.arange(len(holdout))
    width = 0.28
    ax.bar(x - width, percent(holdout["Accuracy"]), width, color=PALETTE["blue"], label="Accuracy")
    ax.bar(x, percent(holdout["Macro-F1"]), width, color=PALETTE["orange"], label="Macro-F1")
    ax.bar(x + width, percent(holdout["Weighted-F1"]), width, color=PALETTE["teal"], label="Weighted-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(holdout["method"], rotation=30, ha="right")
    ax.set_ylim(80, 100)
    ax.set_ylabel("sealed holdout score (%)")
    ax.grid(axis="y", color=PALETTE["gray_2"], linewidth=0.5, alpha=0.75)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Sealed holdout comparison", loc="left", fontsize=9, fontweight="bold")
    add_panel_label(ax, "b")

    fig.suptitle(
        "Enhanced fusion improves OOF Macro-F1 and sealed-holdout Macro-F1.",
        x=0.01,
        y=1.03,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    save_fig(fig, "fig07_metric_comparison")


def figure_class_performance() -> None:
    fusion = read_report(RESULTS / "main_method_cnn_aux" / "holdout" / "classification_report.csv")
    # Swin-Large holdout class F1 values are copied from REPORT.md section 11.6.
    swin_f1 = pd.Series(
        {
            "none": 0.992948,
            "Center": 0.958793,
            "Donut": 0.929204,
            "Edge-Loc": 0.878817,
            "Edge-Ring": 0.984743,
            "Loc": 0.859185,
            "Near-full": 0.965517,
            "Random": 0.943182,
            "Scratch": 0.855292,
        }
    ).loc[CLASSES]
    support = fusion["support"].astype(int)
    f1 = fusion["f1-score"]
    recall = fusion["recall"]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.4, 4.25),
        gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.50},
    )

    ax = axes[0]
    y = np.arange(len(CLASSES))
    height = 0.36
    ax.barh(y - height / 2, percent(swin_f1), height, label="Swin-Large", color=PALETTE["gray_3"])
    ax.barh(y + height / 2, percent(f1), height, label="Fusion", color=PALETTE["orange"])
    ax.set_yticks(y)
    ax.set_yticklabels(CLASSES)
    ax.invert_yaxis()
    ax.set_xlim(78, 101)
    ax.set_xlabel("F1 (%)")
    ax.grid(axis="x", color=PALETTE["gray_2"], linewidth=0.5, alpha=0.75)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Per-class F1 on sealed holdout", loc="left", fontsize=9, fontweight="bold")
    add_panel_label(ax, "a")

    ax = axes[1]
    colors = [CLASS_COLORS[c] for c in CLASSES]
    marker_sizes = np.clip(np.sqrt(support) * 6.0, 45, 1050)
    ax.scatter(percent(recall), y, s=marker_sizes, color=colors, alpha=0.88, edgecolor="white", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(CLASSES)
    ax.invert_yaxis()
    ax.set_xlim(76, 103)
    ax.set_ylim(len(CLASSES) - 0.6, -0.6)
    ax.set_xlabel("Fusion recall (%)")
    ax.grid(axis="x", color=PALETTE["gray_2"], linewidth=0.5, alpha=0.75)
    for yi, cls in enumerate(CLASSES):
        ax.text(percent(recall.loc[cls]) + 0.55, yi, f"n={support.loc[cls]:,}", va="center", fontsize=6.8, color=PALETTE["gray_4"], clip_on=False)
    ax.set_title("Recall with support-scaled markers", loc="left", fontsize=9, fontweight="bold")
    add_panel_label(ax, "b")

    fig.suptitle(
        "Remaining difficulty concentrates in Loc, Edge-Loc and Scratch rather than majority `none`.",
        x=0.01,
        y=1.03,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    save_fig(fig, "fig08_class_performance")


def figure_confusion_matrix() -> None:
    cm = pd.read_csv(RESULTS / "main_method_cnn_aux" / "holdout" / "confusion_matrix.csv", index_col=0).loc[CLASSES, CLASSES]
    row_norm = cm.div(cm.sum(axis=1), axis=0).fillna(0)

    offdiag = []
    for true in CLASSES:
        for pred in CLASSES:
            if true == pred:
                continue
            offdiag.append((true, pred, int(cm.loc[true, pred])))
    offdiag = sorted(offdiag, key=lambda x: x[2], reverse=True)[:10]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(8.6, 5.05),
        gridspec_kw={"width_ratios": [1.10, 0.92], "wspace": 0.58},
    )

    ax = axes[0]
    im = ax.imshow(row_norm.values * 100, cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(CLASSES)))
    ax.set_yticks(np.arange(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=7.2)
    ax.set_yticklabels(CLASSES, fontsize=7.6)
    ax.set_xlabel("predicted label")
    ax.set_ylabel("true label")
    for i, true in enumerate(CLASSES):
        for j, pred in enumerate(CLASSES):
            val = row_norm.iloc[i, j] * 100
            count = int(cm.iloc[i, j])
            if i == j or count >= 20:
                color = "white" if val > 62 else PALETTE["gray_4"]
                ax.text(j, i, f"{val:.1f}\n{count}", ha="center", va="center", fontsize=5.7, color=color)
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.025)
    cbar.set_label("row %", fontsize=7)
    cbar.ax.tick_params(labelsize=7)
    ax.set_title("Sealed holdout confusion matrix", loc="left", fontsize=9, fontweight="bold")
    add_panel_label(ax, "a")

    ax = axes[1]
    labels = [f"{a} -> {b}" for a, b, _ in offdiag][::-1]
    values = [v for _, _, v in offdiag][::-1]
    ax.barh(np.arange(len(values)), values, color=PALETTE["red"], edgecolor="white", linewidth=0.6)
    ax.set_yticks(np.arange(len(values)))
    ax.set_yticklabels(labels, fontsize=7.1)
    ax.set_xlabel("errors")
    ax.grid(axis="x", color=PALETTE["gray_2"], linewidth=0.5, alpha=0.75)
    for yi, val in enumerate(values):
        ax.text(val + 1.0, yi, str(val), va="center", fontsize=7)
    ax.set_title("Largest off-diagonal pairs", loc="left", fontsize=9, fontweight="bold")
    add_panel_label(ax, "b")

    fig.suptitle(
        "Most residual errors are weak-defect versus `none` and Loc versus Edge-Loc boundaries.",
        x=0.01,
        y=1.03,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    save_fig(fig, "fig09_holdout_confusion")


def figure_supplementary_protocol() -> None:
    paths = {
        "Swin-Large": RESULTS / "supplementary_experiment" / "swin_large_official_test" / "metrics_summary.json",
        "Swin+Geo": RESULTS / "supplementary_experiment" / "swin_geo_fusion_test" / "metrics_summary.json",
        "DINOv2-G": RESULTS / "supplementary_experiment" / "dinov2_giant_test" / "metrics_summary.json",
    }
    rows = []
    for name, path in paths.items():
        d = read_json(path)
        rows.append({"method": name, "Accuracy": d["accuracy"], "Macro-F1": d["macro_f1"], "Weighted-F1": d["weighted_f1"]})
    df = pd.DataFrame(rows)

    params = pd.Series({"Swin-Large": 195.0, "DINOv2-G": 1136.5})

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.4, 3.55),
        gridspec_kw={"width_ratios": [1.25, 0.80], "wspace": 0.36},
    )

    ax = axes[0]
    x = np.arange(len(df))
    width = 0.26
    ax.bar(x - width, percent(df["Accuracy"]), width, color=PALETTE["blue"], label="Accuracy")
    ax.bar(x, percent(df["Macro-F1"]), width, color=PALETTE["orange"], label="Macro-F1")
    ax.bar(x + width, percent(df["Weighted-F1"]), width, color=PALETTE["teal"], label="Weighted-F1")
    ax.set_xticks(x)
    ax.set_xticklabels(df["method"])
    ax.set_ylim(74, 100)
    ax.set_ylabel("official test score (%)")
    ax.grid(axis="y", color=PALETTE["gray_2"], linewidth=0.5, alpha=0.75)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Official Training/Test protocol", loc="left", fontsize=9, fontweight="bold")
    add_panel_label(ax, "a")

    ax = axes[1]
    ax.bar(params.index, params.values, color=[PALETTE["blue"], PALETTE["purple"]], edgecolor="white")
    ax.set_ylabel("parameters (million)")
    ax.grid(axis="y", color=PALETTE["gray_2"], linewidth=0.5, alpha=0.75)
    for i, v in enumerate(params.values):
        ax.text(i, v + 25, f"{v:.1f}M", ha="center", fontsize=8)
    ax.set_ylim(0, 1260)
    ax.set_title("Capacity is not enough", loc="left", fontsize=9, fontweight="bold")
    add_panel_label(ax, "b")

    fig.suptitle(
        "Supplementary official-split experiments separate protocol shift from model capacity.",
        x=0.01,
        y=1.03,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    save_fig(fig, "fig10_supplementary_official_protocol")


def main() -> None:
    figure_class_distribution()
    figure_class_schematic()
    figure_protocol()
    figure_model_pipeline()
    figure_geometry_features()
    figure_fusion_calibration()
    figure_metric_comparison()
    figure_class_performance()
    figure_confusion_matrix()
    figure_supplementary_protocol()
    print(f"Generated figures under {FIGURES}")


if __name__ == "__main__":
    main()
