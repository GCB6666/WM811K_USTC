"""Geometry and grid features for stackers."""

from __future__ import annotations

import multiprocessing as mp
import os
from typing import Sequence

import numpy as np
from tqdm import tqdm

FEATURE_SIZE = 77
_GLOBAL_MAPS: Sequence | None = None


def connected_component_features(mask: np.ndarray) -> list[float]:
    h, w = mask.shape
    seen = np.zeros(mask.shape, dtype=bool)
    ys_all, xs_all = np.where(mask)
    if len(ys_all) == 0:
        return [0.0] * 6
    comps: list[list[tuple[int, int]]] = []
    for sy, sx in zip(ys_all, xs_all):
        if seen[sy, sx]:
            continue
        queue = [(int(sy), int(sx))]
        seen[sy, sx] = True
        points: list[tuple[int, int]] = []
        for y, x in queue:
            points.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        queue.append((ny, nx))
        comps.append(points)
    sizes = np.array([len(comp) for comp in comps], dtype=np.float64)
    largest = comps[int(sizes.argmax())]
    ly = np.array([p[0] for p in largest])
    lx = np.array([p[1] for p in largest])
    bbox_h = (ly.max() - ly.min() + 1) / max(1, h)
    bbox_w = (lx.max() - lx.min() + 1) / max(1, w)
    aspect = max(bbox_h, bbox_w) / (min(bbox_h, bbox_w) + 1.0e-6)
    n = float(mask.sum())
    return [float(len(comps)), float(sizes.max() / n), float(sizes.mean() / n), float(bbox_h), float(bbox_w), float(aspect)]


def projection_features(mask: np.ndarray) -> list[float]:
    n = int(mask.sum())
    if n == 0:
        return [0.0] * 12
    row = np.asarray(mask.sum(axis=1), dtype=np.float64) / n
    col = np.asarray(mask.sum(axis=0), dtype=np.float64) / n
    ys, xs = np.where(mask)
    diag: dict[int, int] = {}
    anti: dict[int, int] = {}
    for y, x in zip(ys, xs):
        diag[int(y - x)] = diag.get(int(y - x), 0) + 1
        anti[int(y + x)] = anti.get(int(y + x), 0) + 1

    def top_stats(values: np.ndarray) -> list[float]:
        if len(values) == 0:
            return [0.0, 0.0, 0.0]
        sorted_values = np.sort(values)[::-1]
        return [float(sorted_values[0]), float(sorted_values[:3].sum()), float((sorted_values**2).sum())]

    return top_stats(row) + top_stats(col) + top_stats(np.array(list(diag.values()), dtype=np.float64) / n) + top_stats(np.array(list(anti.values()), dtype=np.float64) / n)


def wafer_geometric_features(wafer_map) -> np.ndarray:
    arr = np.asarray(wafer_map, dtype=np.uint8)
    wafer = arr > 0
    defect = arr == 2
    h, w = arr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    if wafer.any():
        cx = float(xx[wafer].mean())
        cy = float(yy[wafer].mean())
        rmax = float(np.sqrt(((xx[wafer] - cx) ** 2 + (yy[wafer] - cy) ** 2)).max()) + 1.0e-6
        wafer_area = int(wafer.sum())
    else:
        cx = (w - 1) / 2.0
        cy = (h - 1) / 2.0
        rmax = max(h, w) / 2.0
        wafer_area = max(1, h * w)
    dx = (xx - cx) / rmax
    dy = (yy - cy) / rmax
    radius = np.sqrt(dx * dx + dy * dy)
    theta = (np.arctan2(dy, dx) + np.pi) / (2 * np.pi)
    n_defect = int(defect.sum())
    out: list[float] = [float(h), float(w), float(h / max(1, w)), float(wafer_area / max(1, h * w)), float(n_defect / max(1, wafer_area))]
    out += projection_features(defect)
    out += connected_component_features(defect)
    if n_defect == 0:
        out += [0.0] * 54
        return _checked(out)
    xd = dx[defect]
    yd = dy[defect]
    rd = radius[defect]
    td = theta[defect]
    out += [
        float(xd.mean()),
        float(yd.mean()),
        float(rd.mean()),
        float(rd.std()),
        float(rd.min()),
        float(rd.max()),
        float((rd < 0.20).mean()),
        float((rd < 0.35).mean()),
        float((rd < 0.50).mean()),
        float((rd > 0.60).mean()),
        float((rd > 0.75).mean()),
        float((rd > 0.88).mean()),
    ]
    coords = np.stack([xd, yd], axis=1)
    cov = np.cov(coords.T) if len(coords) > 1 else np.eye(2) * 1.0e-6
    eigvals = np.sort(np.linalg.eigvalsh(cov))
    out += [float(eigvals[-1] / (eigvals[0] + 1.0e-6)), float(eigvals[-1]), float(eigvals[0])]
    ys, xs = np.where(defect)
    bbox_h = (ys.max() - ys.min() + 1) / max(1, h)
    bbox_w = (xs.max() - xs.min() + 1) / max(1, w)
    out += [float(bbox_h), float(bbox_w), float(bbox_h * bbox_w)]
    radial_hist, _ = np.histogram(rd, bins=np.linspace(0, 1.05, 11))
    angular_hist, _ = np.histogram(td, bins=np.linspace(0, 1, 17))
    out += (radial_hist / (n_defect + 1.0e-6)).tolist()
    out += (angular_hist / (n_defect + 1.0e-6)).tolist()
    for low, high in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        band = wafer & (radius >= low) & (radius < high)
        out.append(float((defect & band).sum() / max(1, int(band.sum()))))
    return _checked(out)


def _checked(values: list[float]) -> np.ndarray:
    features = np.asarray(values, dtype=np.float32)
    if features.size != FEATURE_SIZE:
        raise RuntimeError(f"Expected {FEATURE_SIZE} features, got {features.size}.")
    return features


def _init_worker(maps: Sequence) -> None:
    global _GLOBAL_MAPS
    _GLOBAL_MAPS = maps


def _feature_at(index: int) -> np.ndarray:
    if _GLOBAL_MAPS is None:
        raise RuntimeError("Feature worker was not initialized.")
    return wafer_geometric_features(_GLOBAL_MAPS[index])


def extract_feature_matrix(maps: Sequence, n_jobs: int = 1, chunksize: int = 128) -> np.ndarray:
    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1
    n_jobs = max(1, int(n_jobs))
    if n_jobs == 1:
        return np.vstack([wafer_geometric_features(x) for x in tqdm(maps, desc="geometry")]).astype(np.float32)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_jobs, initializer=_init_worker, initargs=(maps,)) as pool:
        rows = list(tqdm(pool.imap(_feature_at, range(len(maps)), chunksize=chunksize), total=len(maps), desc="geometry"))
    return np.vstack(rows).astype(np.float32)


def binned_onehot(wafer_map, grid_size: int = 8) -> np.ndarray:
    arr = np.clip(np.asarray(wafer_map, dtype=np.uint8), 0, 2)
    h, w = arr.shape
    y_edges = np.linspace(0, h, grid_size + 1).astype(int)
    x_edges = np.linspace(0, w, grid_size + 1).astype(int)
    out: list[float] = []
    for y0, y1 in zip(y_edges[:-1], y_edges[1:]):
        for x0, x1 in zip(x_edges[:-1], x_edges[1:]):
            patch = arr[y0 : max(y1, y0 + 1), x0 : max(x1, x0 + 1)]
            denom = max(1, int(patch.size))
            out.extend(float((patch == value).sum() / denom) for value in (0, 1, 2))
    return np.asarray(out, dtype=np.float32)


def extract_grid_matrix(maps: Sequence, grid_size: int = 8) -> np.ndarray:
    return np.vstack([binned_onehot(x, grid_size=grid_size) for x in tqdm(maps, desc="grid")]).astype(np.float32)

