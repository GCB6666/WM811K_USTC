"""Probability calibration and ensemble helpers."""

from __future__ import annotations

import numpy as np

from .metrics import compute_metrics


def normalize_probabilities(probs: np.ndarray, eps: float = 1.0e-12) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs, eps, None)
    return probs / probs.sum(axis=1, keepdims=True)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    temperature = max(float(temperature), 1.0e-6)
    probs = normalize_probabilities(probs)
    if abs(temperature - 1.0) < 1.0e-8:
        return probs.astype("float32")
    logits = np.log(probs) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return (exp / exp.sum(axis=1, keepdims=True)).astype("float32")


def negative_log_likelihood(probs: np.ndarray, y_true: np.ndarray) -> float:
    probs = normalize_probabilities(probs)
    y_true = np.asarray(y_true, dtype=np.int64)
    picked = probs[np.arange(len(y_true)), y_true]
    return float(-np.log(np.clip(picked, 1.0e-12, 1.0)).mean())


def temperature_grid(min_temp: float = 0.35, max_temp: float = 5.0, steps: int = 91) -> np.ndarray:
    min_temp = max(float(min_temp), 1.0e-4)
    max_temp = max(float(max_temp), min_temp)
    steps = max(2, int(steps))
    grid = np.geomspace(min_temp, max_temp, steps)
    grid = np.concatenate([grid, np.array([1.0], dtype=np.float64)])
    return np.unique(np.sort(grid))


def fit_temperature(
    probs: np.ndarray,
    y_true: np.ndarray,
    min_temp: float = 0.35,
    max_temp: float = 5.0,
    steps: int = 91,
) -> tuple[float, float, float]:
    """Fit one scalar temperature by validation NLL grid search."""

    before = negative_log_likelihood(probs, y_true)
    best_temp = 1.0
    best_nll = before
    for temp in temperature_grid(min_temp=min_temp, max_temp=max_temp, steps=steps):
        calibrated = apply_temperature(probs, float(temp))
        nll = negative_log_likelihood(calibrated, y_true)
        if nll < best_nll:
            best_nll = nll
            best_temp = float(temp)
    return best_temp, before, best_nll


def fit_temperatures(
    probs: list[np.ndarray],
    y_true: np.ndarray,
    names: list[str],
    min_temp: float = 0.35,
    max_temp: float = 5.0,
    steps: int = 91,
) -> tuple[list[float], dict[str, dict[str, float]]]:
    temperatures: list[float] = []
    summary: dict[str, dict[str, float]] = {}
    for name, prob in zip(names, probs):
        temp, before, after = fit_temperature(prob, y_true, min_temp=min_temp, max_temp=max_temp, steps=steps)
        temperatures.append(temp)
        summary[name] = {
            "temperature": temp,
            "nll_before": before,
            "nll_after": after,
        }
    return temperatures, summary


def calibrate_prob_list(probs: list[np.ndarray], temperatures: list[float]) -> list[np.ndarray]:
    if len(probs) != len(temperatures):
        raise ValueError("Probability list and temperature list have different lengths.")
    return [apply_temperature(prob, temp) for prob, temp in zip(probs, temperatures)]


def weighted_average(probs: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    stack = np.stack(probs, axis=0).astype("float32")
    weights = np.asarray(weights, dtype="float32")
    weights = weights / weights.sum()
    return np.einsum("m,mnc->nc", weights, stack, optimize=True)


def search_weights(
    probs: list[np.ndarray],
    y_true: np.ndarray,
    class_names: list[str],
    metric: str = "accuracy",
    samples: int = 5000,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    source_count = len(probs)
    stack = np.stack(probs, axis=0).astype("float32")
    candidates = [np.full(source_count, 1.0 / source_count, dtype="float64")]
    candidates.extend(np.eye(source_count, dtype="float64"))
    if samples > 0:
        rng = np.random.default_rng(seed)
        candidates.extend(rng.dirichlet(np.ones(source_count), size=int(samples)))

    best_weight = candidates[0]
    best_score = -1.0
    for start in range(0, len(candidates), 256):
        weights = np.asarray(candidates[start : start + 256], dtype="float32")
        ens = np.einsum("sm,mnc->snc", weights, stack, optimize=True)
        preds = ens.argmax(axis=2)
        if metric == "accuracy":
            scores = (preds == y_true[None, :]).mean(axis=1)
            index = int(scores.argmax())
            if float(scores[index]) > best_score:
                best_score = float(scores[index])
                best_weight = weights[index].astype("float64")
        else:
            for offset, pred in enumerate(preds):
                metrics = compute_metrics(y_true, pred, class_names)
                score = float(metrics[metric])
                if score > best_score:
                    best_score = score
                    best_weight = weights[offset].astype("float64")
    return best_weight / best_weight.sum(), best_score
