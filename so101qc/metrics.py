"""Multi-label fault metrics and uncertainty resampled by source episode."""

import numpy as np
from numpy.typing import NDArray

from .data import Episode
from .faults import FAULTS, FaultyEpisode
from .grammar import Flag

LABELS = (*FAULTS, "no_grasp", "no_flag")
TRUTH = (*FAULTS, "clean")
BOOTSTRAP_DRAWS = 2000
CONFIDENCE = 0.95


def ratio(numerator: NDArray, denominator: NDArray) -> NDArray[np.float64]:
    """Divide arrays while preserving undefined ratios as NaN."""
    return np.divide(
        numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator != 0
    )


def interval(samples: NDArray) -> list[float] | None:
    """Return an equal-tailed percentile interval for the defined samples."""
    valid = samples[np.isfinite(samples)]
    if not valid.size:
        return None
    tail = (1 - CONFIDENCE) / 2
    return np.quantile(valid, [tail, 1 - tail]).round(4).tolist()


def scalar(value: float) -> float | None:
    """Convert an undefined ratio to JSON null."""
    return round(float(value), 4) if np.isfinite(value) else None


def summarize_predictions(
    clean: list[Episode],
    clean_flags: list[list[Flag]],
    faulty: list[FaultyEpisode],
    fault_flags: list[list[Flag]],
) -> dict:
    """Calculate micro counts per label and row-normalized fractional confusion."""
    positions = {ep["id"]: i for i, ep in enumerate(clean)}
    predicted = np.zeros((len(clean), len(FAULTS)))
    correct = np.zeros_like(predicted)
    actual = np.zeros_like(predicted)
    confusion = np.zeros((len(clean), len(TRUTH), len(LABELS)))
    records = [(ep["id"], "clean", flags) for ep, flags in zip(clean, clean_flags, strict=True)]
    records += [
        (ep["id"], ep["kind"], flags) for ep, flags in zip(faulty, fault_flags, strict=True)
    ]
    for episode, truth, flags in records:
        group = positions[episode]
        names = {label for label, _, _ in flags} or {"no_flag"}
        for name in names:
            confusion[group, TRUTH.index(truth), LABELS.index(name)] += 1 / len(names)
            if name in FAULTS:
                predicted[group, FAULTS.index(name)] += 1
        if truth in FAULTS:
            index = FAULTS.index(truth)
            actual[group, index] += 1
            correct[group, index] += truth in names

    rng = np.random.default_rng(1)
    draws = rng.integers(len(clean), size=(BOOTSTRAP_DRAWS, len(clean)))
    bootstrap_correct = correct[draws].sum(axis=1)
    bootstrap_precision = ratio(bootstrap_correct, predicted[draws].sum(axis=1))
    bootstrap_recall = ratio(bootstrap_correct, actual[draws].sum(axis=1))
    precision = ratio(correct.sum(axis=0), predicted.sum(axis=0))
    recall = ratio(correct.sum(axis=0), actual.sum(axis=0))
    confusion_boot = confusion[draws].sum(axis=1)
    shares_boot = ratio(confusion_boot, confusion_boot.sum(axis=2, keepdims=True))
    matrix = confusion.sum(axis=0)
    shares = ratio(matrix, matrix.sum(axis=1, keepdims=True))

    return {
        "confidence_level": CONFIDENCE,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_unit": "held-out source episode, including all injected variants",
        "per_fault": {
            kind: {
                "precision": scalar(precision[i]),
                "precision_ci": interval(bootstrap_precision[:, i]),
                "recall": scalar(recall[i]),
                "recall_ci": interval(bootstrap_recall[:, i]),
            }
            for i, kind in enumerate(FAULTS)
        },
        "confusion": {
            "true_labels": list(TRUTH),
            "predicted_labels": list(LABELS),
            "row_fraction": shares.round(4).tolist(),
            "cell_cis": [
                [interval(shares_boot[:, row, col]) for col in range(len(LABELS))]
                for row in range(len(TRUTH))
            ],
        },
    }
