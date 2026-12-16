"""Supervised baseline using pooled windowed joint features."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import Episode
from .faults import FAULTS, FaultyEpisode, can_inject, inject
from .symbols import FPS, JointArray

WINDOW = 15
STRIDE = 7


def window_features(ep: Episode) -> JointArray:
    """Pool joint motion and tracking statistics over overlapping fixed windows."""
    state = ep["S"]
    gap = state - ep["A"]
    speed = np.abs(np.diff(state, axis=0, prepend=state[:1]))
    last_start = max(0, len(state) - WINDOW)
    starts = list(range(0, last_start + 1, STRIDE))
    if starts[-1] != last_start:
        starts.append(last_start)

    windows = []
    for start in starts:
        span = slice(start, start + WINDOW)
        windows.append(
            np.concatenate(
                (
                    state[span].mean(axis=0),
                    state[span].std(axis=0),
                    gap[span].mean(axis=0),
                    np.abs(gap[span]).max(axis=0),
                    speed[span].mean(axis=0),
                    speed[span].max(axis=0),
                )
            )
        )
    stats = np.array(windows)
    return np.concatenate(
        (
            [len(state) / FPS],
            stats.mean(axis=0),
            stats.max(axis=0),
            stats.std(axis=0),
            stats[0],
            stats[-1],
        )
    )


def learned_results(
    calibration: list[Episode], clean: list[Episode], faulty: list[FaultyEpisode]
) -> dict:
    """Fit on even episodes and their variants, then predict the odd holdout labels."""
    rng = np.random.default_rng(2)
    training_faults = [
        inject(ep, kind, rng) for ep in calibration if can_inject(ep) for kind in FAULTS
    ]
    if not training_faults:
        return {
            "available": False,
            "reason": "The calibration split has no episodes eligible for fault injection.",
        }
    training = np.array([window_features(ep) for ep in [*calibration, *training_faults]])
    labels = ["clean"] * len(calibration) + [ep["kind"] for ep in training_faults]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=0))
    model.fit(training, labels)
    predictions = model.predict(np.array([window_features(ep) for ep in [*clean, *faulty]]))
    clean_predictions, fault_predictions = predictions[: len(clean)], predictions[len(clean) :]
    per_fault = {}
    for kind in FAULTS:
        mask = np.array([ep["kind"] == kind for ep in faulty])
        per_fault[kind] = {
            "n": int(mask.sum()),
            "correct_labels": int((fault_predictions[mask] == kind).sum()),
        }
    return {
        "available": True,
        "model": "Multinomial logistic regression with per-feature standardization",
        "window_frames": WINDOW,
        "stride_frames": STRIDE,
        "training_clean": len(calibration),
        "training_faulty": len(training_faults),
        "clean_trials": len(clean),
        "faulty_trials": len(faulty),
        "correct_labels": sum(entry["correct_labels"] for entry in per_fault.values()),
        "false_alarms_on_clean": int((clean_predictions != "clean").sum()),
        "decision": "Highest predicted class probability, with no holdout threshold fitting",
        "per_fault": per_fault,
    }
