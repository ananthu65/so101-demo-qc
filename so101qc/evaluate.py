"""Calibrate on even episodes and evaluate against injected odd-episode faults."""

from dataclasses import dataclass, replace

import numpy as np

from .baseline import baseline_scores
from .config import DEFAULT_SETTINGS, Settings
from .data import Episode
from .faults import FAULTS, FaultyEpisode, can_inject, inject
from .grammar import CANONICAL, Flag, Thresholds, calibrate, check
from .learned import learned_results
from .metrics import summarize_predictions
from .sensitivity import sweep_thresholds
from .stream import evaluate_stream
from .symbols import FPS, SYM, runs, symbols

DATASET = "lerobot/svla_so101_pickplace"


@dataclass
class Evaluation:
    """Summary, per-trial detections, and episode data for reports."""

    results: dict
    thresholds: Thresholds
    settings: Settings
    clean: list[Episode]
    faulty: list[FaultyEpisode]
    clean_flags: list[list[Flag]]
    fault_flags: list[list[Flag]]


def split_episodes(episodes: list[Episode]) -> tuple[list[Episode], list[Episode]]:
    """Split by source episode before any fault injection."""
    return (
        [ep for ep in episodes if ep["id"] % 2 == 0],
        [ep for ep in episodes if ep["id"] % 2 == 1 and can_inject(ep)],
    )


def audit_episodes(episodes: list[Episode], thr: Thresholds, settings: Settings) -> dict:
    """Summarize phase sequences and retain flags from the unmodified recordings."""
    audit = []
    canonical = 0
    durations: dict[str, list[float]] = {"reach": [], "hold": [], "release_return": []}
    for ep in episodes:
        _, flags, labels = check(ep["S"], ep["A"], thr, settings)
        if flags:
            audit.append(
                {
                    "episode": ep["id"],
                    "seconds": round(len(ep["S"]) / FPS, 1),
                    "phases": " > ".join(labels),
                    "flags": [(kind, round(time, 1), reason) for kind, time, reason in flags],
                }
            )
        segments = runs(symbols(ep["S"], ep["A"], settings))
        if [SYM[label] for label, _, _ in segments] == CANONICAL:
            canonical += 1
            for name, (_, start, end) in zip(durations, segments[1:4]):
                durations[name].append((end - start) / FPS)
    return {
        "episodes": len(episodes),
        "canonical_parse": canonical,
        "phase_seconds_mean_sd": {
            name: [round(float(np.mean(values)), 2), round(float(np.std(values)), 2)]
            if values
            else None
            for name, values in durations.items()
        },
        "flagged": audit,
    }


def evaluate(
    episodes: list[Episode],
    nrows: int,
    *,
    settings: Settings = DEFAULT_SETTINGS,
    synthetic: bool = False,
) -> Evaluation:
    """Run the seed-fixed pilot experiment and collect reproducible summaries."""
    calib, clean = split_episodes(episodes)
    if not clean:
        raise ValueError("Evaluation needs an odd-numbered episode with an injectable task.")
    thr = calibrate(calib, settings)
    rng = np.random.default_rng(0)
    faulty = [inject(ep, kind, rng) for ep in clean for kind in FAULTS]
    clean_flags = [check(ep["S"], ep["A"], thr, settings)[1] for ep in clean]
    fault_flags = [check(ep["S"], ep["A"], thr, settings)[1] for ep in faulty]
    fp_clean = sum(map(bool, clean_flags))

    clean_scores, fault_scores = baseline_scores(calib, clean, faulty)
    budget = max(fp_clean, 1) / len(clean)
    cut = float(np.quantile(clean_scores, 1 - budget))
    per_fault = {}
    for kind in FAULTS:
        trials = [
            (ep, flags, score)
            for ep, flags, score in zip(faulty, fault_flags, fault_scores, strict=True)
            if ep["kind"] == kind
        ]
        errors = []
        for ep, flags, _ in trials:
            match = next((time for label, time, _ in flags if label == kind), None)
            if match is not None:
                errors.append(abs(match - ep["onset"]))
        per_fault[kind] = {
            "n": len(trials),
            "rules_detected": sum(bool(flags) for _, flags, _ in trials),
            "rules_right_type": len(errors),
            "rules_median_onset_err_s": round(float(np.median(errors)), 2) if errors else None,
            "baseline_detected": sum(int(score > cut) for _, _, score in trials),
        }
    dataset = "Synthetic smoke sample" if synthetic else f"{DATASET} (Apache-2.0)"
    results = {
        "dataset": f"{dataset}, {len(episodes)} episodes, {nrows} frames, {FPS} fps",
        "frame_rate_hz": FPS,
        "frames": nrows,
        "calibration_episodes": len(calib),
        "thresholds_from_even_episodes": {name: round(value, 3) for name, value in thr.items()},
        "real_audit": audit_episodes(episodes, thr, settings),
        "glitch_comparison": compare_glitch_detectors(clean, faulty, thr, settings),
        "learned_baseline": learned_results(calib, clean, faulty),
        "streaming": evaluate_stream(clean, faulty, thr, settings),
        "threshold_sensitivity": sweep_thresholds(calib, clean, faulty, settings),
        "fault_test": {
            "heldout_clean_episodes": len(clean),
            "false_alarms_on_clean": fp_clean,
            "per_fault": per_fault,
            "classification": summarize_predictions(clean, clean_flags, faulty, fault_flags),
            "baseline_false_alarms_on_clean": int((clean_scores > cut).sum()),
            "baseline_note": (
                "Isolation Forest on 8 episode statistics. The strict score cutoff uses a "
                "quantile of clean holdout scores, targeting the rules' false-alarm rate "
                "with a minimum budget of one episode. Ties can reduce the observed rate."
            ),
        },
    }
    return Evaluation(results, thr, settings, clean, faulty, clean_flags, fault_flags)


def compare_glitch_detectors(
    clean: list[Episode], faulty: list[FaultyEpisode], thr: Thresholds, settings: Settings
) -> dict:
    """Compare the pilot jump score and centered median residual on identical cases."""
    glitch_trials = [ep for ep in faulty if ep["kind"] == "glitch"]
    detectors = {}
    for method in ("jump", "median_residual"):
        selected = replace(settings, glitch_method=method)
        clean_flags = [check(ep["S"], ep["A"], thr, selected)[1] for ep in clean]
        fault_flags = [check(ep["S"], ep["A"], thr, selected)[1] for ep in glitch_trials]
        detectors[method] = {
            "glitches_found": sum(
                any(label == "glitch" for label, _, _ in flags) for flags in fault_flags
            ),
            "glitch_alarms_on_clean": sum(
                any(label == "glitch" for label, _, _ in flags) for flags in clean_flags
            ),
            "any_alarms_on_clean": sum(map(bool, clean_flags)),
        }
    return {
        "selected": settings.glitch_method,
        "glitch_trials": len(glitch_trials),
        "clean_trials": len(clean),
        "median_window_frames": settings.median_window,
        "detectors": detectors,
    }
