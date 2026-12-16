"""Measure the effect of gripper cutoffs on fixed held-out trials."""

from dataclasses import replace

from .config import Settings
from .data import Episode
from .faults import FaultyEpisode
from .grammar import calibrate, check


def sweep_thresholds(
    calibration: list[Episode],
    clean: list[Episode],
    faulty: list[FaultyEpisode],
    settings: Settings,
) -> dict:
    """Refit motion limits for each gripper cutoff pair using the calibration split."""
    opens = [settings.open_cmd + offset for offset in range(-2, 3)]
    gaps = sorted({max(0.0, settings.hold_gap + offset) for offset in range(-2, 3)})
    right_labels = []
    alarms = []
    for gap in gaps:
        recall_row = []
        alarm_row = []
        for opened in opens:
            point = replace(settings, hold_gap=gap, open_cmd=opened)
            thr = calibrate(calibration, point)
            recall_row.append(
                sum(
                    any(
                        label == ep["kind"]
                        for label, _, _ in check(ep["S"], ep["A"], thr, point)[1]
                    )
                    for ep in faulty
                )
            )
            alarm_row.append(sum(bool(check(ep["S"], ep["A"], thr, point)[1]) for ep in clean))
        right_labels.append(recall_row)
        alarms.append(alarm_row)
    return {
        "open_cmd": opens,
        "hold_gap": gaps,
        "reference_open_cmd": settings.open_cmd,
        "reference_hold_gap": settings.hold_gap,
        "faulty_trials": len(faulty),
        "clean_trials": len(clean),
        "correct_labels": right_labels,
        "false_alarms": alarms,
    }
