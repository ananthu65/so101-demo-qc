"""Flag departures from the pick-and-place sequence and motion envelope."""

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from .config import DEFAULT_SETTINGS, Settings
from .data import Episode
from .glitch import median_residual
from .symbols import EMPTY, FPS, HOLD, OPEN, SYM, JointArray, arm_speed, runs, symbols

CANONICAL = ["EMPTY", "OPEN", "HOLD", "OPEN", "EMPTY"]
Flag = tuple[str, float, str]
Phase = tuple[str, float, float]


class Thresholds(TypedDict):
    """Motion thresholds estimated on the calibration split."""

    still_speed: float
    pause_s: float
    jump: float
    median_residual: float


def longest_still(still: NDArray[np.bool_]) -> tuple[int, int]:
    """Return the length and start offset of the first longest still spell."""
    best = length = start = best_start = 0
    for index, is_still in enumerate(still):
        if is_still:
            if length == 0:
                start = index
            length += 1
            if length > best:
                best, best_start = length, start
        else:
            length = 0
    return best, best_start


def check(
    S: JointArray, A: JointArray, thr: Thresholds, settings: Settings = DEFAULT_SETTINGS
) -> tuple[list[Phase], list[Flag], list[str]]:
    """Return the phase sequence and the type, time and reason of each flag."""
    segments = runs(symbols(S, A, settings))
    holds = [(start, end) for label, start, end in segments if label == HOLD]
    flags: list[Flag] = []
    for previous, current in zip(segments, segments[1:]):
        prev_label, prev_start, _ = previous
        label, start, _ = current
        if prev_label == OPEN and label == EMPTY:
            if not any(end <= prev_start for _, end in holds):
                flags.append(
                    (
                        "missed_grasp",
                        start / FPS,
                        "gripper closed fully after reaching: nothing grasped",
                    )
                )
        if prev_label == HOLD and label == EMPTY:
            flags.append(
                (
                    "drop",
                    start / FPS,
                    "fingers closed fully while still commanded closed: object slipped",
                )
            )
    if len(holds) > 1:
        flags.append(("regrasp", holds[1][0] / FPS, f"{len(holds)} separate grasps in one episode"))
    if not holds and not any(kind == "missed_grasp" for kind, _, _ in flags):
        flags.append(("no_grasp", 0.0, "no holding phase found"))

    opens = [(start, end) for label, start, end in segments if label == OPEN]
    if opens:
        start, end = opens[0][0], opens[-1][1]
        speed = arm_speed(S)
        length, offset = longest_still(speed[start:end] < thr["still_speed"])
        if length / FPS > thr["pause_s"]:
            flags.append(
                (
                    "pause",
                    (start + offset) / FPS,
                    f"arm still for {length / FPS:.1f} s in the middle of the task",
                )
            )
        scores = (
            speed
            if settings.glitch_method == "jump"
            else median_residual(S, settings.median_window)
        )
        peak = int(np.argmax(scores))
        score = scores[peak]
        if score > thr[settings.glitch_method]:
            if settings.glitch_method == "jump":
                reason = f"joint jump of {score:.0f} units in one frame (teleop glitch?)"
            else:
                reason = f"joint reading deviates {score:.1f} units from its local median"
            flags.append(("glitch", peak / FPS, reason))
    if segments and segments[-1][0] != EMPTY:
        last = SYM[segments[-1][0]]
        flags.append(("incomplete", len(S) / FPS, f"episode ends in {last}, not back at rest"))

    phases = [(SYM[label], start / FPS, end / FPS) for label, start, end in segments]
    return phases, flags, [label for label, _, _ in phases]


def calibrate(episodes: list[Episode], settings: Settings = DEFAULT_SETTINGS) -> Thresholds:
    """Fit the motion limits using only the calibration demonstrations."""
    if not episodes:
        raise ValueError("Calibration requires at least one even-numbered episode.")
    speeds = [arm_speed(ep["S"]) for ep in episodes]
    all_speeds = np.concatenate(speeds)
    moving = all_speeds[all_speeds > 0]
    still_speed = float(np.percentile(moving, settings.still_percentile)) if moving.size else 0.0
    still_runs = []
    for ep, speed in zip(episodes, speeds, strict=True):
        opens = [
            (start, end)
            for label, start, end in runs(symbols(ep["S"], ep["A"], settings))
            if label == OPEN
        ]
        if opens:
            span = speed[opens[0][0] : opens[-1][1]]
            still_runs.append(longest_still(span < still_speed)[0] / FPS)
    return {
        "still_speed": still_speed,
        "pause_s": max(still_runs, default=0.0) + settings.pause_margin_s,
        "jump": settings.jump_multiplier * float(max(speed.max(initial=0.0) for speed in speeds)),
        "median_residual": settings.residual_multiplier
        * float(
            max(
                median_residual(ep["S"], settings.median_window).max(initial=0.0) for ep in episodes
            )
        ),
    }
