"""Convert gripper telemetry into a sequence of task symbols."""

import numpy as np
from numpy.typing import NDArray

from .config import DEFAULT_SETTINGS, Settings

FPS = 30
EMPTY, OPEN, HOLD = range(3)
SYM = {EMPTY: "EMPTY", OPEN: "OPEN", HOLD: "HOLD"}

JointArray = NDArray[np.float64]
SymbolArray = NDArray[np.int_]
Run = tuple[int, int, int]


def symbols(
    S: JointArray, A: JointArray, settings: Settings = DEFAULT_SETTINGS
) -> SymbolArray:
    """Classify each frame and smooth brief flickers, retaining short releases."""
    measured, commanded = S[:, 5], A[:, 5]
    result = np.full(len(measured), EMPTY, dtype=int)
    result[(commanded > settings.open_cmd) | (measured > settings.measured_open)] = OPEN
    result[
        (commanded <= settings.open_cmd)
        & (measured - commanded > settings.hold_gap)
        & (measured <= settings.measured_open)
    ] = HOLD
    return clean_runs(result, {EMPTY: settings.min_empty, OPEN: settings.min_open, HOLD: settings.min_hold})


def runs(sym: SymbolArray) -> list[Run]:
    """Return (symbol, start, end-exclusive) runs."""
    result = []
    start = 0
    for end in range(1, len(sym) + 1):
        if end == len(sym) or sym[end] != sym[start]:
            result.append((int(sym[start]), start, end))
            start = end
    return result


def clean_runs(sym: SymbolArray, min_len: dict[int, int]) -> SymbolArray:
    """Merge the first short run into its left neighbor, or right at the start."""
    sym = sym.copy()
    while (segments := runs(sym)) and len(segments) > 1:
        for index, (label, start, end) in enumerate(segments):
            if end - start < min_len[label]:
                neighbor = segments[index - 1] if index > 0 else segments[1]
                sym[start:end] = neighbor[0]
                break
        else:
            break
    return sym


def arm_speed(S: JointArray) -> JointArray:
    """Sum absolute changes across the arm joints, with zero speed at the start."""
    if not len(S):
        return np.empty(0)
    return np.concatenate(([0.0], np.abs(np.diff(S[:, :5], axis=0)).sum(axis=1)))
