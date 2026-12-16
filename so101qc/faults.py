"""Create labeled fault variants without modifying the source episodes."""

import numpy as np

from .data import Episode
from .symbols import FPS, HOLD, OPEN, JointArray, runs, symbols

FAULTS = ("missed_grasp", "drop", "regrasp", "pause", "glitch", "incomplete")


class FaultyEpisode(Episode):
    """A copy of an episode with one known injected fault and onset time."""

    kind: str
    onset: float


def hold_run(S: JointArray, A: JointArray) -> tuple[int, int] | None:
    """Return the bounds of the first holding phase, if any."""
    return next(((start, end) for label, start, end in runs(symbols(S, A)) if label == HOLD), None)


def can_inject(ep: Episode) -> bool:
    """Check for the hold and task window required by the injection protocol."""
    segments = runs(symbols(ep["S"], ep["A"]))
    opens = [(start, end) for label, start, end in segments if label == OPEN]
    return (
        bool(opens)
        and opens[-1][1] - opens[0][0] > 30
        and any(label == HOLD and end - start > 5 for label, start, end in segments)
    )


def inject(ep: Episode, kind: str, rng: np.random.Generator) -> FaultyEpisode:
    """Inject one known fault using the pilot protocol."""
    S, A = ep["S"].copy(), ep["A"].copy()
    segments = runs(symbols(S, A))
    hold = next(((start, end) for label, start, end in segments if label == HOLD), None)
    opens = [(start, end) for label, start, end in segments if label == OPEN]
    if hold is None or not opens:
        raise ValueError("Injection requires a holding phase and a task window.")
    start, end = hold

    if kind == "missed_grasp":
        S[start:end, 5] = A[start:end, 5]
        onset = start
    elif kind == "drop":
        onset = (start + end) // 2
        S[onset:end, 5] = A[onset:end, 5]
    elif kind == "regrasp":
        middle = min(start + FPS, end - 5)
        opened, closed = opens[0]
        length = min(20, closed - opened)
        reopen = slice(opened, opened + length)
        added_s = np.repeat(S[middle:middle + 1], length, axis=0)
        added_a = np.repeat(A[middle:middle + 1], length, axis=0)
        added_s[:, 5], added_a[:, 5] = S[reopen, 5], A[reopen, 5]
        S = np.concatenate((S[:middle], added_s, S[middle:]))
        A = np.concatenate((A[:middle], added_a, A[middle:]))
        onset = middle + length
    elif kind == "pause":
        onset = int(rng.integers(opens[0][0] + 15, opens[-1][1] - 15))
        S = np.concatenate((S[:onset], np.repeat(S[onset:onset + 1], 2 * FPS, 0), S[onset:]))
        A = np.concatenate((A[:onset], np.repeat(A[onset:onset + 1], 2 * FPS, 0), A[onset:]))
    elif kind == "glitch":
        onset = int(rng.integers(opens[0][0] + 15, opens[-1][1] - 15))
        joint = int(rng.integers(0, 5))
        S[onset:onset + 3, joint] += 25.0
    elif kind == "incomplete":
        onset = (start + end) // 2
        S, A = S[:onset], A[:onset]
    else:
        raise ValueError(f"Unknown fault: {kind}")
    return {"id": ep["id"], "S": S, "A": A, "kind": kind, "onset": onset / FPS}
