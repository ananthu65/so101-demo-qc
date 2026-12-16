"""Synthetic gripper fixtures for the symbol rules and task grammar."""

import numpy as np
import pytest

from so101qc.grammar import CANONICAL, Thresholds, check
from so101qc.symbols import FPS, JointArray, symbols

GRIPPER = {"EMPTY": (1, 1), "OPEN": (20, 20), "HOLD": (7, 1)}
THRESHOLDS: Thresholds = {
    "still_speed": 0.1,
    "pause_s": 10.0,
    "jump": 100.0,
    "median_residual": 100.0,
}


def gripper_sequence(*segments: tuple[str, int]) -> tuple[JointArray, JointArray]:
    """Build measured and commanded arrays from labeled piecewise-constant runs."""
    pairs = np.array([GRIPPER[name] for name, length in segments for _ in range(length)])
    S = np.zeros((len(pairs), 6))
    A = np.zeros_like(S)
    S[:, 5], A[:, 5] = pairs.T
    return S, A


def test_gripper_symbols_and_quick_release() -> None:
    """Keep a release command long enough to distinguish it from a drop."""
    S, A = gripper_sequence(("EMPTY", 12), ("OPEN", 12), ("HOLD", 12), ("OPEN", 3), ("EMPTY", 12))
    expected = np.repeat([0, 1, 2, 1, 0], [12, 12, 12, 3, 12])
    np.testing.assert_array_equal(symbols(S, A), expected)
    _, flags, labels = check(S, A, THRESHOLDS)
    assert labels == CANONICAL
    assert flags == []


def test_brief_empty_flicker_does_not_break_hold() -> None:
    """Merge a brief EMPTY flicker into the surrounding hold."""
    S, A = gripper_sequence(("HOLD", 12), ("EMPTY", 2), ("HOLD", 12))
    np.testing.assert_array_equal(symbols(S, A), np.full(26, 2))


@pytest.mark.parametrize(
    ("labels", "kind", "frame"),
    [
        (["EMPTY", "OPEN", "EMPTY"], "missed_grasp", 24),
        (["EMPTY", "OPEN", "HOLD", "EMPTY"], "drop", 36),
        (["EMPTY", "OPEN", "HOLD", "OPEN", "HOLD", "OPEN", "EMPTY"], "regrasp", 48),
        (["EMPTY", "OPEN", "HOLD"], "incomplete", 36),
    ],
)
def test_grammar_reports_fault_and_time(labels: list[str], kind: str, frame: int) -> None:
    """Check the exact onset and a human-readable reason for each fault."""
    S, A = gripper_sequence(*[(label, 12) for label in labels])
    _, flags, _ = check(S, A, THRESHOLDS)
    [(actual, time_s, reason)] = flags
    assert actual == kind
    assert time_s == frame / FPS
    assert reason
