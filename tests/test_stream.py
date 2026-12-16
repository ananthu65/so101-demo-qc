"""Streaming latency checks at the first observable alert."""

import numpy as np
import pytest

from so101qc.grammar import Thresholds
from so101qc.stream import StreamingChecker
from so101qc.symbols import FPS

THRESHOLDS: Thresholds = {
    "still_speed": 0.0,
    "pause_s": 10.0,
    "jump": 100.0,
    "median_residual": 10.0,
}


def test_glitch_waits_for_median_lookahead() -> None:
    """Emit once the median window has enough frames after the spike."""
    checker = StreamingChecker(THRESHOLDS)
    action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 20.0])
    glitches = []
    for frame in range(18):
        state = action.copy()
        if 10 <= frame < 13:
            state[0] = 25.0
        glitches.extend(event for event in checker.update(state, action) if event.kind == "glitch")
        if frame < 13:
            assert glitches == []
    [alert] = glitches
    assert alert.onset_s == pytest.approx(10 / FPS)
    assert alert.emitted_s == pytest.approx(13 / FPS)


def test_incomplete_is_emitted_at_end_of_recording() -> None:
    """Use the recording end time when a hold never returns to rest."""
    checker = StreamingChecker(THRESHOLDS)
    state = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 7.0])
    action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    for _ in range(15):
        assert checker.update(state, action) == []
    [alert] = checker.finish()
    assert alert.kind == "incomplete"
    assert alert.emitted_s == alert.onset_s == 15 / FPS
    assert checker.finish() == []
