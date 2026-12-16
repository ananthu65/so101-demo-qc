"""Replay joint readings through a bounded-state checker one frame at a time."""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .config import DEFAULT_SETTINGS, Settings
from .data import Episode
from .faults import FAULTS, FaultyEpisode
from .grammar import Thresholds
from .symbols import EMPTY, FPS, HOLD, OPEN, SYM, JointArray, classify_gripper, min_runs


@dataclass(frozen=True)
class StreamEvent:
    """An alert's estimated event time and the time it became available."""

    kind: str
    onset_s: float
    emitted_s: float
    reason: str


class StreamingChecker:
    """Confirm symbols causally and emit the first alert of each type per episode."""

    def __init__(self, thresholds: Thresholds, settings: Settings = DEFAULT_SETTINGS) -> None:
        self.thresholds = thresholds
        self.settings = settings
        self._min_len = min_runs(settings)
        self._frames = 0
        self._closed = False
        self._pending: int | None = None
        self._pending_start = 0
        self._confirmed: int | None = None
        self._held = False
        self._opened = False
        self._active = False
        self._still_frames = 0
        self._previous_arm: JointArray | None = None
        self._arm_window: deque[JointArray] = deque(maxlen=settings.median_window)
        self._emitted: set[str] = set()

    def _emit(self, kind: str, onset: int, observed: int, reason: str) -> list[StreamEvent]:
        if kind in self._emitted:
            return []
        self._emitted.add(kind)
        return [StreamEvent(kind, onset / FPS, observed / FPS, reason)]

    def _confirm(self, symbol: int, index: int) -> list[StreamEvent]:
        if symbol != self._pending:
            self._pending, self._pending_start = symbol, index
        if symbol == self._confirmed or index - self._pending_start + 1 < self._min_len[symbol]:
            return []
        previous, self._confirmed = self._confirmed, symbol
        onset = self._pending_start
        if symbol == OPEN:
            self._opened = self._active = True
        elif symbol == HOLD:
            repeated, self._held = self._held, True
            if repeated:
                return self._emit("regrasp", onset, index, "a second hold was confirmed")
        elif symbol == EMPTY:
            if self._held:
                self._active = False
            if previous == HOLD:
                return self._emit("drop", onset, index, "closed without a release command")
            if previous == OPEN and not self._held:
                return self._emit(
                    "missed_grasp", onset, index, "closed after opening without a hold"
                )
        return []

    def _median_step(self, arm: JointArray, index: int, observed: int) -> list[StreamEvent]:
        half = self.settings.median_window // 2
        if index == 0:
            self._arm_window.extend([arm] * half)
        self._arm_window.append(arm)
        if not self._opened or len(self._arm_window) < self.settings.median_window:
            return []
        values = np.asarray(self._arm_window)
        score = float(np.abs(values[half] - np.median(values, axis=0)).max())
        if score > self.thresholds["median_residual"]:
            return self._emit(
                "glitch",
                index - half,
                observed,
                f"joint deviates {score:.1f} units from its local median",
            )
        return []

    def update(self, state: ArrayLike, action: ArrayLike) -> list[StreamEvent]:
        """Consume one measured and commanded frame and return newly available alerts."""
        if self._closed:
            raise RuntimeError("Start a new checker for the next episode.")
        S, A = np.asarray(state, dtype=float), np.asarray(action, dtype=float)
        if (
            S.shape != (6,)
            or A.shape != (6,)
            or not (np.isfinite(S).all() and np.isfinite(A).all())
        ):
            raise ValueError(
                "Each frame needs six finite state values and six finite action values."
            )

        index = self._frames
        self._frames += 1
        symbol = int(classify_gripper(float(S[5]), float(A[5]), self.settings))
        alerts = self._confirm(symbol, index)
        arm = S[:5].copy()
        speed = 0.0 if self._previous_arm is None else float(np.abs(arm - self._previous_arm).sum())
        self._previous_arm = arm
        if self._active and speed < self.thresholds["still_speed"]:
            self._still_frames += 1
            if self._still_frames / FPS > self.thresholds["pause_s"]:
                start = index - self._still_frames + 1
                alerts += self._emit("pause", start, index, "arm exceeded the stillness limit")
        else:
            self._still_frames = 0

        if self.settings.glitch_method == "median_residual":
            alerts += self._median_step(arm, index, index)
        elif self._opened and speed > self.thresholds["jump"]:
            alerts += self._emit("glitch", index, index, f"joint jump of {speed:.0f} units")
        return alerts

    def finish(self) -> list[StreamEvent]:
        """Flush the median buffer and report faults knowable at end of recording."""
        if self._closed or not self._frames:
            self._closed = True
            return []
        self._closed = True
        alerts = []
        if self.settings.glitch_method == "median_residual" and self._previous_arm is not None:
            for offset in range(self.settings.median_window // 2):
                alerts += self._median_step(self._previous_arm, self._frames + offset, self._frames)
        if not self._held and "missed_grasp" not in self._emitted:
            alerts += self._emit("no_grasp", 0, self._frames, "no holding phase confirmed")
        last = self._confirmed if self._confirmed is not None else self._pending
        if last is not None and last != EMPTY:
            alerts += self._emit(
                "incomplete", self._frames, self._frames, f"recording ends in {SYM[last]}"
            )
        return alerts


def replay(ep: Episode, thr: Thresholds, settings: Settings) -> Iterator[StreamEvent]:
    """Feed frames to the online checker in recorded order."""
    checker = StreamingChecker(thr, settings)
    for state, action in zip(ep["S"], ep["A"], strict=True):
        yield from checker.update(state, action)
    yield from checker.finish()


def evaluate_stream(
    clean: list[Episode], faulty: list[FaultyEpisode], thr: Thresholds, settings: Settings
) -> dict:
    """Measure time from injection to the first matching alert actually emitted."""
    by_kind = {kind: [] for kind in FAULTS}
    early = dict.fromkeys(FAULTS, 0)
    counts = dict.fromkeys(FAULTS, 0)
    for ep in faulty:
        kind = ep["kind"]
        counts[kind] += 1
        match = next((event for event in replay(ep, thr, settings) if event.kind == kind), None)
        if match is not None:
            if match.emitted_s < ep["onset"]:
                early[kind] += 1
            else:
                by_kind[kind].append(match.emitted_s - ep["onset"])
    return {
        "faulty_trials": len(faulty),
        "clean_trials": len(clean),
        "false_alarms_on_clean": sum(bool(list(replay(ep, thr, settings))) for ep in clean),
        "detected": sum(map(len, by_kind.values())),
        "per_fault": {
            kind: {
                "n": counts[kind],
                "detected": len(delays),
                "early_matching_alerts": early[kind],
                "median_delay_s": round(float(np.median(delays)), 3) if delays else None,
            }
            for kind, delays in by_kind.items()
        },
    }
