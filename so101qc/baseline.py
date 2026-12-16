"""Episode-level Isolation Forest comparator."""

import numpy as np
from sklearn.ensemble import IsolationForest

from .data import Episode
from .faults import FaultyEpisode
from .symbols import FPS, JointArray, arm_speed


def ep_features(S: JointArray, A: JointArray) -> JointArray:
    """Summarize episode length, arm motion, gripper readings and tracking error."""
    speed = arm_speed(S)
    gripper = S[:, 5]
    return np.array(
        [
            len(S) / FPS,
            speed.mean(),
            speed.max(),
            speed.std(),
            gripper.mean(),
            gripper.max(),
            (speed < 0.05).mean(),
            np.abs(S - A).mean(),
        ]
    )


def baseline_scores(
    train: list[Episode], clean: list[Episode], faulty: list[FaultyEpisode]
) -> tuple[JointArray, JointArray]:
    """Fit on clean calibration episodes and score clean and faulty holdouts."""
    training = np.array([ep_features(ep["S"], ep["A"]) for ep in train])
    mean = training.mean(axis=0)
    scale = training.std(axis=0) + 1e-9
    model = IsolationForest(n_estimators=300, random_state=0)
    model.fit((training - mean) / scale)
    features = np.array([ep_features(ep["S"], ep["A"]) for ep in [*clean, *faulty]])
    scores = -model.score_samples((features - mean) / scale)
    return scores[: len(clean)], scores[len(clean) :]
