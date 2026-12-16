"""Score brief anomalies in the measured arm joints."""

import numpy as np
from scipy.ndimage import median_filter

from .symbols import JointArray


def median_residual(state: JointArray, window: int) -> JointArray:
    """Measure each frame's largest deviation from a centered joint-wise median."""
    if not len(state):
        return np.empty(0)
    arm = state[:, :5]
    smoothed = median_filter(arm, size=(window, 1), mode="nearest")
    return np.abs(arm - smoothed).max(axis=1)
