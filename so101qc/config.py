"""Read and validate checker thresholds stored in YAML."""

from dataclasses import dataclass, fields, replace
from math import isfinite
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "config.yaml"


@dataclass(frozen=True)
class Settings:
    """Gripper classification, smoothing and clean-motion calibration settings."""

    open_cmd: float
    hold_gap: float
    measured_open: float
    min_empty: int
    min_open: int
    min_hold: int
    still_percentile: float
    pause_margin_s: float
    jump_multiplier: float
    glitch_method: str
    median_window: int
    residual_multiplier: float

    def __post_init__(self) -> None:
        """Reject invalid limits before evaluating episodes."""
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name == "glitch_method":
                if value not in ("jump", "median_residual"):
                    raise ValueError("glitch_method must be jump or median_residual")
            elif field.name == "median_window":
                if type(value) is not int or value < 3 or value % 2 == 0:
                    raise ValueError("median_window must be an odd integer of at least three")
            elif field.name.startswith("min_"):
                if type(value) is not int or value < 1:
                    raise ValueError(f"{field.name} must be a positive integer")
            elif type(value) not in (float, int) or not isfinite(value):
                raise ValueError(f"{field.name} must be a finite number")
        if not 0 <= self.still_percentile <= 100:
            raise ValueError("still_percentile must be between 0 and 100")
        if self.hold_gap < 0 or self.pause_margin_s < 0 or self.jump_multiplier <= 0:
            raise ValueError(
                "hold_gap and pause_margin_s must be nonnegative; jump_multiplier must be positive"
            )
        if self.residual_multiplier <= 0:
            raise ValueError("residual_multiplier must be positive")


def read_mapping(path: Path) -> dict[str, Any]:
    """Load a YAML mapping with only known setting names."""
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path.name}: {exc}") from exc
    if not isinstance(values, dict):
        raise ValueError(f"{path.name} must contain a mapping of threshold names to values")
    unknown = values.keys() - {field.name for field in fields(Settings)}
    if unknown:
        raise ValueError("Unknown config values: " + ", ".join(sorted(map(str, unknown))))
    return values


DEFAULT_SETTINGS = Settings(**read_mapping(DEFAULT_PATH))


def load_settings(path: Path | None = None) -> Settings:
    """Apply the supplied overrides to the committed default configuration."""
    return DEFAULT_SETTINGS if path is None else replace(DEFAULT_SETTINGS, **read_mapping(path))
