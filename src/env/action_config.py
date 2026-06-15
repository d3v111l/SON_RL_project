"""Action discretization profile for PPO (v4)."""

from __future__ import annotations

from dataclasses import dataclass

from src.data.constants import (
    POWER_MAX,
    POWER_MIN,
    POWER_STEP,
    TILT_MAX,
    TILT_MIN,
    TILT_STEP,
)


@dataclass(frozen=True)
class ActionConfig:
    name: str
    tilt_step: float
    power_step: float
    tilt_min: float
    tilt_max: float
    power_min: float
    power_max: float
    max_tilt_delta_episode: float | None = None
    max_power_delta_episode: float | None = None

    @classmethod
    def v4(cls) -> ActionConfig:
        """±5° tilt, ±1 dBm, tilt range [0, 120]."""
        return cls(
            name="v4",
            tilt_step=TILT_STEP,
            power_step=POWER_STEP,
            tilt_min=TILT_MIN,
            tilt_max=TILT_MAX,
            power_min=POWER_MIN,
            power_max=POWER_MAX,
            max_tilt_delta_episode=None,
            max_power_delta_episode=None,
        )


_PROFILES = {"v4": ActionConfig.v4}


def get_action_config(name: str) -> ActionConfig:
    key = (name or "v4").lower()
    if key not in _PROFILES:
        raise KeyError(f"Unknown action_config {name!r}; choose from {list(_PROFILES)}")
    return _PROFILES[key]()
