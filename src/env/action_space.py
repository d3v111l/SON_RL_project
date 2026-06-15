"""Action decoding for tilt/power changes."""

from __future__ import annotations

import numpy as np

from src.data.constants import N_ACTION_LEVELS
from src.env.action_config import ActionConfig, get_action_config


def decode_action(action: np.ndarray, n_actionable: int) -> np.ndarray:
    """
    action: flat array length n_actionable * 2, values in {0,1,2} -> {-1,0,+1}
    Returns (n_actionable, 2) deltas in steps.
    """
    mapping = np.array([-1, 0, 1], dtype=np.int32)
    a = action.reshape(n_actionable, 2)
    return mapping[a]


def apply_action_to_cm(
    tilt: np.ndarray,
    power: np.ndarray,
    actionable_indices: list[int],
    action: np.ndarray,
    *,
    config: ActionConfig | str = "v4",
    tilt_baseline: np.ndarray | None = None,
    power_baseline: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Apply discrete actions; return (tilt, power, boundary_hits).

    When baselines are set, each cell is clamped to baseline ± episode drift limits
    in addition to global min/max — stops 50-step runaway to tilt=0.
    """
    cfg = get_action_config(config) if isinstance(config, str) else config
    tilt_new = tilt.copy()
    power_new = power.copy()
    deltas = decode_action(action, len(actionable_indices))
    boundary_hits = 0

    for k, cell_i in enumerate(actionable_indices):
        dt, dp = int(deltas[k, 0]), int(deltas[k, 1])
        t_lo, t_hi = cfg.tilt_min, cfg.tilt_max
        p_lo, p_hi = cfg.power_min, cfg.power_max
        if tilt_baseline is not None and cfg.max_tilt_delta_episode is not None:
            base = float(tilt_baseline[cell_i])
            t_lo = max(t_lo, base - cfg.max_tilt_delta_episode)
            t_hi = min(t_hi, base + cfg.max_tilt_delta_episode)
        if power_baseline is not None and cfg.max_power_delta_episode is not None:
            base = float(power_baseline[cell_i])
            p_lo = max(p_lo, base - cfg.max_power_delta_episode)
            p_hi = min(p_hi, base + cfg.max_power_delta_episode)

        raw_t = tilt[cell_i] + dt * cfg.tilt_step
        raw_p = power[cell_i] + dp * cfg.power_step
        clamped_t = float(np.clip(raw_t, t_lo, t_hi))
        clamped_p = float(np.clip(raw_p, p_lo, p_hi))
        if clamped_t != raw_t or clamped_p != raw_p:
            boundary_hits += 1
        tilt_new[cell_i] = clamped_t
        power_new[cell_i] = clamped_p

    return tilt_new, power_new, boundary_hits
