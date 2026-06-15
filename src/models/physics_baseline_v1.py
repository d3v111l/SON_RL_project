"""Original physics residual (v1) — restore from here if B-tuning is reverted."""

from __future__ import annotations

import numpy as np

from src.data.constants import PM_FEATURE_COLS, POWER_STEP, TILT_STEP


def apply_physics_residual(
    pm: np.ndarray,
    tilt: np.ndarray,
    power: np.ndarray,
    tilt_new: np.ndarray,
    power_new: np.ndarray,
    neighbor_matrix: np.ndarray,
) -> np.ndarray:
    n = pm.shape[0]
    delta = np.zeros_like(pm)
    d_tilt = (tilt_new - tilt) / TILT_STEP
    d_power = (power_new - power) / POWER_STEP
    idx = {name: i for i, name in enumerate(PM_FEATURE_COLS)}

    for i in range(n):
        dt, dp = d_tilt[i], d_power[i]
        if abs(dt) < 1e-6 and abs(dp) < 1e-6:
            continue
        delta[i, idx["cell_avail_pct"]] += -0.04 * dt
        delta[i, idx["pdcp_vol_dl_mb"]] += -0.03 * dt
        delta[i, idx["ul_interference_dbm"]] += 0.02 * dt
        delta[i, idx["prb_util_dl_pct"]] += -0.035 * dp
        delta[i, idx["pdcp_vol_dl_mb"]] += 0.025 * dp
        delta[i, idx["rrc_connected_mean"]] += -0.02 * dp
        nbrs = np.where(neighbor_matrix[i] > 0)[0]
        for j in nbrs:
            delta[j, idx["ho_succ_rate"]] += -0.015 * dt
            delta[j, idx["prb_util_dl_pct"]] += -0.02 * dt
            delta[j, idx["prb_util_dl_pct"]] += -0.015 * dp
            delta[j, idx["pdcp_vol_dl_mb"]] += 0.01 * dp

    return np.clip(delta, -0.25, 0.25)
