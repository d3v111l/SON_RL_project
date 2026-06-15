"""Physics-inspired residual for CM changes on KPI (B-tuned, stronger coverage/HO)."""

from __future__ import annotations

import numpy as np

from src.data.constants import PM_FEATURE_COLS, POWER_STEP, TILT_STEP

# Set False to use coefficients from physics_baseline_v1.py
USE_TUNED_PHYSICS = False


def apply_physics_residual(
    pm: np.ndarray,
    tilt: np.ndarray,
    power: np.ndarray,
    tilt_new: np.ndarray,
    power_new: np.ndarray,
    neighbor_matrix: np.ndarray,
) -> np.ndarray:
    if not USE_TUNED_PHYSICS:
        from src.models.physics_baseline_v1 import apply_physics_residual as _base

        return _base(pm, tilt, power, tilt_new, power_new, neighbor_matrix)

    n = pm.shape[0]
    delta = np.zeros_like(pm)
    d_tilt = (tilt_new - tilt) / TILT_STEP
    d_power = (power_new - power) / POWER_STEP
    idx = {name: i for i, name in enumerate(PM_FEATURE_COLS)}

    for i in range(n):
        dt, dp = d_tilt[i], d_power[i]
        if abs(dt) < 1e-6 and abs(dp) < 1e-6:
            continue

        # Tilt down -> coverage / availability up
        delta[i, idx["cell_avail_pct"]] += -0.06 * dt
        delta[i, idx["pdcp_vol_dl_mb"]] += -0.04 * dt
        delta[i, idx["ul_interference_dbm"]] += 0.015 * dt

        # Power up -> capacity, offload PRB
        delta[i, idx["prb_util_dl_pct"]] += -0.045 * dp
        delta[i, idx["pdcp_vol_dl_mb"]] += 0.03 * dp
        delta[i, idx["rrc_connected_mean"]] += -0.025 * dp

        nbrs = np.where(neighbor_matrix[i] > 0)[0]
        for j in nbrs:
            delta[j, idx["ho_succ_rate"]] += -0.025 * dt
            delta[j, idx["prb_util_dl_pct"]] += -0.03 * dt
            delta[j, idx["cell_avail_pct"]] += -0.03 * dt
            delta[j, idx["prb_util_dl_pct"]] += -0.025 * dp
            delta[j, idx["pdcp_vol_dl_mb"]] += 0.015 * dp

    return np.clip(delta, -0.3, 0.3)
