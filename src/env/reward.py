"""Reward function for SON RL environment."""

from __future__ import annotations

import numpy as np

from src.data.constants import (
    PM_FEATURE_COLS,
    POWER_MAX,
    POWER_MIN,
    TILT_MAX,
    TILT_MIN,
)

# Weight of the geometric coverage-integrity term added to the zone reward.
# Coverage deltas per step are small; this scales them to be comparable to the
# KPI composite delta so the agent is rewarded for refilling a coverage hole.
COVERAGE_REWARD_WEIGHT = 5.0


def _composite_score_array(pm: np.ndarray, cell_mask: np.ndarray | None = None) -> float:
    """Higher is better. pm: (n_cells, n_pm). cell_mask: bool (n_cells,) or None for all."""
    idx = {n: i for i, n in enumerate(PM_FEATURE_COLS)}
    if cell_mask is not None:
        pm = pm[cell_mask]
    if pm.shape[0] == 0:
        return 0.0
    avail = pm[:, idx["cell_avail_pct"]].mean()
    throughput = pm[:, idx["pdcp_vol_dl_mb"]].mean()
    drops = pm[:, idx["erab_drop_rate_pct"]].mean()
    interf = pm[:, idx["ul_interference_dbm"]].mean()
    prb = pm[:, idx["prb_util_dl_pct"]]
    balance = 1.0 - prb.std()
    ho = pm[:, idx["ho_succ_rate"]].mean()

    return float(
        2.0 * avail
        + 1.5 * throughput
        + 0.8 * balance
        + 0.5 * ho
        - 1.0 * drops
        - 0.5 * interf
    )


def composite_score(pm: np.ndarray) -> float:
    """Network-wide composite score."""
    return _composite_score_array(pm, cell_mask=None)


def composite_score_demo(pm: np.ndarray, demo_cell_indices: list[int]) -> float:
    """Composite score on demo-cluster cells only (metric D)."""
    mask = np.zeros(pm.shape[0], dtype=bool)
    for i in demo_cell_indices:
        mask[i] = True
    return _composite_score_array(pm, cell_mask=mask)


def composite_score_incident_zone(
    pm: np.ndarray,
    incident_cell_indices: list[int],
    neighbor_matrix: np.ndarray,
) -> float:
    """Incident cells + their neighbors (metric D for scenarios)."""
    zone = set(incident_cell_indices)
    for i in incident_cell_indices:
        for j in np.where(neighbor_matrix[i] > 0)[0]:
            zone.add(int(j))
    mask = np.zeros(pm.shape[0], dtype=bool)
    for i in zone:
        mask[i] = True
    return _composite_score_array(pm, cell_mask=mask)


def _norm_tilt(tilt: float) -> float:
    return float(np.clip((tilt - TILT_MIN) / (TILT_MAX - TILT_MIN), 0.0, 1.0))


def _norm_power(power: float) -> float:
    return float(np.clip((power - POWER_MIN) / (POWER_MAX - POWER_MIN), 0.0, 1.0))


def cell_coverage_capability(tilt: float, power: float) -> float:
    """Geometric coverage proxy for one cell in [0, 1].

    Higher TX power and lower electrical tilt both extend a cell's coverage
    reach (beam points further toward the horizon), so they raise this score.
    """
    return 0.5 * _norm_power(power) + 0.5 * (1.0 - _norm_tilt(tilt))


def zone_coverage_score(
    tilt: np.ndarray,
    power: np.ndarray,
    zone_indices: list[int],
    dead_indices: list[int] | None = None,
) -> float:
    """Mean coverage capability over the zone in [0, 1].

    Dead cells contribute 0 but still count in the denominator, so a blackout
    opens a coverage hole that drags the score down. Neighbors raising power /
    lowering tilt partially refill it (capped: a dead cell can never recover).
    """
    if not zone_indices:
        return 0.0
    dead = set(dead_indices or [])
    total = 0.0
    for i in zone_indices:
        if i in dead:
            continue
        total += cell_coverage_capability(float(tilt[i]), float(power[i]))
    return total / float(len(zone_indices))


def energy_penalty(
    power_old: np.ndarray,
    power_new: np.ndarray,
    prb: np.ndarray,
    actionable_indices: list[int],
) -> float:
    """Penalize power increase when load is low."""
    penalty = 0.0
    idx_prb = PM_FEATURE_COLS.index("prb_util_dl_pct")
    for i in actionable_indices:
        dp = power_new[i] - power_old[i]
        load = prb[i, idx_prb]
        if dp > 0 and load < 0.25:
            penalty += 0.1 * dp
        if dp < 0 and load < 0.35:
            penalty -= 0.05 * abs(dp)  # reward power down when low load
    return penalty


def compute_reward(
    pm_before: np.ndarray,
    pm_after: np.ndarray,
    power_before: np.ndarray,
    power_after: np.ndarray,
    actionable_indices: list[int],
) -> float:
    delta = composite_score(pm_after) - composite_score(pm_before)
    idx_prb = PM_FEATURE_COLS.index("prb_util_dl_pct")
    ep = energy_penalty(power_before, power_after, pm_after, actionable_indices)
    return float(delta - ep)


def compute_reward_demo(
    pm_before: np.ndarray,
    pm_after: np.ndarray,
    demo_cell_indices: list[int],
) -> float:
    before = composite_score_demo(pm_before, demo_cell_indices)
    after = composite_score_demo(pm_after, demo_cell_indices)
    return float(after - before)


def compute_reward_zone(
    pm_before: np.ndarray,
    pm_after: np.ndarray,
    incident_cell_indices: list[int],
    neighbor_matrix: np.ndarray,
    demo_cell_indices: list[int],
) -> float:
    """Zone delta when incident cells exist, else demo delta."""
    if incident_cell_indices:
        before = composite_score_incident_zone(
            pm_before, incident_cell_indices, neighbor_matrix
        )
        after = composite_score_incident_zone(
            pm_after, incident_cell_indices, neighbor_matrix
        )
        return float(after - before)
    return compute_reward_demo(pm_before, pm_after, demo_cell_indices)


def action_change_penalty(
    tilt_before: np.ndarray,
    tilt_after: np.ndarray,
    power_before: np.ndarray,
    power_after: np.ndarray,
    actionable_indices: list[int],
    coef: float,
) -> float:
    """Penalty proportional to fraction of CM knobs changed.

    Encourages 'do nothing unless needed': on calm episodes holding matches
    noop; on incident episodes the KPI gain outweighs this small cost.
    Max penalty (every knob changed) == coef.
    """
    if coef <= 0.0 or not actionable_indices:
        return 0.0
    changed = 0
    for i in actionable_indices:
        if tilt_after[i] != tilt_before[i]:
            changed += 1
        if power_after[i] != power_before[i]:
            changed += 1
    total_knobs = 2 * len(actionable_indices)
    return float(coef * changed / total_knobs)


def action_magnitude_penalty(
    tilt_before: np.ndarray,
    tilt_after: np.ndarray,
    power_before: np.ndarray,
    power_after: np.ndarray,
    actionable_indices: list[int],
    *,
    coef_tilt: float = 0.0,
    coef_power: float = 0.0,
) -> float:
    """Penalize large per-step CM moves (discourages aggressive 50-step drift)."""
    if not actionable_indices or (coef_tilt <= 0 and coef_power <= 0):
        return 0.0
    n = len(actionable_indices)
    tilt_sum = sum(abs(float(tilt_after[i] - tilt_before[i])) for i in actionable_indices)
    power_sum = sum(abs(float(power_after[i] - power_before[i])) for i in actionable_indices)
    return float(coef_tilt * tilt_sum / n + coef_power * power_sum / n)


def boundary_hit_penalty(boundary_hits: int, actionable_indices: list[int], coef: float) -> float:
    """Penalty when actions hit clamp / episode drift limits."""
    if coef <= 0 or boundary_hits <= 0 or not actionable_indices:
        return 0.0
    return float(coef * boundary_hits / len(actionable_indices))
