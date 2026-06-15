"""Gymnasium environment for LTE SON optimization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.data.constants import (
    HIGH_DROP_THRESH,
    HIGH_INTERF_THRESH,
    HIGH_LOAD_THRESH,
    N_CM_ACTION,
    N_INCIDENT_CH,
    N_PM,
    PM_FEATURE_COLS,
    PROCESSED_DIR,
    RUNS_DIR,
)
from src.data.loader import NetworkData
from src.env.action_config import ActionConfig, get_action_config
from src.env.action_space import apply_action_to_cm
from src.env.reward import (
    COVERAGE_REWARD_WEIGHT,
    action_change_penalty,
    action_magnitude_penalty,
    boundary_hit_penalty,
    composite_score,
    compute_reward,
    compute_reward_demo,
    compute_reward_zone,
    zone_coverage_score,
)
from src.models.kpi_surrogate import SurrogatePredictor


class LTESONEnvironment(gym.Env):
    """
    Full-network observation (586 cells), actions on demo cluster cells.
    One step = one SON optimization decision.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        processed_dir: Path | None = None,
        surrogate_path: Path | None = None,
        max_steps: int = 5,
        split: str = "train",
        inject_scenario: dict | None = None,
        reward_mode: str = "global",
        scenario_pool: list[str] | None = None,
        scenario_prob: float = 0.0,
        action_cost: float = 0.0,
        action_magnitude_tilt: float = 0.0,
        action_magnitude_power: float = 0.0,
        boundary_penalty: float = 0.0,
        action_config: str | ActionConfig = "v4",
        incident_channels: bool = False,
        device: str = "cpu",
    ):
        super().__init__()
        self.processed_dir = processed_dir or PROCESSED_DIR
        self.net = NetworkData(self.processed_dir)
        self.n_cells = self.net.n_cells
        self.actionable_indices = self.net.demo_cell_indices
        self.n_actionable = len(self.actionable_indices)
        self.max_steps = max_steps
        self.split = split
        self.inject_scenario = inject_scenario or {}
        self.reward_mode = reward_mode
        self.scenario_pool = scenario_pool
        self.scenario_prob = scenario_prob
        self.action_cost = action_cost
        self.action_magnitude_tilt = action_magnitude_tilt
        self.action_magnitude_power = action_magnitude_power
        self.boundary_penalty = boundary_penalty
        self.action_config = (
            get_action_config(action_config)
            if isinstance(action_config, str)
            else action_config
        )
        self.incident_channels = incident_channels
        self._incident_cell_ids: list[str] = []
        self._active_scenario_id: str | None = None
        # cell_idx -> {feat_idx: value} kept frozen across steps (e.g. dead cells)
        self._frozen_overrides: dict[int, dict[int, float]] = {}
        self.device = device

        surrogate_path = surrogate_path or (RUNS_DIR / "surrogate" / "kpi_surrogate.pt")
        az_norm = (self.net.cm_azimuth % 360) / 360.0
        self.predictor = SurrogatePredictor.from_checkpoint(
            surrogate_path, self.net.neighbor_matrix, az_norm, device=device
        )

        obs_dim = self.n_cells * (N_PM + N_CM_ACTION)
        if self.incident_channels:
            obs_dim += self.n_cells * N_INCIDENT_CH
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        # 3 levels per tilt + per power for each actionable cell
        self.action_space = spaces.MultiDiscrete([3] * (self.n_actionable * 2))

        self._pm_df = {"train": self.net.pm_train, "val": self.net.pm_val, "all": self.net.pm_all}[split]
        self._seqs = self._pm_df["seq"].unique().tolist()
        self._rng = np.random.default_rng(42)

        self._pm: np.ndarray | None = None
        self._tilt: np.ndarray | None = None
        self._power: np.ndarray | None = None
        self._tilt_baseline: np.ndarray | None = None
        self._power_baseline: np.ndarray | None = None
        self._seq: int = 0
        self._step_count: int = 0

    def _incident_channel_array(self, pm: np.ndarray) -> np.ndarray:
        """Per-cell incident-awareness flags appended to the observation.

        Columns: [is_dead, load_anomaly, is_zone].
          - is_dead / is_zone are alarm-driven (the active incident cell(s) and
            their 1-hop topological neighbors). This mirrors a real SON trigger
            ("cell X is in outage, optimize its neighborhood"): it tells the
            agent WHERE the problem is, NOT what action to take.
          - load_anomaly is measured from observable PM (genuine congestion /
            interference), so it adds within-zone gradient and also fires on
            naturally congested cells.
        The policy still chooses every action freely - no action is forced.
        """
        n = self.n_cells
        idx = {col: i for i, col in enumerate(PM_FEATURE_COLS)}

        is_dead = np.zeros(n, dtype=np.float32)
        for i in self._dead_indices():
            is_dead[i] = 1.0

        is_zone = np.zeros(n, dtype=np.float32)
        for i in self._zone_indices():
            is_zone[i] = 1.0

        prb = pm[:, idx["prb_util_dl_pct"]]
        interf = pm[:, idx["ul_interference_dbm"]]
        drop = pm[:, idx["erab_drop_rate_pct"]]
        load_anomaly = (
            (prb > HIGH_LOAD_THRESH)
            | (interf > HIGH_INTERF_THRESH)
            | (drop > HIGH_DROP_THRESH)
        ).astype(np.float32)

        return np.stack([is_dead, load_anomaly, is_zone], axis=1).astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        cm = self.net.get_cm_action_array(self._tilt, self._power)
        parts = [self._pm.flatten(), cm.flatten()]
        if self.incident_channels:
            parts.append(self._incident_channel_array(self._pm).flatten())
        return np.concatenate(parts).astype(np.float32)

    def _apply_scenario_injection(self, pm: np.ndarray) -> np.ndarray:
        """Apply the active scenario to the freshly loaded PM matrix.

        Order: incident absolute overrides -> neighbor additive deltas
        (displaced traffic) -> legacy/cluster absolute overrides. Also records
        which cells must stay frozen across steps (dead cells).
        """
        pm = pm.copy()
        idx = {n: i for i, n in enumerate(PM_FEATURE_COLS)}
        self._frozen_overrides = {}

        incident_overrides = self.inject_scenario.get("incident_overrides", {})
        incident_idx_set: set[int] = set()
        for cid, vals in incident_overrides.items():
            if cid not in self.net.cell_index:
                continue
            i = self.net.cell_index[cid]
            incident_idx_set.add(i)
            frozen_for_cell: dict[int, float] = {}
            for k, v in vals.items():
                if k in idx:
                    pm[i, idx[k]] = float(v)
                    frozen_for_cell[idx[k]] = float(v)
            if self.inject_scenario.get("freeze_incident", False):
                self._frozen_overrides[i] = frozen_for_cell

        neighbor_delta = self.inject_scenario.get("neighbor_overrides_delta", {})
        if neighbor_delta and incident_idx_set:
            neighbor_idx_set: set[int] = set()
            for inc in incident_idx_set:
                for j in np.where(self.net.neighbor_matrix[inc] > 0)[0]:
                    j = int(j)
                    if j not in incident_idx_set:
                        neighbor_idx_set.add(j)
            for j in neighbor_idx_set:
                for k, dv in neighbor_delta.items():
                    if k in idx:
                        pm[j, idx[k]] = float(np.clip(pm[j, idx[k]] + dv, 0.0, 1.0))

        # legacy / cluster-wide absolute overrides (energy_save, custom UI)
        overrides = self.inject_scenario.get("pm_overrides", {})
        for cid, vals in overrides.items():
            if cid not in self.net.cell_index:
                continue
            i = self.net.cell_index[cid]
            for k, v in vals.items():
                if k in idx:
                    pm[i, idx[k]] = float(v)
        return pm

    def _apply_frozen(self, pm: np.ndarray) -> np.ndarray:
        """Re-impose frozen KPIs so a dead cell never 'heals' via the surrogate."""
        for cell_i, feats in self._frozen_overrides.items():
            for feat_i, val in feats.items():
                pm[cell_i, feat_i] = val
        return pm

    def _zone_indices(self) -> list[int]:
        """Incident cells plus their neighbors (the optimization zone)."""
        zone: set[int] = set()
        for inc in self._incident_indices():
            zone.add(inc)
            for j in np.where(self.net.neighbor_matrix[inc] > 0)[0]:
                zone.add(int(j))
        return sorted(zone)

    def _dead_indices(self) -> list[int]:
        """Frozen incident cells count as coverage holes (no coverage contribution)."""
        return sorted(self._frozen_overrides.keys())

    def _sample_training_scenario(self) -> None:
        if not self.scenario_pool or self._rng.random() >= self.scenario_prob:
            self.inject_scenario = {}
            self._incident_cell_ids = []
            self._active_scenario_id = None
            return
        from src.eval.scenarios import get_scenario, scenario_inject_dict

        sid = str(self._rng.choice(self.scenario_pool))
        scenario = get_scenario(sid)
        self.inject_scenario = scenario_inject_dict(scenario)
        self._incident_cell_ids = list(scenario.get("incident_cells", []))
        self._active_scenario_id = sid

    def _incident_indices(self) -> list[int]:
        return [
            self.net.cell_index[c]
            for c in self._incident_cell_ids
            if c in self.net.cell_index
        ]

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self.scenario_pool:
            self._sample_training_scenario()
        self._seq = int(self._rng.choice(self._seqs))
        self._pm = self.net.pm_matrix_at_seq(self._seq, self._pm_df)
        self._pm = self._apply_scenario_injection(self._pm)
        if not self.scenario_pool:
            # Keep incident ids consistent with the injected scenario so zone /
            # coverage logic works even when the caller did not set them.
            incident_overrides = self.inject_scenario.get("incident_overrides", {})
            if incident_overrides:
                self._incident_cell_ids = [
                    cid for cid in incident_overrides if cid in self.net.cell_index
                ]
        self._tilt = self.net.cm_tilt.copy()
        self._power = self.net.cm_power.copy()
        self._tilt_baseline = self._tilt.copy()
        self._power_baseline = self._power.copy()
        self._step_count = 0
        info: dict[str, Any] = {"seq": self._seq}
        if self._active_scenario_id:
            info["scenario_id"] = self._active_scenario_id
        return self._get_obs(), info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        pm_before = self._pm.copy()
        tilt_before = self._tilt.copy()
        power_before = self._power.copy()

        self._tilt, self._power, boundary_hits = apply_action_to_cm(
            self._tilt,
            self._power,
            self.actionable_indices,
            action,
            config=self.action_config,
            tilt_baseline=self._tilt_baseline,
            power_baseline=self._power_baseline,
        )

        cm = self.net.get_cm_action_array(self._tilt, self._power)
        hour = self.net.hour_features(self._seq)

        self._pm = self.predictor.predict(
            pm_before,
            cm,
            hour,
            tilt_before,
            power_before,
            self._tilt,
            self._power,
            None,
        )
        self._pm = self._apply_frozen(self._pm)

        reward = self._compute_step_reward(
            pm_before,
            self._pm,
            power_before,
            self._power,
            tilt_before,
            self._tilt,
            boundary_hits=boundary_hits,
        )

        self._step_count += 1
        terminated = self._step_count >= self.max_steps
        truncated = False

        info = {
            "score_before": float(composite_score(pm_before)),
            "score_after": float(composite_score(self._pm)),
            "tilt_before": tilt_before.copy(),
            "tilt_after": self._tilt.copy(),
            "power_before": power_before.copy(),
            "power_after": self._power.copy(),
        }
        if self._active_scenario_id:
            info["scenario_id"] = self._active_scenario_id
        return self._get_obs(), reward, terminated, truncated, info

    def _compute_step_reward(
        self,
        pm_before: np.ndarray,
        pm_after: np.ndarray,
        power_before: np.ndarray,
        power_after: np.ndarray,
        tilt_before: np.ndarray,
        tilt_after: np.ndarray,
        *,
        boundary_hits: int = 0,
    ) -> float:
        if self.reward_mode == "demo":
            reward = compute_reward_demo(pm_before, pm_after, self.actionable_indices)
        elif self.reward_mode == "zone":
            reward = compute_reward_zone(
                pm_before,
                pm_after,
                self._incident_indices(),
                self.net.neighbor_matrix,
                self.actionable_indices,
            )
            zone_idx = self._zone_indices()
            if zone_idx:
                dead = self._dead_indices()
                cov_before = zone_coverage_score(tilt_before, power_before, zone_idx, dead)
                cov_after = zone_coverage_score(tilt_after, power_after, zone_idx, dead)
                reward += COVERAGE_REWARD_WEIGHT * (cov_after - cov_before)
        else:
            return compute_reward(
                pm_before, pm_after, power_before, power_after, self.actionable_indices
            )
        reward -= action_change_penalty(
            tilt_before,
            tilt_after,
            power_before,
            power_after,
            self.actionable_indices,
            self.action_cost,
        )
        reward -= action_magnitude_penalty(
            tilt_before,
            tilt_after,
            power_before,
            power_after,
            self.actionable_indices,
            coef_tilt=self.action_magnitude_tilt,
            coef_power=self.action_magnitude_power,
        )
        reward -= boundary_hit_penalty(
            boundary_hits, self.actionable_indices, self.boundary_penalty
        )
        return reward
