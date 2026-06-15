"""Shared evaluation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from src.data.constants import PM_FEATURE_COLS, RUNS_DIR
from src.env.lteson_env import LTESONEnvironment
from src.env.reward import (
    composite_score,
    composite_score_demo,
    composite_score_incident_zone,
    zone_coverage_score,
)


def default_model_path() -> Path:
    final = RUNS_DIR / "ppo" / "ppo_son_final.zip"
    if final.exists():
        return final
    best = RUNS_DIR / "ppo" / "best" / "best_model.zip"
    if best.exists():
        return best
    raise FileNotFoundError("No trained model found in runs/ppo/")


def finetuned_model_path() -> Path:
    path = RUNS_DIR / "ppo" / "finetuned" / "ppo_son_finetuned.zip"
    if path.exists():
        return path
    raise FileNotFoundError(f"No fine-tuned model found: {path}")


def load_policy(model_path: Path, env: LTESONEnvironment, device: str = "cpu") -> PPO:
    return PPO.load(str(model_path), env=env, device=device)


def _incident_cell_indices(env: LTESONEnvironment, incident_cell_ids: list[str]) -> list[int]:
    return [env.net.cell_index[c] for c in incident_cell_ids if c in env.net.cell_index]


def apply_eval_action_mask(
    action: np.ndarray,
    env: LTESONEnvironment,
    scenario_id: str | None,
    incident_cell_ids: list[str] | None,
) -> np.ndarray:
    """B-variant: post-process policy actions at eval time (no retraining)."""
    if not scenario_id or not incident_cell_ids:
        return action

    n = env.n_actionable
    a = np.asarray(action, dtype=np.int64).reshape(n, 2).copy()
    incident_idx = set(_incident_cell_indices(env, incident_cell_ids))

    if scenario_id == "blackout":
        for k, cell_i in enumerate(env.actionable_indices):
            if cell_i in incident_idx:
                a[k, 0] = 1
                continue
            is_neighbor = any(
                env.net.neighbor_matrix[inc, cell_i] > 0 for inc in incident_idx
            )
            if is_neighbor:
                if a[k, 0] == 2:
                    a[k, 0] = 0
                if a[k, 1] == 1:
                    a[k, 1] = 2

    elif scenario_id == "overload":
        for k, cell_i in enumerate(env.actionable_indices):
            if cell_i in incident_idx:
                if a[k, 1] < 2:
                    a[k, 1] = 2
                continue
            is_neighbor = any(
                env.net.neighbor_matrix[inc, cell_i] > 0 for inc in incident_idx
            )
            if is_neighbor and a[k, 1] == 1:
                a[k, 1] = 2

    elif scenario_id == "energy_save":
        for k in range(n):
            if a[k, 1] == 2:
                a[k, 1] = 0

    return a.reshape(-1)


def _episode_score_metrics(
    env: LTESONEnvironment,
    pm_before: np.ndarray,
    pm_after: np.ndarray,
    incident_cell_ids: list[str] | None,
) -> dict[str, float]:
    global_before = composite_score(pm_before)
    global_after = composite_score(pm_after)
    demo_before = composite_score_demo(pm_before, env.actionable_indices)
    demo_after = composite_score_demo(pm_after, env.actionable_indices)
    out = {
        "score_before_global": global_before,
        "score_after_global": global_after,
        "score_delta_global": global_after - global_before,
        "score_before_demo": demo_before,
        "score_after_demo": demo_after,
        "score_delta_demo": demo_after - demo_before,
    }
    if incident_cell_ids:
        inc_idx = _incident_cell_indices(env, incident_cell_ids)
        zone_before = composite_score_incident_zone(
            pm_before, inc_idx, env.net.neighbor_matrix
        )
        zone_after = composite_score_incident_zone(
            pm_after, inc_idx, env.net.neighbor_matrix
        )
        out["score_before_zone"] = zone_before
        out["score_after_zone"] = zone_after
        out["score_delta_zone"] = zone_after - zone_before
    return out


def policy_snapshot_result(
    env: LTESONEnvironment,
    *,
    pm_before_first: np.ndarray,
    pm_after: np.ndarray,
    tilt_before: np.ndarray,
    tilt_after: np.ndarray,
    power_before: np.ndarray,
    power_after: np.ndarray,
    incident_cell_ids: list[str] | None,
    steps: int = 1,
    total_reward: float | None = None,
) -> dict[str, Any]:
    """Policy episode metrics from start-of-episode state to a snapshot."""
    result: dict[str, Any] = {
        "pm_before_first": pm_before_first,
        "pm_after": pm_after,
        "tilt_before": tilt_before,
        "tilt_after": tilt_after,
        "power_before": power_before,
        "power_after": power_after,
        "steps": steps,
    }
    if total_reward is not None:
        result["total_reward"] = total_reward
    result.update(
        _episode_score_metrics(env, pm_before_first, pm_after, incident_cell_ids)
    )
    if incident_cell_ids:
        zone_idx = env._zone_indices()
        dead = env._dead_indices()
        cov_before = zone_coverage_score(
            tilt_before, power_before, zone_idx, dead
        )
        cov_after = zone_coverage_score(
            tilt_after, power_after, zone_idx, dead
        )
        result["coverage_before_zone"] = cov_before
        result["coverage_after_zone"] = cov_after
        result["coverage_delta_zone"] = cov_after - cov_before
    return result


def run_episode(
    env: LTESONEnvironment,
    model: PPO | None,
    *,
    seed: int,
    max_steps: int | None = None,
    deterministic: bool = True,
    noop_action: bool = False,
    random_action: bool = False,
    scenario_id: str | None = None,
    incident_cell_ids: list[str] | None = None,
    use_action_mask: bool = False,
    step_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one episode; model=None uses zero action (no SON change)."""
    obs, reset_info = env.reset(seed=seed)
    tilt_at_reset = env._tilt.copy()
    power_at_reset = env._power.copy()
    rng = np.random.default_rng(seed)
    total_reward = 0.0
    steps = 0
    last_info: dict[str, Any] = {"seq": reset_info.get("seq")}

    limit = max_steps if max_steps is not None else env.max_steps
    pm_before_episode = env._pm.copy() if env._pm is not None else None

    while steps < limit:
        if noop_action:
            action = np.ones(env.action_space.shape, dtype=np.int64)
        elif random_action:
            action = rng.integers(0, 3, size=env.action_space.shape, dtype=np.int64)
        else:
            if model is None:
                raise ValueError(
                    "model is required unless noop_action=True or random_action=True"
                )
            action, _ = model.predict(obs, deterministic=deterministic)
            if use_action_mask:
                action = apply_eval_action_mask(
                    action, env, scenario_id, incident_cell_ids
                )
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        last_info = info
        steps += 1
        if step_history is not None and env._pm is not None:
            step_history.append(
                {
                    "step": steps,
                    "pm": env._pm.copy(),
                    "tilt": env._tilt.copy(),
                    "power": env._power.copy(),
                    "total_reward": total_reward,
                    "score_after": info.get("score_after"),
                }
            )
        if terminated or truncated:
            break

    pm_after_episode = env._pm.copy() if env._pm is not None else None
    tilt_after_episode = env._tilt.copy() if env._tilt is not None else tilt_at_reset
    power_after_episode = env._power.copy() if env._power is not None else power_at_reset

    score_before_ep: float | None = None
    score_after_ep: float | None = None
    if pm_before_episode is not None:
        score_before_ep = float(composite_score(pm_before_episode))
    if pm_after_episode is not None:
        score_after_ep = float(composite_score(pm_after_episode))

    result: dict[str, Any] = {
        "seed": seed,
        "seq": reset_info.get("seq"),
        "steps": steps,
        "total_reward": total_reward,
        "score_before": score_before_ep,
        "score_after": score_after_ep,
        "score_delta": (
            float(score_after_ep - score_before_ep)
            if score_before_ep is not None and score_after_ep is not None
            else None
        ),
        "tilt_before": tilt_at_reset,
        "tilt_after": tilt_after_episode,
        "power_before": power_at_reset,
        "power_after": power_after_episode,
        "pm_before_first": pm_before_episode,
        "pm_after": pm_after_episode,
    }
    if pm_before_episode is not None and pm_after_episode is not None:
        result.update(
            _episode_score_metrics(
                env, pm_before_episode, pm_after_episode, incident_cell_ids
            )
        )
    if incident_cell_ids and result.get("tilt_before") is not None:
        zone_idx = env._zone_indices()
        dead = env._dead_indices()
        cov_before = zone_coverage_score(
            result["tilt_before"], result["power_before"], zone_idx, dead
        )
        cov_after = zone_coverage_score(
            result["tilt_after"], result["power_after"], zone_idx, dead
        )
        result["coverage_before_zone"] = cov_before
        result["coverage_after_zone"] = cov_after
        result["coverage_delta_zone"] = cov_after - cov_before
    return result


def demo_cells_report(env: LTESONEnvironment, episode_result: dict[str, Any]) -> pd.DataFrame:
    """Build before/after table for demo-cluster cells."""
    rows = []
    pm_before = episode_result.get("pm_before_first")
    pm_after = episode_result.get("pm_after")
    tilt_b = episode_result["tilt_before"]
    tilt_a = episode_result["tilt_after"]
    power_b = episode_result["power_before"]
    power_a = episode_result["power_after"]

    for k, cell_idx in enumerate(env.actionable_indices):
        cell_id = env.net.cell_order[cell_idx]
        row: dict[str, Any] = {
            "cell_id": cell_id,
            "tilt_before": float(tilt_b[cell_idx]),
            "tilt_after": float(tilt_a[cell_idx]),
            "tilt_delta": float(tilt_a[cell_idx] - tilt_b[cell_idx]),
            "power_before_dbm": float(power_b[cell_idx]),
            "power_after_dbm": float(power_a[cell_idx]),
            "power_delta_dbm": float(power_a[cell_idx] - power_b[cell_idx]),
        }
        if pm_before is not None and pm_after is not None:
            for feat in PM_FEATURE_COLS:
                i = PM_FEATURE_COLS.index(feat)
                row[f"{feat}_before"] = float(pm_before[cell_idx, i])
                row[f"{feat}_after"] = float(pm_after[cell_idx, i])
                row[f"{feat}_delta"] = float(pm_after[cell_idx, i] - pm_before[cell_idx, i])
        rows.append(row)
    return pd.DataFrame(rows)


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
