"""Run the env/policy live and assemble before/after tables and metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.constants import PM_FEATURE_COLS
from src.env.lteson_env import LTESONEnvironment
from src.eval.common import demo_cells_report, policy_snapshot_result, run_episode
from src.eval.scenarios import SCENARIOS
from src.ui.loaders import get_env, get_model, model_needs_channels, model_action_config

_IDX = {n: i for i, n in enumerate(PM_FEATURE_COLS)}

# Key KPIs surfaced in hover / before-after table.
HOVER_KPIS = ["cell_avail_pct", "prb_util_dl_pct", "ul_interference_dbm", "erab_drop_rate_pct"]

DEFAULT_SEED = 42

# Custom incident kind -> scenario template providing incident/neighbor effects.
_KIND_TO_SCENARIO = {
    "blackout": "blackout",
    "overload": "overload",
    "interference": "interference",
    "low_load": "energy_save",
}


@dataclass
class RunOutput:
    results: dict[str, dict[str, Any]]
    report_df: pd.DataFrame
    info_df: pd.DataFrame
    cell_delta: dict[str, float]
    metrics: dict[str, float]
    incident_cell_ids: list[str]
    zone_cell_ids: list[str]
    scenario_id: str | None
    is_energy: bool
    max_steps: int = 1
    step_history: list[dict[str, Any]] | None = None
    step_views: list["RunOutput"] | None = None
    model_label: str = ""
    seed: int = DEFAULT_SEED
    view_step: int | None = None

    def at_step(self, step: int) -> RunOutput:
        """Return metrics/map/table view after step (1-based)."""
        if self.step_views and 1 <= step <= len(self.step_views):
            return self.step_views[step - 1]
        return self

    @property
    def step_info_dfs(self) -> list[pd.DataFrame] | None:
        if not self.step_views:
            return None
        return [v.info_df for v in self.step_views]


def per_cell_score(pm_row: np.ndarray) -> float:
    return float(
        2.0 * pm_row[_IDX["cell_avail_pct"]]
        + 1.5 * pm_row[_IDX["pdcp_vol_dl_mb"]]
        + 0.5 * pm_row[_IDX["ho_succ_rate"]]
        - 1.0 * pm_row[_IDX["erab_drop_rate_pct"]]
        - 0.5 * pm_row[_IDX["ul_interference_dbm"]]
    )


def build_custom_inject(
    cell_id: str,
    kind: str,
    demo_cell_ids: list[str],
) -> tuple[dict, list[str]]:
    """Build an inject_scenario dict for a user-chosen incident.

    Reuses the scenario templates so a custom incident behaves like the
    predefined ones: incident cell forced, neighbors loaded with displaced
    traffic, and dead cells frozen (blackout).
    """
    template = SCENARIOS[_KIND_TO_SCENARIO[kind]]
    if kind == "low_load":
        cluster_template = next(iter(template["pm_overrides"].values()))
        overrides = {cid: dict(cluster_template) for cid in demo_cell_ids}
        return {"pm_overrides": overrides}, []

    incident_template = next(iter(template["incident_overrides"].values()))
    spec: dict = {
        "incident_overrides": {cell_id: dict(incident_template)},
        "freeze_incident": bool(template.get("freeze_incident", False)),
    }
    if template.get("neighbor_overrides_delta"):
        spec["neighbor_overrides_delta"] = dict(template["neighbor_overrides_delta"])
    return spec, [cell_id]


def _apply_scenario_state(
    env: LTESONEnvironment,
    inject_scenario: dict,
    incident_cell_ids: list[str],
    scenario_id: str | None,
) -> None:
    env.inject_scenario = inject_scenario or {}
    env._incident_cell_ids = list(incident_cell_ids)
    env._active_scenario_id = scenario_id


def _incident_zone_cells(env: LTESONEnvironment, incident_cell_ids: list[str]) -> list[str]:
    demo_set = {env.net.cell_order[i] for i in env.actionable_indices}
    zone = set(incident_cell_ids)
    for cid in incident_cell_ids:
        if cid in env.net.cell_index:
            i = env.net.cell_index[cid]
            for j in np.where(env.net.neighbor_matrix[i] > 0)[0]:
                zone.add(env.net.cell_order[int(j)])
    return [c for c in env.net.cell_order if c in zone and c in demo_set]


def _cell_score_delta(env: LTESONEnvironment, policy_res: dict[str, Any]) -> dict[str, float]:
    pm_before = policy_res.get("pm_before_first")
    pm_after = policy_res.get("pm_after")
    delta: dict[str, float] = {}
    if pm_before is None or pm_after is None:
        return delta
    for cell_idx in env.actionable_indices:
        cid = env.net.cell_order[cell_idx]
        delta[cid] = per_cell_score(pm_after[cell_idx]) - per_cell_score(pm_before[cell_idx])
    return delta


def _build_info_df(
    report_df: pd.DataFrame,
    cell_delta: dict[str, float],
    site_of: dict[str, str],
    incident_cell_ids: list[str],
) -> pd.DataFrame:
    rows = []
    incident = set(incident_cell_ids)
    for _, r in report_df.iterrows():
        cid = r["cell_id"]
        row = {
            "cell_id": cid,
            "site_id": site_of.get(cid, ""),
            "score_delta": cell_delta.get(cid, 0.0),
            "tilt_before": r["tilt_before"],
            "tilt_after": r["tilt_after"],
            "power_before_dbm": r["power_before_dbm"],
            "power_after_dbm": r["power_after_dbm"],
            "is_incident": cid in incident,
        }
        for kpi in HOVER_KPIS:
            row[f"{kpi}_before"] = r.get(f"{kpi}_before")
            row[f"{kpi}_after"] = r.get(f"{kpi}_after")
        rows.append(row)
    return pd.DataFrame(rows).set_index("cell_id")


def _build_metrics(
    results: dict[str, dict[str, Any]],
    report_df: pd.DataFrame,
    incident_cell_ids: list[str],
) -> dict[str, float]:
    policy = results["policy"]
    metrics: dict[str, float] = {}
    pol_demo = policy.get("score_delta_demo")
    metrics["demo_delta"] = pol_demo
    if "noop" in results and pol_demo is not None:
        noop_demo = results["noop"].get("score_delta_demo")
        if noop_demo is not None:
            metrics["demo_gain_vs_noop"] = pol_demo - noop_demo
    if "random" in results and pol_demo is not None:
        rnd_demo = results["random"].get("score_delta_demo")
        if rnd_demo is not None:
            metrics["demo_gain_vs_random"] = pol_demo - rnd_demo
    if incident_cell_ids:
        metrics["zone_delta"] = policy.get("score_delta_zone")
        if policy.get("coverage_delta_zone") is not None:
            metrics["coverage_delta_zone"] = policy.get("coverage_delta_zone")
            if "noop" in results:
                noop_cov = results["noop"].get("coverage_delta_zone")
                if noop_cov is not None:
                    metrics["coverage_gain_vs_noop"] = (
                        policy["coverage_delta_zone"] - noop_cov
                    )

    power_delta = report_df["power_delta_dbm"]
    power_before_sum = float(report_df["power_before_dbm"].sum())
    metrics["sum_power_delta_dbm"] = float(power_delta.sum())
    metrics["mean_power_delta_dbm"] = float(power_delta.mean())
    metrics["power_reduction_pct"] = (
        100.0 * float(power_delta.sum()) / power_before_sum if power_before_sum else 0.0
    )
    metrics["cells_tilt_changed"] = int((report_df["tilt_delta"] != 0).sum())
    metrics["cells_power_changed"] = int((report_df["power_delta_dbm"] != 0).sum())
    return metrics


def _assemble_run_output(
    env: LTESONEnvironment,
    *,
    results: dict[str, dict[str, Any]],
    site_of: dict[str, str],
    incident_cell_ids: list[str],
    zone_cell_ids: list[str],
    scenario_id: str | None,
    is_energy: bool,
    max_steps: int,
    model_label: str,
    seed: int,
    step_history: list[dict[str, Any]] | None,
    view_step: int | None = None,
) -> RunOutput:
    policy = results["policy"]
    report_df = demo_cells_report(env, policy)
    cell_delta = _cell_score_delta(env, policy)
    info_df = _build_info_df(report_df, cell_delta, site_of, incident_cell_ids)
    metrics = _build_metrics(results, report_df, incident_cell_ids)
    return RunOutput(
        results=results,
        report_df=report_df,
        info_df=info_df,
        cell_delta=cell_delta,
        metrics=metrics,
        incident_cell_ids=incident_cell_ids,
        zone_cell_ids=zone_cell_ids,
        scenario_id=scenario_id,
        is_energy=is_energy,
        max_steps=max_steps,
        step_history=step_history,
        step_views=None,
        model_label=model_label,
        seed=seed,
        view_step=view_step,
    )


def _build_step_views(
    env: LTESONEnvironment,
    policy: dict[str, Any],
    step_history: list[dict[str, Any]],
    results: dict[str, dict[str, Any]],
    site_of: dict[str, str],
    incident_cell_ids: list[str],
    zone_cell_ids: list[str],
    scenario_id: str | None,
    is_energy: bool,
    max_steps: int,
    model_label: str,
    seed: int,
) -> list[RunOutput]:
    pm0 = policy["pm_before_first"]
    tilt0 = policy["tilt_before"]
    power0 = policy["power_before"]
    views: list[RunOutput] = []

    for snap in step_history:
        policy_step = policy_snapshot_result(
            env,
            pm_before_first=pm0,
            pm_after=snap["pm"],
            tilt_before=tilt0,
            tilt_after=snap["tilt"],
            power_before=power0,
            power_after=snap["power"],
            incident_cell_ids=incident_cell_ids or None,
            steps=int(snap["step"]),
            total_reward=snap.get("total_reward"),
        )
        results_step = {**results, "policy": policy_step}
        views.append(
            _assemble_run_output(
                env,
                results=results_step,
                site_of=site_of,
                incident_cell_ids=incident_cell_ids,
                zone_cell_ids=zone_cell_ids,
                scenario_id=scenario_id,
                is_energy=is_energy,
                max_steps=max_steps,
                model_label=model_label,
                seed=seed,
                step_history=step_history,
                view_step=int(snap["step"]),
            )
        )
    return views


def preview_zone_cell_ids(incident_cell_ids: list[str]) -> list[str]:
    """Zone cell ids for map preview (no episode run)."""
    if not incident_cell_ids:
        return []
    env = get_env(incident_channels=False)
    return _incident_zone_cells(env, incident_cell_ids)


def run_demo(
    *,
    model_path: Path | str,
    inject_scenario: dict,
    incident_cell_ids: list[str],
    scenario_id: str | None,
    site_of: dict[str, str],
    seed: int = DEFAULT_SEED,
    baselines: tuple[str, ...] = ("noop", "random"),
    is_energy: bool = False,
    max_steps: int = 1,
    model_label: str = "",
) -> RunOutput:
    env = get_env(
        device="cpu",
        incident_channels=model_needs_channels(model_path),
        action_config=model_action_config(model_path),
    )
    env.max_steps = max(1, int(max_steps))
    model = get_model(str(model_path), env)

    step_history: list[dict[str, Any]] | None = [] if max_steps > 1 else None

    _apply_scenario_state(env, inject_scenario, incident_cell_ids, scenario_id)
    policy = run_episode(
        env,
        model,
        seed=seed,
        max_steps=max_steps,
        deterministic=True,
        scenario_id=scenario_id,
        incident_cell_ids=incident_cell_ids,
        use_action_mask=False,
        step_history=step_history,
    )

    results: dict[str, dict[str, Any]] = {"policy": policy}
    if "noop" in baselines:
        _apply_scenario_state(env, inject_scenario, incident_cell_ids, scenario_id)
        results["noop"] = run_episode(
            env, None, seed=seed, max_steps=1, noop_action=True,
            scenario_id=scenario_id, incident_cell_ids=incident_cell_ids,
        )
    if "random" in baselines:
        _apply_scenario_state(env, inject_scenario, incident_cell_ids, scenario_id)
        results["random"] = run_episode(
            env, None, seed=seed, max_steps=1, random_action=True,
            scenario_id=scenario_id, incident_cell_ids=incident_cell_ids,
        )

    zone_cell_ids = _incident_zone_cells(env, incident_cell_ids)
    step_views = (
        _build_step_views(
            env,
            policy,
            step_history or [],
            results,
            site_of,
            incident_cell_ids,
            zone_cell_ids,
            scenario_id,
            is_energy,
            max_steps,
            model_label,
            seed,
        )
        if step_history
        else None
    )

    final_step = max_steps if step_views else None
    out = _assemble_run_output(
        env,
        results=results,
        site_of=site_of,
        incident_cell_ids=incident_cell_ids,
        zone_cell_ids=zone_cell_ids,
        scenario_id=scenario_id,
        is_energy=is_energy,
        max_steps=max_steps,
        model_label=model_label,
        seed=seed,
        step_history=step_history if step_history else None,
        view_step=final_step,
    )
    out.step_views = step_views
    return out
