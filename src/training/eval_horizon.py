"""Evaluate policy on multi-step rollouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.env.lteson_env import LTESONEnvironment
from src.eval.common import load_policy, policy_snapshot_result, run_episode
from src.eval.scenarios import SCENARIOS, scenario_inject_dict
from src.training.train_meta import read_train_meta


def _scenario_row(
    env: LTESONEnvironment,
    pol: dict[str, Any],
    step_history: list[dict[str, Any]] | None,
    sid: str,
) -> dict[str, Any]:
    tilt_b, tilt_a = pol["tilt_before"], pol["tilt_after"]
    demo_idx = env.actionable_indices
    tilt_moves = [abs(float(tilt_a[i] - tilt_b[i])) for i in demo_idx]
    power_moves = [
        abs(float(pol["power_after"][i] - pol["power_before"][i])) for i in demo_idx
    ]
    n_tilt_changed = sum(1 for m in tilt_moves if m > 0)
    n_power_changed = sum(1 for m in power_moves if m > 0)

    trajectory: list[dict[str, Any]] = []
    pm0 = pol.get("pm_before_first")
    tilt0, power0 = pol["tilt_before"], pol["power_before"]
    if step_history and pm0 is not None:
        for snap in step_history:
            snap_pol = policy_snapshot_result(
                env,
                pm_before_first=pm0,
                pm_after=snap["pm"],
                tilt_before=tilt0,
                tilt_after=snap["tilt"],
                power_before=power0,
                power_after=snap["power"],
                incident_cell_ids=env._incident_cell_ids or None,
                steps=int(snap["step"]),
                total_reward=snap.get("total_reward"),
            )
            trajectory.append({
                "step": int(snap["step"]),
                "demo_delta": snap_pol.get("score_delta_demo"),
                "zone_delta": snap_pol.get("score_delta_zone"),
                "coverage_delta_zone": snap_pol.get("coverage_delta_zone"),
                "total_reward": snap.get("total_reward"),
            })

    return {
        "scenario": sid,
        "steps": pol["steps"],
        "demo_delta": pol.get("score_delta_demo"),
        "zone_delta": pol.get("score_delta_zone"),
        "coverage_delta_zone": pol.get("coverage_delta_zone"),
        "max_tilt_move_deg": float(max(tilt_moves) if tilt_moves else 0.0),
        "mean_tilt_move_deg": float(sum(tilt_moves) / len(tilt_moves) if tilt_moves else 0.0),
        "max_power_move_dbm": float(max(power_moves) if power_moves else 0.0),
        "min_tilt_after": float(min(tilt_a[i] for i in demo_idx)),
        "max_tilt_after": float(max(tilt_a[i] for i in demo_idx)),
        "cells_tilt_changed": n_tilt_changed,
        "cells_power_changed": n_power_changed,
        "total_reward": pol.get("total_reward"),
        "trajectory": trajectory,
    }


def eval_horizon(
    model_path: Path,
    *,
    max_steps: int = 50,
    seed: int = 42,
    scenarios: list[str] | None = None,
    device: str = "cpu",
    label: str = "",
) -> dict:
    meta = read_train_meta(model_path)
    action_config = meta.get("action_config", "v4")
    incident_channels = bool(meta.get("incident_channels", False))

    env = LTESONEnvironment(
        split="val",
        max_steps=max_steps,
        incident_channels=incident_channels,
        action_config=action_config,
        device=device,
    )
    model = load_policy(model_path, env, device=device)
    scenario_ids = scenarios or ["blackout", "overload", "interference"]
    rows = []

    for sid in scenario_ids:
        sc = SCENARIOS[sid]
        inject = scenario_inject_dict(sc)
        inc = list(sc.get("incident_cells", []))
        env.inject_scenario = inject
        env._incident_cell_ids = inc
        env._active_scenario_id = sid

        step_history: list[dict[str, Any]] = []
        pol = run_episode(
            env,
            model,
            seed=seed,
            max_steps=max_steps,
            deterministic=True,
            incident_cell_ids=inc,
            scenario_id=sid,
            step_history=step_history,
        )
        rows.append(_scenario_row(env, pol, step_history, sid))

    return {
        "label": label or model_path.parent.name,
        "model": str(model_path),
        "action_config": action_config,
        "max_steps": max_steps,
        "seed": seed,
        "scenarios": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-step horizon eval")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--label", type=str, default="")
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenarios", type=str, default="blackout,overload,interference")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    ids = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    report = eval_horizon(
        args.model,
        max_steps=args.max_steps,
        seed=args.seed,
        scenarios=ids,
        device=args.device,
        label=args.label or args.model.parent.name,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
