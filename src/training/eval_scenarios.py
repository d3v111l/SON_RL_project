"""Evaluate PPO policy on predefined incident scenarios (demo cluster)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data.constants import RUNS_DIR
from src.env.lteson_env import LTESONEnvironment
from src.eval.common import (
    default_model_path,
    demo_cells_report,
    load_policy,
    run_episode,
    save_json,
)
from src.eval.scenarios import SCENARIOS, get_scenario, scenario_inject_dict
from src.models.physics import USE_TUNED_PHYSICS


def evaluate_scenarios(
    model_path: Path,
    output_dir: Path,
    scenario_ids: list[str] | None = None,
    split: str = "val",
    seed: int = 42,
    max_steps: int = 1,
    device: str = "cpu",
    include_noop: bool = True,
    use_action_mask: bool = True,
    incident_channels: bool = False,
    eval_profile: str = "db",
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    ids = scenario_ids or list(SCENARIOS.keys())

    summary_rows = []
    for sid in ids:
        scenario = get_scenario(sid)
        inject = scenario_inject_dict(scenario)
        incident = scenario.get("incident_cells", [])

        env = LTESONEnvironment(
            split=split,
            max_steps=max_steps,
            inject_scenario=inject,
            incident_channels=incident_channels,
            device=device,
        )
        model = load_policy(model_path, env, device=device)

        pol = run_episode(
            env,
            model,
            seed=seed,
            max_steps=max_steps,
            deterministic=True,
            scenario_id=sid,
            incident_cell_ids=incident,
            use_action_mask=use_action_mask,
        )
        report = demo_cells_report(env, pol)
        report["scenario_id"] = sid
        report["mode"] = "policy"

        scen_dir = output_dir / sid
        scen_dir.mkdir(parents=True, exist_ok=True)
        report.to_csv(scen_dir / "before_after_policy.csv", index=False)

        row = {
            "scenario_id": sid,
            "title_uk": scenario.get("title_uk"),
            "mode": "policy",
            "seed": seed,
            "seq": pol["seq"],
            "total_reward": pol["total_reward"],
            "score_delta_step": pol.get("score_delta"),
            "score_delta_global": pol.get("score_delta_global"),
            "score_delta_demo": pol.get("score_delta_demo"),
            "score_delta_zone": pol.get("score_delta_zone"),
            "coverage_delta_zone": pol.get("coverage_delta_zone"),
            "cells_with_tilt_change": int((report["tilt_delta"].abs() > 1e-6).sum()),
            "cells_with_power_change": int((report["power_delta_dbm"].abs() > 1e-6).sum()),
            "mean_tilt_delta": float(report["tilt_delta"].mean()),
            "mean_power_delta_dbm": float(report["power_delta_dbm"].mean()),
        }
        summary_rows.append(row)

        if include_noop:
            env_noop = LTESONEnvironment(
                split=split,
                max_steps=max_steps,
                inject_scenario=inject,
                incident_channels=incident_channels,
                device=device,
            )
            noop = run_episode(
                env_noop, None, seed=seed, max_steps=max_steps, noop_action=True,
                scenario_id=sid, incident_cell_ids=incident,
            )
            noop_report = demo_cells_report(env_noop, noop)
            noop_report.to_csv(scen_dir / "before_after_noop.csv", index=False)
            summary_rows.append(
                {
                    "scenario_id": sid,
                    "mode": "noop",
                    "score_delta_demo": noop.get("score_delta_demo"),
                    "score_delta_zone": noop.get("score_delta_zone"),
                    "coverage_delta_zone": noop.get("coverage_delta_zone"),
                }
            )

        cov = pol.get("coverage_delta_zone")
        print(
            f"[{sid}] reward={pol['total_reward']:.4f} "
            f"demo_delta={pol.get('score_delta_demo', 0):.4f} "
            f"zone_delta={pol.get('score_delta_zone', 0):.4f} "
            f"coverage_delta={cov if cov is not None else 0:.4f} "
            f"step_delta={pol.get('score_delta', 0):.4f}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = output_dir / "scenarios_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    meta = {
        "eval_profile": eval_profile,
        "physics_tuned": USE_TUNED_PHYSICS,
        "use_action_mask": use_action_mask,
        "model_path": str(model_path),
        "split": split,
        "seed": seed,
        "max_steps": max_steps,
        "scenarios": ids,
        "rows": summary_rows,
    }
    save_json(output_dir / "scenarios_summary.json", meta)

    print(f"Saved -> {summary_csv}")
    return summary_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate policy on incident scenarios")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "eval" / "scenarios")
    parser.add_argument("--scenario", type=str, default="all")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test", "all"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--no-noop", action="store_true")
    parser.add_argument("--no-action-mask", action="store_true")
    parser.add_argument(
        "--incident-channels",
        action="store_true",
        help="Use incident-awareness obs channels (must match the model)",
    )
    parser.add_argument("--eval-profile", type=str, default="db")
    args = parser.parse_args()

    model_path = args.model or default_model_path()
    scenario_ids = list(SCENARIOS.keys()) if args.scenario == "all" else [args.scenario]

    evaluate_scenarios(
        model_path=model_path,
        output_dir=args.output,
        scenario_ids=scenario_ids,
        split=args.split,
        seed=args.seed,
        max_steps=args.max_steps,
        device=args.device,
        include_noop=not args.no_noop,
        use_action_mask=not args.no_action_mask,
        incident_channels=args.incident_channels,
        eval_profile=args.eval_profile,
    )


if __name__ == "__main__":
    main()
