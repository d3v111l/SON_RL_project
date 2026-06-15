"""Demo-cluster focused evaluation (23 sectors, incident zones for scenarios)."""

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


def _agg(series: pd.Series) -> dict:
    if series.empty or series.isna().all():
        return {"mean": 0.0, "std": 0.0, "pct_improved": 0.0}
    return {
        "mean": float(series.mean()),
        "std": float(series.std()),
        "pct_improved": float((series > 0).mean() * 100),
    }


def evaluate_demo_batch(
    model_path: Path,
    split: str,
    n_episodes: int,
    max_steps: int,
    device: str,
    incident_channels: bool = False,
) -> pd.DataFrame:
    """Historical snapshots — metrics on demo cluster only (no full-network score)."""
    env = LTESONEnvironment(
        split=split, max_steps=max_steps, incident_channels=incident_channels, device=device
    )
    model = load_policy(model_path, env, device=device)

    rows = []
    for i in range(n_episodes):
        seed = i
        for mode, use_model, noop, random in [
            ("policy", model, False, False),
            ("noop", None, True, False),
            ("random", None, False, True),
        ]:
            ep = run_episode(
                env,
                use_model,
                seed=seed,
                max_steps=max_steps,
                noop_action=noop,
                random_action=random,
                deterministic=True,
            )
            rows.append(
                {
                    "episode": i,
                    "seed": seed,
                    "mode": mode,
                    "seq": ep["seq"],
                    "steps": ep["steps"],
                    "score_before_demo": ep.get("score_before_demo"),
                    "score_after_demo": ep.get("score_after_demo"),
                    "score_delta_demo": ep.get("score_delta_demo"),
                    "total_reward": ep["total_reward"],
                }
            )
    return pd.DataFrame(rows)


def evaluate_demo_scenarios(
    model_path: Path,
    split: str,
    seed: int,
    max_steps: int,
    device: str,
    use_action_mask: bool,
    incident_channels: bool = False,
) -> pd.DataFrame:
    rows = []
    for sid in SCENARIOS:
        scenario = get_scenario(sid)
        inject = scenario_inject_dict(scenario)
        incident = scenario.get("incident_cells", [])

        for mode, use_model, noop, random in [
            ("policy", True, False, False),
            ("noop", False, True, False),
            ("random", False, False, True),
        ]:
            env = LTESONEnvironment(
                split=split,
                max_steps=max_steps,
                inject_scenario=inject,
                incident_channels=incident_channels,
                device=device,
            )
            model = load_policy(model_path, env, device=device) if use_model else None
            ep = run_episode(
                env,
                model,
                seed=seed,
                max_steps=max_steps,
                noop_action=noop,
                random_action=random,
                deterministic=True,
                scenario_id=sid if use_model else None,
                incident_cell_ids=incident,
                use_action_mask=use_action_mask and use_model,
            )
            report = demo_cells_report(env, ep)
            rows.append(
                {
                    "scenario_id": sid,
                    "title_uk": scenario.get("title_uk"),
                    "mode": mode,
                    "seq": ep["seq"],
                    "score_before_demo": ep.get("score_before_demo"),
                    "score_after_demo": ep.get("score_after_demo"),
                    "score_delta_demo": ep.get("score_delta_demo"),
                    "score_before_zone": ep.get("score_before_zone"),
                    "score_after_zone": ep.get("score_after_zone"),
                    "score_delta_zone": ep.get("score_delta_zone"),
                    "coverage_before_zone": ep.get("coverage_before_zone"),
                    "coverage_after_zone": ep.get("coverage_after_zone"),
                    "coverage_delta_zone": ep.get("coverage_delta_zone"),
                    "total_reward": ep["total_reward"],
                    "cells_tilt_changed": int((report["tilt_delta"].abs() > 1e-6).sum()),
                    "cells_power_changed": int((report["power_delta_dbm"].abs() > 1e-6).sum()),
                    "mean_tilt_delta": float(report["tilt_delta"].mean()),
                    "mean_power_delta_dbm": float(report["power_delta_dbm"].mean()),
                }
            )
            if mode == "policy":
                out_dir = Path(RUNS_DIR / "eval" / "demo" / "scenarios" / sid)
                out_dir.mkdir(parents=True, exist_ok=True)
                report.to_csv(out_dir / "before_after_policy.csv", index=False)

    return pd.DataFrame(rows)


def run_eval(
    model_path: Path,
    output_dir: Path,
    split: str = "val",
    n_episodes: int = 50,
    max_steps_batch: int = 1,
    max_steps_scenario: int = 1,
    seed: int = 42,
    device: str = "cpu",
    use_action_mask: bool = True,
    incident_channels: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Demo batch (historical PM, demo cluster only) ===")
    batch_df = evaluate_demo_batch(
        model_path, split, n_episodes, max_steps_batch, device, incident_channels
    )
    batch_path = output_dir / f"demo_batch_{split}.csv"
    batch_df.to_csv(batch_path, index=False)

    pol = batch_df[batch_df["mode"] == "policy"]
    noop = batch_df[batch_df["mode"] == "noop"]
    rnd = batch_df[batch_df["mode"] == "random"]
    batch_summary = {
        "n_episodes": n_episodes,
        "max_steps": max_steps_batch,
        "policy": {"score_delta_demo": _agg(pol["score_delta_demo"])},
        "noop": {"score_delta_demo": _agg(noop["score_delta_demo"])},
        "random": {"score_delta_demo": _agg(rnd["score_delta_demo"])},
        "policy_vs_noop_demo_gain": float(
            pol["score_delta_demo"].mean() - noop["score_delta_demo"].mean()
        ),
        "policy_vs_random_demo_gain": float(
            pol["score_delta_demo"].mean() - rnd["score_delta_demo"].mean()
        ),
    }
    print(f"  policy demo_delta mean: {batch_summary['policy']['score_delta_demo']['mean']:.4f}")
    print(f"  noop   demo_delta mean: {batch_summary['noop']['score_delta_demo']['mean']:.4f}")
    print(f"  random demo_delta mean: {batch_summary['random']['score_delta_demo']['mean']:.4f}")
    print(f"  gain vs noop:   {batch_summary['policy_vs_noop_demo_gain']:.4f}")
    print(f"  gain vs random: {batch_summary['policy_vs_random_demo_gain']:.4f}")

    print("\n=== Demo scenarios (incident zone + demo cluster) ===")
    scen_df = evaluate_demo_scenarios(
        model_path, split, seed, max_steps_scenario, device, use_action_mask,
        incident_channels,
    )
    scen_path = output_dir / "demo_scenarios.csv"
    scen_df.to_csv(scen_path, index=False)

    scen_summary = []
    for sid in SCENARIOS:
        p = scen_df[(scen_df["scenario_id"] == sid) & (scen_df["mode"] == "policy")].iloc[0]
        n = scen_df[(scen_df["scenario_id"] == sid) & (scen_df["mode"] == "noop")].iloc[0]
        r = scen_df[(scen_df["scenario_id"] == sid) & (scen_df["mode"] == "random")].iloc[0]
        row = {
            "scenario_id": sid,
            "policy_demo_delta": float(p["score_delta_demo"]),
            "noop_demo_delta": float(n["score_delta_demo"]),
            "random_demo_delta": float(r["score_delta_demo"]),
            "policy_zone_delta": float(p["score_delta_zone"]) if pd.notna(p["score_delta_zone"]) else None,
            "noop_zone_delta": float(n["score_delta_zone"]) if pd.notna(n["score_delta_zone"]) else None,
            "random_zone_delta": float(r["score_delta_zone"]) if pd.notna(r["score_delta_zone"]) else None,
            "demo_gain_vs_noop": float(p["score_delta_demo"] - n["score_delta_demo"]),
            "demo_gain_vs_random": float(p["score_delta_demo"] - r["score_delta_demo"]),
        }
        if row["policy_zone_delta"] is not None:
            row["zone_gain_vs_noop"] = float(
                row["policy_zone_delta"] - (row["noop_zone_delta"] or 0)
            )
            row["zone_gain_vs_random"] = float(
                row["policy_zone_delta"] - (row["random_zone_delta"] or 0)
            )
        scen_summary.append(row)
        zone_s = f"zone={row['policy_zone_delta']:+.4f}" if row["policy_zone_delta"] is not None else "zone=n/a"
        print(
            f"  [{sid}] demo={row['policy_demo_delta']:+.4f}  {zone_s}  "
            f"vs noop={row['demo_gain_vs_noop']:+.4f}  vs random={row['demo_gain_vs_random']:+.4f}"
        )

    report = {
        "focus": "demo_cluster_and_incident_zone_only",
        "n_demo_cells": 23,
        "physics_tuned": USE_TUNED_PHYSICS,
        "use_action_mask": use_action_mask,
        "model_path": str(model_path),
        "split": split,
        "batch": batch_summary,
        "scenarios": scen_summary,
    }
    save_json(output_dir / "demo_report.json", report)

    print(f"\nSaved -> {output_dir}/")
    print(f"  {batch_path.name}")
    print(f"  {scen_path.name}")
    print(f"  demo_report.json")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate policy on demo cluster (23 cells) and incident zones"
    )
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "eval" / "demo")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test", "all"])
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--max-steps-batch", type=int, default=1)
    parser.add_argument("--max-steps-scenario", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--action-mask", action="store_true", help="Enable eval action mask")
    parser.add_argument(
        "--incident-channels",
        action="store_true",
        help="Use incident-awareness obs channels (must match the model)",
    )
    args = parser.parse_args()

    run_eval(
        model_path=args.model or default_model_path(),
        output_dir=args.output,
        split=args.split,
        n_episodes=args.n_episodes,
        max_steps_batch=args.max_steps_batch,
        max_steps_scenario=args.max_steps_scenario,
        seed=args.seed,
        device=args.device,
        use_action_mask=args.action_mask,
        incident_channels=args.incident_channels,
    )


if __name__ == "__main__":
    main()
