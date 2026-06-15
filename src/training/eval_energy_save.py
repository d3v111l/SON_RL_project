"""Energy-save scenario: policy vs noop vs random (no mask, no retrain)."""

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
from src.eval.scenarios import get_scenario, scenario_inject_dict
from src.models.physics import USE_TUNED_PHYSICS

SCENARIO_ID = "energy_save"


def _run_mode(
    mode: str,
    model_path: Path,
    split: str,
    seed: int,
    max_steps: int,
    device: str,
) -> tuple[dict, pd.DataFrame]:
    scenario = get_scenario(SCENARIO_ID)
    inject = scenario_inject_dict(scenario)
    env = LTESONEnvironment(
        split=split,
        max_steps=max_steps,
        inject_scenario=inject,
        device=device,
    )
    model = load_policy(model_path, env, device=device) if mode == "policy" else None
    ep = run_episode(
        env,
        model,
        seed=seed,
        max_steps=max_steps,
        noop_action=(mode == "noop"),
        random_action=(mode == "random"),
        deterministic=True,
        use_action_mask=False,
    )
    report = demo_cells_report(env, ep)
    power_before = report["power_before_dbm"].sum()
    power_after = report["power_after_dbm"].sum()
    row = {
        "mode": mode,
        "seed": seed,
        "seq": ep["seq"],
        "score_delta_demo": ep.get("score_delta_demo"),
        "score_before_demo": ep.get("score_before_demo"),
        "score_after_demo": ep.get("score_after_demo"),
        "total_reward": ep["total_reward"],
        "mean_power_delta_dbm": float(report["power_delta_dbm"].mean()),
        "sum_power_delta_dbm": float(report["power_delta_dbm"].sum()),
        "total_power_before_dbm": float(power_before),
        "total_power_after_dbm": float(power_after),
        "power_reduction_pct": float((power_after - power_before) / power_before * 100)
        if power_before > 0
        else 0.0,
        "cells_power_down": int((report["power_delta_dbm"] < -1e-6).sum()),
        "cells_power_up": int((report["power_delta_dbm"] > 1e-6).sum()),
        "cells_tilt_changed": int((report["tilt_delta"].abs() > 1e-6).sum()),
        "mean_tilt_delta": float(report["tilt_delta"].mean()),
    }
    return row, report


def _summarize(df: pd.DataFrame, mode: str) -> dict:
    sub = df[df["mode"] == mode]
    demo = sub["score_delta_demo"]
    return {
        "n_runs": int(len(sub)),
        "score_delta_demo_mean": float(demo.mean()),
        "score_delta_demo_std": float(demo.std()),
        "pct_demo_improved": float((demo > 0).mean() * 100),
        "mean_power_delta_dbm": float(sub["mean_power_delta_dbm"].mean()),
        "sum_power_delta_dbm_mean": float(sub["sum_power_delta_dbm"].mean()),
        "power_reduction_pct_mean": float(sub["power_reduction_pct"].mean()),
        "cells_power_down_mean": float(sub["cells_power_down"].mean()),
        "cells_tilt_changed_mean": float(sub["cells_tilt_changed"].mean()),
        "mean_tilt_delta": float(sub["mean_tilt_delta"].mean()),
        "total_reward_mean": float(sub["total_reward"].mean()),
    }


def evaluate(
    model_path: Path,
    output_dir: Path,
    split: str = "val",
    n_seeds: int = 30,
    seed_start: int = 0,
    max_steps: int = 1,
    device: str = "cpu",
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in range(seed_start, seed_start + n_seeds):
        for mode in ("policy", "noop", "random"):
            row, _ = _run_mode(mode, model_path, split, seed, max_steps, device)
            rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = output_dir / "energy_save_compare.csv"
    df.to_csv(csv_path, index=False)

    _, policy_report = _run_mode("policy", model_path, split, 42, max_steps, device)
    policy_report.to_csv(output_dir / "before_after_policy_seed42.csv", index=False)

    summary = {
        "scenario": SCENARIO_ID,
        "use_action_mask": False,
        "physics_tuned": USE_TUNED_PHYSICS,
        "model_path": str(model_path),
        "split": split,
        "n_seeds": n_seeds,
        "max_steps": max_steps,
        "policy": _summarize(df, "policy"),
        "noop": _summarize(df, "noop"),
        "random": _summarize(df, "random"),
        "policy_vs_noop": {
            "demo_gain": float(
                df[df["mode"] == "policy"]["score_delta_demo"].mean()
                - df[df["mode"] == "noop"]["score_delta_demo"].mean()
            ),
            "power_saved_dbm_mean": float(
                df[df["mode"] == "policy"]["mean_power_delta_dbm"].mean()
                - df[df["mode"] == "noop"]["mean_power_delta_dbm"].mean()
            ),
        },
        "policy_vs_random": {
            "demo_gain": float(
                df[df["mode"] == "policy"]["score_delta_demo"].mean()
                - df[df["mode"] == "random"]["score_delta_demo"].mean()
            ),
            "power_saved_dbm_mean": float(
                df[df["mode"] == "policy"]["mean_power_delta_dbm"].mean()
                - df[df["mode"] == "random"]["mean_power_delta_dbm"].mean()
            ),
        },
    }
    save_json(output_dir / "energy_save_summary.json", summary)

    print("=== energy_save (no mask, no retrain) ===")
    for mode in ("policy", "noop", "random"):
        s = summary[mode]
        print(
            f"  [{mode}] demo_delta={s['score_delta_demo_mean']:+.4f}  "
            f"power_delta/cell={s['mean_power_delta_dbm']:+.2f} dBm  "
            f"cells_power_down={s['cells_power_down_mean']:.0f}/23  "
            f"pct_improved={s['pct_demo_improved']:.0f}%"
        )
    print(f"  policy vs noop  demo gain: {summary['policy_vs_noop']['demo_gain']:+.4f}")
    print(f"  policy vs random demo gain: {summary['policy_vs_random']['demo_gain']:+.4f}")
    print(f"Saved -> {output_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate energy_save: policy vs noop vs random")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "eval" / "energy_save")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test", "all"])
    parser.add_argument("--n-seeds", type=int, default=30)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    evaluate(
        model_path=args.model or default_model_path(),
        output_dir=args.output,
        split=args.split,
        n_seeds=args.n_seeds,
        seed_start=args.seed_start,
        max_steps=args.max_steps,
        device=args.device,
    )


if __name__ == "__main__":
    main()
