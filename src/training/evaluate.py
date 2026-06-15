"""Batch evaluation of trained PPO policy on historical PM snapshots."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data.constants import PROCESSED_DIR, RUNS_DIR
from src.env.lteson_env import LTESONEnvironment
from src.eval.common import default_model_path, load_policy, run_episode, save_json
from src.models.physics import USE_TUNED_PHYSICS


def _row_from_episode(ep: dict, mode: str, episode: int, seed: int) -> dict:
    return {
        "episode": episode,
        "seed": seed,
        "seq": ep["seq"],
        "mode": mode,
        "steps": ep["steps"],
        "total_reward": ep["total_reward"],
        "score_delta_step": ep.get("score_delta"),
        "score_delta_global": ep.get("score_delta_global"),
        "score_delta_demo": ep.get("score_delta_demo"),
        "score_before_demo": ep.get("score_before_demo"),
        "score_after_demo": ep.get("score_after_demo"),
    }


def evaluate_batch(
    model_path: Path,
    output_dir: Path,
    split: str = "val",
    n_episodes: int = 50,
    max_steps: int = 5,
    seed_start: int = 0,
    device: str = "cpu",
    include_noop_baseline: bool = True,
    eval_profile: str = "db",
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    env = LTESONEnvironment(split=split, max_steps=max_steps, device=device)
    model = load_policy(model_path, env, device=device)

    rows = []
    for i in range(n_episodes):
        seed = seed_start + i
        pol = run_episode(env, model, seed=seed, max_steps=max_steps, deterministic=True)
        rows.append(_row_from_episode(pol, "policy", i, seed))

        if include_noop_baseline:
            noop = run_episode(
                env, None, seed=seed, max_steps=max_steps, noop_action=True
            )
            rows.append(_row_from_episode(noop, "noop", i, seed))

    df = pd.DataFrame(rows)
    csv_path = output_dir / f"batch_{split}.csv"
    df.to_csv(csv_path, index=False)

    def agg(mode: str, col: str) -> dict:
        sub = df[df["mode"] == mode]
        if col not in sub.columns or sub[col].isna().all():
            return {}
        return {
            "mean": float(sub[col].mean()),
            "std": float(sub[col].std()),
            "pct_improved": float((sub[col] > 0).mean() * 100),
        }

    summary = {
        "eval_profile": eval_profile,
        "physics_tuned": USE_TUNED_PHYSICS,
        "model_path": str(model_path),
        "split": split,
        "max_steps": max_steps,
        "n_episodes": n_episodes,
        "policy": {
            "n_episodes": int((df["mode"] == "policy").sum()),
            "mean_total_reward": float(df[df["mode"] == "policy"]["total_reward"].mean()),
            "score_delta_step": agg("policy", "score_delta_step"),
            "score_delta_global": agg("policy", "score_delta_global"),
            "score_delta_demo": agg("policy", "score_delta_demo"),
        },
    }
    if include_noop_baseline:
        summary["noop_baseline"] = {
            "n_episodes": int((df["mode"] == "noop").sum()),
            "mean_total_reward": float(df[df["mode"] == "noop"]["total_reward"].mean()),
            "score_delta_step": agg("noop", "score_delta_step"),
            "score_delta_global": agg("noop", "score_delta_global"),
            "score_delta_demo": agg("noop", "score_delta_demo"),
        }
        summary["policy_vs_noop_reward_gain"] = float(
            summary["policy"]["mean_total_reward"]
            - summary["noop_baseline"]["mean_total_reward"]
        )

    summary_path = output_dir / f"batch_{split}_summary.json"
    save_json(summary_path, summary)

    print(f"Saved episodes -> {csv_path}")
    print(f"Saved summary -> {summary_path}")
    print("Policy score_delta_demo:", summary["policy"].get("score_delta_demo"))
    print("Policy score_delta_global:", summary["policy"].get("score_delta_global"))
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-evaluate PPO policy")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "eval" / "batch")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test", "all"])
    parser.add_argument("--n-episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--no-noop", action="store_true", help="Skip noop baseline")
    parser.add_argument("--eval-profile", type=str, default="db")
    args = parser.parse_args()

    model_path = args.model or default_model_path()
    evaluate_batch(
        model_path=model_path,
        output_dir=args.output,
        split=args.split,
        n_episodes=args.n_episodes,
        max_steps=args.max_steps,
        seed_start=args.seed_start,
        device=args.device,
        include_noop_baseline=not args.no_noop,
        eval_profile=args.eval_profile,
    )


if __name__ == "__main__":
    main()
