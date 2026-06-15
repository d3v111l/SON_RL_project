"""Compare baseline eval summaries vs D+B tuned run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.constants import RUNS_DIR


def _load(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _fmt_delta(block: dict | None, key: str = "mean") -> str:
    if not block:
        return "n/a"
    if isinstance(block, dict) and key in block:
        return f"{block[key]:.6f} (improved {block.get('pct_improved', 0):.1f}%)"
    return str(block)


def compare(
    baseline_batch: Path,
    new_batch: Path,
    baseline_scenarios: Path,
    new_scenarios: Path,
) -> None:
    b_batch = _load(baseline_batch)
    n_batch = _load(new_batch)
    b_scen = _load(baseline_scenarios)
    n_scen = _load(new_scenarios)

    print("=" * 60)
    print("BATCH VAL COMPARISON")
    print("=" * 60)
    if b_batch and n_batch:
        print("Baseline policy mean_score_delta (step):", b_batch["policy"].get("mean_score_delta"))
        print("New      policy score_delta_demo:", _fmt_delta(n_batch["policy"].get("score_delta_demo")))
        print("New      policy score_delta_global:", _fmt_delta(n_batch["policy"].get("score_delta_global")))
        print("Baseline reward:", b_batch["policy"].get("mean_total_reward"))
        print("New      reward:", n_batch["policy"].get("mean_total_reward"))
    else:
        print("Missing batch summary files.")

    print()
    print("=" * 60)
    print("SCENARIOS COMPARISON (policy rows)")
    print("=" * 60)
    if b_scen and n_scen:
        b_rows = {r["scenario_id"]: r for r in b_scen.get("rows", []) if r.get("mode") == "policy"}
        n_rows = {r["scenario_id"]: r for r in n_scen.get("rows", []) if r.get("mode") == "policy"}
        for sid in sorted(set(b_rows) | set(n_rows)):
            b = b_rows.get(sid, {})
            n = n_rows.get(sid, {})
            print(f"\n{sid}:")
            print(f"  step_delta:  {b.get('score_delta', 'n/a')} -> {n.get('score_delta_step', n.get('score_delta', 'n/a'))}")
            print(f"  demo_delta:  n/a -> {n.get('score_delta_demo', 'n/a')}")
            print(f"  zone_delta:  n/a -> {n.get('score_delta_zone', 'n/a')}")
            print(f"  reward:      {b.get('total_reward', 'n/a')} -> {n.get('total_reward', 'n/a')}")
    else:
        print("Missing scenario summary files.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline-batch",
        type=Path,
        default=RUNS_DIR / "eval" / "batch" / "batch_val_summary.json",
    )
    parser.add_argument(
        "--new-batch",
        type=Path,
        default=RUNS_DIR / "eval" / "batch" / "batch_val_summary.json",
    )
    parser.add_argument(
        "--baseline-scenarios",
        type=Path,
        default=RUNS_DIR / "eval" / "baseline_snapshot.json",
    )
    parser.add_argument(
        "--new-scenarios",
        type=Path,
        default=RUNS_DIR / "eval" / "scenarios" / "scenarios_summary.json",
    )
    args = parser.parse_args()
    compare(
        args.baseline_batch,
        args.new_batch,
        args.baseline_scenarios,
        args.new_scenarios,
    )


if __name__ == "__main__":
    main()
