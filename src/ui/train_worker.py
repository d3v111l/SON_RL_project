"""Subprocess entry: train PPO from a JSON config written by the Streamlit UI."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

from src.data.constants import PROCESSED_DIR, RUNS_DIR
from src.training.train_ppo import train_ppo


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python -m src.ui.train_worker <train_config.json>")
        return 2

    config_path = Path(sys.argv[1])
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    run_dir = config_path.parent

    progress_path = run_dir / "progress.json"
    stop_flag_path = run_dir / "stop.flag"
    if stop_flag_path.exists():
        stop_flag_path.unlink()

    surrogate = RUNS_DIR / "surrogate" / "kpi_surrogate.pt"
    if not surrogate.exists():
        progress_path.write_text(
            json.dumps(
                {
                    "status": "failed",
                    "message": f"Surrogate не знайдено: {surrogate}",
                    "percent": 0,
                    "timesteps_done": 0,
                    "timesteps_total": cfg.get("timesteps", 0),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return 1

    try:
        train_ppo(
            processed_dir=PROCESSED_DIR,
            surrogate_path=surrogate,
            output_dir=run_dir,
            timesteps=int(cfg["timesteps"]),
            n_envs=int(cfg["n_envs"]),
            reward_mode=str(cfg["reward_mode"]),
            scenario_prob=float(cfg["scenario_prob"]),
            scenario_ids=list(cfg.get("scenarios") or []),
            action_cost=float(cfg["action_cost"]),
            incident_channels=bool(cfg.get("incident_channels", False)),
            ent_coef=float(cfg.get("ent_coef", 0.01)),
            learning_rate=float(cfg.get("learning_rate", 3e-4)),
            device="cpu",
            progress_path=progress_path,
            stop_flag_path=stop_flag_path,
        )
        return 0
    except Exception as exc:
        traceback.print_exc()
        progress_path.write_text(
            json.dumps(
                {
                    "status": "failed",
                    "message": str(exc),
                    "percent": 0,
                    "timesteps_done": 0,
                    "timesteps_total": cfg.get("timesteps", 0),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
