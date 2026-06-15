"""Train PPO agent on LTESONEnvironment."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from src.data.constants import PROCESSED_DIR, RUNS_DIR
from src.env.lteson_env import LTESONEnvironment
from src.eval.scenarios import SCENARIOS
from src.training.callbacks import ProgressStopCallback, TqdmProgressCallback
from src.training.train_meta import write_train_meta


def _make_train_env_kwargs(
    *,
    processed_dir: Path,
    surrogate_path: Path,
    reward_mode: str,
    scenario_pool: list[str] | None,
    scenario_prob: float,
    action_cost: float,
    action_magnitude_tilt: float,
    action_magnitude_power: float,
    boundary_penalty: float,
    action_config: str,
    max_steps: int,
    incident_channels: bool,
    device: str,
) -> dict:
    return dict(
        processed_dir=processed_dir,
        surrogate_path=surrogate_path,
        split="train",
        reward_mode=reward_mode,
        scenario_pool=scenario_pool,
        scenario_prob=scenario_prob,
        action_cost=action_cost,
        action_magnitude_tilt=action_magnitude_tilt,
        action_magnitude_power=action_magnitude_power,
        boundary_penalty=boundary_penalty,
        action_config=action_config,
        max_steps=max_steps,
        incident_channels=incident_channels,
        device=device,
    )


def train_ppo(
    processed_dir: Path,
    surrogate_path: Path,
    output_dir: Path,
    timesteps: int = 300_000,
    n_envs: int = 2,
    reward_mode: str = "global",
    scenario_prob: float = 0.0,
    scenario_ids: list[str] | None = None,
    action_cost: float = 0.0,
    action_magnitude_tilt: float = 0.0,
    action_magnitude_power: float = 0.0,
    boundary_penalty: float = 0.0,
    action_config: str = "v4",
    max_steps: int = 5,
    incident_channels: bool = False,
    ent_coef: float = 0.01,
    learning_rate: float = 3e-4,
    gamma: float = 0.99,
    n_steps: int = 512,
    device: str = "cpu",
    progress_path: Path | None = None,
    stop_flag_path: Path | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / "tb"
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    pool = scenario_ids if scenario_prob > 0 else None
    if pool:
        unknown = [s for s in pool if s not in SCENARIOS]
        if unknown:
            raise KeyError(f"Unknown scenarios: {unknown}. Available: {list(SCENARIOS.keys())}")

    env_kw = _make_train_env_kwargs(
        processed_dir=processed_dir,
        surrogate_path=surrogate_path,
        reward_mode=reward_mode,
        scenario_pool=pool,
        scenario_prob=scenario_prob,
        action_cost=action_cost,
        action_magnitude_tilt=action_magnitude_tilt,
        action_magnitude_power=action_magnitude_power,
        boundary_penalty=boundary_penalty,
        action_config=action_config,
        max_steps=max_steps,
        incident_channels=incident_channels,
        device=device,
    )

    def make_env():
        return Monitor(LTESONEnvironment(**env_kw))

    vec_env = make_vec_env(make_env, n_envs=n_envs)

    eval_env = Monitor(
        LTESONEnvironment(
            **{**env_kw, "split": "val"},
        )
    )

    checkpoint_cb = CheckpointCallback(
        save_freq=max(10_000 // n_envs, 1),
        save_path=str(ckpt_dir),
        name_prefix="ppo_son",
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(output_dir / "best"),
        log_path=str(output_dir / "eval"),
        eval_freq=max(20_000 // n_envs, 1),
        n_eval_episodes=5,
        deterministic=True,
    )

    use_terminal_bar = progress_path is None

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=0 if use_terminal_bar else 1,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=128,
        n_epochs=10,
        gamma=gamma,
        ent_coef=ent_coef,
        tensorboard_log=str(log_dir),
        device=device,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
    )

    print(
        f"Starting PPO training for {timesteps} timesteps -> {output_dir}\n"
        f"  reward_mode={reward_mode} scenario_prob={scenario_prob} "
        f"scenarios={pool}\n"
        f"  incident_channels={incident_channels} action_cost={action_cost} "
        f"action_config={action_config} max_steps={max_steps}\n"
        f"  mag_tilt={action_magnitude_tilt} mag_power={action_magnitude_power} "
        f"boundary_pen={boundary_penalty} gamma={gamma} n_steps={n_steps} "
        f"ent_coef={ent_coef} lr={learning_rate}"
    )
    if use_terminal_bar:
        print("  Progress: tqdm bar (оновлення після кожного rollout)")
    callbacks: list = [checkpoint_cb, eval_cb]
    stopped_early = False
    if use_terminal_bar:
        callbacks.append(
            TqdmProgressCallback(timesteps, desc=output_dir.name or "PPO train")
        )
    if progress_path is not None and stop_flag_path is not None:
        callbacks.append(
            ProgressStopCallback(progress_path, stop_flag_path, timesteps)
        )

    model.learn(
        total_timesteps=timesteps,
        callback=callbacks,
        progress_bar=False,
    )
    stopped_early = stop_flag_path is not None and stop_flag_path.exists()

    final_path = output_dir / "ppo_son_final.zip"
    model.save(str(final_path))
    write_train_meta(
        output_dir,
        action_config=action_config,
        max_steps=max_steps,
        reward_mode=reward_mode,
        incident_channels=incident_channels,
        action_cost=action_cost,
        action_magnitude_tilt=action_magnitude_tilt,
        action_magnitude_power=action_magnitude_power,
        boundary_penalty=boundary_penalty,
        gamma=gamma,
        timesteps=int(model.num_timesteps),
    )
    print(f"Saved final model -> {final_path}")

    if progress_path is not None:
        status = "stopped" if stopped_early else "done"
        msg = "Зупинено — збережено останній checkpoint" if stopped_early else "Навчання завершено"
        progress_path.write_text(
            json.dumps(
                {
                    "status": status,
                    "timesteps_total": timesteps,
                    "timesteps_done": int(model.num_timesteps),
                    "percent": round(100.0 * min(model.num_timesteps, timesteps) / timesteps, 2),
                    "message": msg,
                    "model_path": str(final_path),
                    "updated_at": time.time(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    vec_env.close()
    eval_env.close()
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR)
    parser.add_argument(
        "--surrogate",
        type=Path,
        default=RUNS_DIR / "surrogate" / "kpi_surrogate.pt",
    )
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "ppo")
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--n-envs", type=int, default=2)
    parser.add_argument(
        "--reward-mode", type=str, default="global", choices=["global", "demo", "zone"]
    )
    parser.add_argument("--scenario-prob", type=float, default=0.0)
    parser.add_argument(
        "--scenarios",
        type=str,
        default="",
        help="Comma-separated scenario ids to mix in (default: all when prob>0)",
    )
    parser.add_argument("--action-cost", type=float, default=0.0)
    parser.add_argument("--action-magnitude-tilt", type=float, default=0.0)
    parser.add_argument("--action-magnitude-power", type=float, default=0.0)
    parser.add_argument("--boundary-penalty", type=float, default=0.0)
    parser.add_argument(
        "--action-config",
        type=str,
        default="v4",
        choices=["v4"],
        help="Action discretization profile (±5° tilt / ±1 dBm)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=5,
        help="Episode length during training",
    )
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--n-steps", type=int, default=512, help="PPO rollout length per env")
    parser.add_argument(
        "--incident-channels",
        action="store_true",
        help="Append per-cell incident-awareness channels to the observation",
    )
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    if not args.surrogate.exists():
        raise FileNotFoundError(
            f"Surrogate not found: {args.surrogate}. Run train_surrogate.py first."
        )

    scenario_ids = (
        [s.strip() for s in args.scenarios.split(",") if s.strip()]
        if args.scenarios
        else list(SCENARIOS.keys())
    )

    train_ppo(
        args.processed,
        args.surrogate,
        args.output,
        timesteps=args.timesteps,
        n_envs=args.n_envs,
        reward_mode=args.reward_mode,
        scenario_prob=args.scenario_prob,
        scenario_ids=scenario_ids,
        action_cost=args.action_cost,
        action_magnitude_tilt=args.action_magnitude_tilt,
        action_magnitude_power=args.action_magnitude_power,
        boundary_penalty=args.boundary_penalty,
        action_config=args.action_config,
        max_steps=args.max_steps,
        incident_channels=args.incident_channels,
        ent_coef=args.ent_coef,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        n_steps=args.n_steps,
        device=args.device,
    )


if __name__ == "__main__":
    main()
