"""Fine-tune PPO on demo/zone reward with incident scenarios mixed into training."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from src.data.constants import PROCESSED_DIR, RUNS_DIR
from src.env.lteson_env import LTESONEnvironment
from src.eval.scenarios import SCENARIOS
from src.training.callbacks import TqdmProgressCallback
from src.training.train_meta import read_train_meta, write_train_meta


def finetune_ppo(
    base_model: Path,
    output_dir: Path,
    processed_dir: Path,
    surrogate_path: Path,
    timesteps: int = 50_000,
    n_envs: int = 2,
    scenario_prob: float = 0.8,
    learning_rate: float = 1e-4,
    action_cost: float = 0.0,
    action_magnitude_tilt: float = 0.0,
    action_magnitude_power: float = 0.0,
    boundary_penalty: float = 0.0,
    action_config: str = "v4",
    max_steps: int = 5,
    ent_coef: float | None = None,
    clip_range: float = 0.2,
    target_kl: float | None = None,
    incident_channels: bool = False,
    scenario_ids: list[str] | None = None,
    device: str = "cpu",
    tensorboard_log: Path | None = None,
) -> Path:
    if not base_model.exists():
        raise FileNotFoundError(f"Base model not found: {base_model}")

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    scenario_ids = scenario_ids or list(SCENARIOS.keys())
    unknown = [s for s in scenario_ids if s not in SCENARIOS]
    if unknown:
        raise KeyError(f"Unknown scenarios: {unknown}. Available: {list(SCENARIOS.keys())}")

    def make_env():
        return Monitor(
            LTESONEnvironment(
                processed_dir=processed_dir,
                surrogate_path=surrogate_path,
                split="train",
                reward_mode="zone",
                scenario_pool=scenario_ids,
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
        )

    vec_env = make_vec_env(make_env, n_envs=n_envs)
    # custom_objects rebuilds the lr/clip schedules on load. Assigning
    # model.learning_rate after load does NOT update model.lr_schedule, so the
    # optimizer would keep the base lr - this is the correct way to override.
    custom_objects = {
        "learning_rate": learning_rate,
        "lr_schedule": (lambda _progress: learning_rate),
        "clip_range": (lambda _progress: clip_range),
    }
    if ent_coef is not None:
        custom_objects["ent_coef"] = ent_coef
    model = PPO.load(
        str(base_model), env=vec_env, device=device, custom_objects=custom_objects
    )
    if target_kl is not None:
        model.target_kl = target_kl
    if tensorboard_log is not None:
        model.tensorboard_log = str(tensorboard_log)
    model.verbose = 0

    checkpoint_cb = CheckpointCallback(
        save_freq=max(10_000 // n_envs, 1),
        save_path=str(ckpt_dir),
        name_prefix="ppo_finetuned",
    )
    ft_label = output_dir.name or "PPO finetune"
    callbacks: list = [
        checkpoint_cb,
        TqdmProgressCallback(timesteps, desc=ft_label),
    ]

    print(
        f"Fine-tuning from {base_model}\n"
        f"  reward=zone (demo when no incident)\n"
        f"  scenarios={scenario_ids} prob={scenario_prob}\n"
        f"  action_cost={action_cost} action_config={action_config} max_steps={max_steps}\n"
        f"  mag_tilt={action_magnitude_tilt} mag_power={action_magnitude_power} "
        f"boundary_pen={boundary_penalty}\n"
        f"  ent_coef={model.ent_coef} clip_range={clip_range} target_kl={target_kl}\n"
        f"  incident_channels={incident_channels}\n"
        f"  timesteps={timesteps} lr={learning_rate} -> {output_dir}\n"
        f"  Progress: tqdm bar (оновлення після кожного rollout)"
    )
    model.learn(
        total_timesteps=timesteps,
        callback=callbacks,
        progress_bar=False,
        reset_num_timesteps=False,
    )

    final_path = output_dir / "ppo_son_finetuned.zip"
    model.save(str(final_path))
    base_meta = read_train_meta(base_model)
    write_train_meta(
        output_dir,
        action_config=action_config,
        max_steps=max_steps,
        reward_mode="zone",
        incident_channels=incident_channels,
        action_cost=action_cost,
        action_magnitude_tilt=action_magnitude_tilt,
        action_magnitude_power=action_magnitude_power,
        boundary_penalty=boundary_penalty,
        finetuned_from=str(base_model),
        base_timesteps=base_meta.get("timesteps"),
        timesteps=int(model.num_timesteps),
    )
    print(f"Saved fine-tuned model -> {final_path}")
    vec_env.close()
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune PPO for demo/zone KPI")
    parser.add_argument(
        "--base-model",
        type=Path,
        default=RUNS_DIR / "ppo" / "ppo_son_final.zip",
    )
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "ppo" / "finetuned")
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR)
    parser.add_argument(
        "--surrogate",
        type=Path,
        default=RUNS_DIR / "surrogate" / "kpi_surrogate.pt",
    )
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--n-envs", type=int, default=2)
    parser.add_argument("--scenario-prob", type=float, default=0.8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--action-cost", type=float, default=0.0)
    parser.add_argument("--action-magnitude-tilt", type=float, default=0.0)
    parser.add_argument("--action-magnitude-power", type=float, default=0.0)
    parser.add_argument("--boundary-penalty", type=float, default=0.0)
    parser.add_argument("--action-config", type=str, default="v4", choices=["v4"])
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument(
        "--tensorboard-log",
        type=Path,
        default=None,
        help="TensorBoard log dir (for training curves)",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=None,
        help="Override PPO entropy coef (lower = more decisive)",
    )
    parser.add_argument(
        "--clip-range",
        type=float,
        default=0.2,
        help="PPO clip range (lower = more stable fine-tuning)",
    )
    parser.add_argument(
        "--target-kl",
        type=float,
        default=None,
        help="Early-stop a PPO update if approx_kl exceeds this (e.g. 0.03)",
    )
    parser.add_argument(
        "--incident-channels",
        action="store_true",
        help="Use incident-awareness obs channels (must match the base model)",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default="",
        help="Comma-separated scenario ids to train on (default: all)",
    )
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    scenario_ids = (
        [s.strip() for s in args.scenarios.split(",") if s.strip()]
        if args.scenarios
        else None
    )

    finetune_ppo(
        base_model=args.base_model,
        output_dir=args.output,
        processed_dir=args.processed,
        surrogate_path=args.surrogate,
        timesteps=args.timesteps,
        n_envs=args.n_envs,
        scenario_prob=args.scenario_prob,
        learning_rate=args.learning_rate,
        action_cost=args.action_cost,
        action_magnitude_tilt=args.action_magnitude_tilt,
        action_magnitude_power=args.action_magnitude_power,
        boundary_penalty=args.boundary_penalty,
        action_config=args.action_config,
        max_steps=args.max_steps,
        ent_coef=args.ent_coef,
        clip_range=args.clip_range,
        target_kl=args.target_kl,
        incident_channels=args.incident_channels,
        scenario_ids=scenario_ids,
        device=args.device,
        tensorboard_log=args.tensorboard_log,
    )


if __name__ == "__main__":
    main()
