"""PPO training callbacks for UI progress and graceful stop."""

from __future__ import annotations

import json
import time
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback


class ProgressStopCallback(BaseCallback):
    """Write training progress to JSON and honour an external stop flag file."""

    def __init__(
        self,
        progress_path: Path,
        stop_flag_path: Path,
        total_timesteps: int,
        log_every: int = 256,
    ):
        super().__init__()
        self.progress_path = Path(progress_path)
        self.stop_flag_path = Path(stop_flag_path)
        self.total_timesteps = max(int(total_timesteps), 1)
        self.log_every = max(int(log_every), 1)
        self._last_write = 0.0

    def _write(self, *, status: str, message: str) -> None:
        done = int(self.num_timesteps)
        payload = {
            "status": status,
            "timesteps_total": self.total_timesteps,
            "timesteps_done": done,
            "percent": round(100.0 * min(done, self.total_timesteps) / self.total_timesteps, 2),
            "message": message,
            "updated_at": time.time(),
        }
        self.progress_path.parent.mkdir(parents=True, exist_ok=True)
        self.progress_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _on_training_start(self) -> None:
        self._write(status="running", message="Навчання розпочато")

    def _on_step(self) -> bool:
        if self.stop_flag_path.exists():
            self._write(status="stopping", message="Зупинка за запитом користувача…")
            return False

        now = time.time()
        if now - self._last_write >= 0.5 or self.num_timesteps % self.log_every == 0:
            self._write(status="running", message=f"Крок {self.num_timesteps:,} / {self.total_timesteps:,}")
            self._last_write = now
        return True

    def _on_training_end(self) -> None:
        if self.stop_flag_path.exists():
            self._write(status="stopped", message="Навчання зупинено")
        else:
            self._write(status="running", message="Збереження моделі…")


class TqdmProgressCallback(BaseCallback):
    """Terminal progress bar (tqdm) — works reliably on Mac where SB3 Rich bar may not render."""

    def __init__(self, total_timesteps: int, *, desc: str = "PPO", relative: bool = True):
        super().__init__()
        self.total_timesteps = max(int(total_timesteps), 1)
        self.desc = desc
        self.relative = relative
        self._pbar = None
        self._start_ts = 0

    def _on_training_start(self) -> None:
        from tqdm import tqdm

        self._start_ts = int(self.num_timesteps)
        if self.relative:
            self._pbar = tqdm(
                total=self.total_timesteps,
                desc=self.desc,
                unit="step",
                dynamic_ncols=True,
                file=__import__("sys").stdout,
            )
        else:
            self._pbar = tqdm(
                total=self._start_ts + self.total_timesteps,
                initial=self._start_ts,
                desc=self.desc,
                unit="step",
                dynamic_ncols=True,
                file=__import__("sys").stdout,
            )

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        if self._pbar is None:
            return
        if self.relative:
            done = min(int(self.num_timesteps) - self._start_ts, self.total_timesteps)
        else:
            done = min(int(self.num_timesteps), self._start_ts + self.total_timesteps)
        self._pbar.n = done
        postfix: dict[str, str] = {}
        if self.logger is not None:
            for key, label in (
                ("rollout/ep_rew_mean", "rew"),
                ("rollout/ep_len_mean", "ep_len"),
            ):
                val = self.logger.name_to_value.get(key)
                if val is not None:
                    postfix[label] = f"{float(val):.2f}"
        if postfix:
            self._pbar.set_postfix(postfix, refresh=False)
        self._pbar.refresh()

    def _on_training_end(self) -> None:
        if self._pbar is not None:
            if self.relative:
                self._pbar.n = self.total_timesteps
            else:
                self._pbar.n = self._start_ts + self.total_timesteps
            self._pbar.refresh()
            self._pbar.close()
            self._pbar = None
            print()
