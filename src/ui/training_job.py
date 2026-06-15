"""Start/stop/monitor PPO training jobs launched from the Streamlit UI."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.data.constants import RUNS_DIR

UI_TRAINING_ROOT = RUNS_DIR / "ui_training"
ACTIVE_JOB_FILE = UI_TRAINING_ROOT / "_active_job.json"

_TERMINAL = {"done", "stopped", "failed"}


def _slug(name: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", name.strip(), flags=re.UNICODE)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:48] or "run"


@dataclass
class TrainConfig:
    name: str
    reward_mode: str
    action_cost: float
    scenario_prob: float
    scenarios: list[str]
    incident_channels: bool
    n_envs: int
    timesteps: int
    learning_rate: float
    ent_coef: float

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "reward_mode": self.reward_mode,
            "action_cost": self.action_cost,
            "scenario_prob": self.scenario_prob,
            "scenarios": self.scenarios,
            "incident_channels": self.incident_channels,
            "n_envs": self.n_envs,
            "timesteps": self.timesteps,
            "learning_rate": self.learning_rate,
            "ent_coef": self.ent_coef,
        }


def make_run_dir(name: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return UI_TRAINING_ROOT / f"{stamp}_{_slug(name)}"


def read_progress(run_dir: Path) -> dict | None:
    path = run_dir / "progress.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def read_log_tail(run_dir: Path, max_lines: int = 40) -> str:
    path = run_dir / "train.log"
    if not path.exists():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:])


def is_process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import os

        os.kill(pid, 0)
    except OSError:
        return False
    return True


def get_active_job() -> dict | None:
    if not ACTIVE_JOB_FILE.exists():
        return None
    try:
        job = json.loads(ACTIVE_JOB_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None

    run_dir = Path(job.get("run_dir", ""))
    pid = int(job.get("pid", 0))
    progress = read_progress(run_dir) if run_dir.exists() else None
    status = (progress or {}).get("status", job.get("status", "running"))

    if status in _TERMINAL:
        job["status"] = status
        return job

    if not is_process_alive(pid):
        if progress and progress.get("status") in _TERMINAL:
            job["status"] = progress["status"]
        else:
            job["status"] = "failed"
            _write_progress(run_dir, "failed", "Процес навчання завершився несподівано")
        _save_active_job(job)
        return job

    job["status"] = status
    return job


def _save_active_job(job: dict) -> None:
    UI_TRAINING_ROOT.mkdir(parents=True, exist_ok=True)
    ACTIVE_JOB_FILE.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")


def _clear_active_job() -> None:
    if ACTIVE_JOB_FILE.exists():
        ACTIVE_JOB_FILE.unlink()


def _write_progress(run_dir: Path, status: str, message: str) -> None:
    path = run_dir / "progress.json"
    payload = {
        "status": status,
        "timesteps_total": 0,
        "timesteps_done": 0,
        "percent": 0.0,
        "message": message,
        "updated_at": time.time(),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def start_training(config: TrainConfig, project_root: Path) -> dict:
    """Spawn a background training subprocess. Returns active job record."""
    existing = get_active_job()
    if existing and existing.get("status") not in _TERMINAL:
        pid = int(existing.get("pid", 0))
        if is_process_alive(pid):
            raise RuntimeError("Вже виконується інше навчання. Спочатку зупиніть його.")

    run_dir = make_run_dir(config.name)
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "train_config.json"
    config_path.write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        **config.to_dict(),
        "label": f"custom · {config.name}",
        "run_dir": str(run_dir),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "train_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    _write_progress(run_dir, "starting", "Запуск процесу навчання…")
    log_path = run_dir / "train.log"

    cmd = [sys.executable, "-m", "src.ui.train_worker", str(config_path)]
    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
        )

    job = {
        "pid": proc.pid,
        "run_dir": str(run_dir),
        "name": config.name,
        "label": meta["label"],
        "status": "running",
        "started_at": meta["created_at"],
    }
    _save_active_job(job)
    return job


def stop_training() -> bool:
    """Request graceful stop for the active training job."""
    job = get_active_job()
    if not job:
        return False

    run_dir = Path(job["run_dir"])
    stop_flag = run_dir / "stop.flag"
    stop_flag.write_text("stop", encoding="utf-8")

    pid = int(job.get("pid", 0))
    if is_process_alive(pid):
        _write_progress(run_dir, "stopping", "Очікування зупинки…")
        return True

    job["status"] = read_progress(run_dir).get("status", "stopped") if read_progress(run_dir) else "stopped"
    _save_active_job(job)
    return True


def discover_custom_models() -> list[tuple[str, Path, bool, str]]:
    """Scan ui_training runs that produced a final model zip."""
    if not UI_TRAINING_ROOT.exists():
        return []

    found: list[tuple[str, Path, bool, str]] = []
    for run_dir in sorted(UI_TRAINING_ROOT.iterdir(), reverse=True):
        if not run_dir.is_dir() or run_dir.name.startswith("_"):
            continue
        zip_path = run_dir / "ppo_son_final.zip"
        meta_path = run_dir / "train_meta.json"
        if not zip_path.exists() or not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        label = str(meta.get("label", f"custom · {run_dir.name}"))
        channels = bool(meta.get("incident_channels", False))
        hint = (
            f"UI train · {meta.get('reward_mode', '?')} reward · "
            f"action_cost={meta.get('action_cost', 0)} · "
            f"{meta.get('timesteps', 0):,} steps"
        )
        found.append((label, zip_path, channels, hint))
    return found


def clear_finished_job() -> None:
    job = get_active_job()
    if job and job.get("status") in _TERMINAL:
        _clear_active_job()
