"""Page 3 — train a custom PPO model from the UI."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import streamlit as st

from src.data.constants import RUNS_DIR
from src.eval.scenarios import SCENARIOS
from src.ui.loaders import get_model_options
from src.ui.training_job import (
    TrainConfig,
    clear_finished_job,
    discover_custom_models,
    get_active_job,
    read_log_tail,
    read_progress,
    start_training,
    stop_training,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SURROGATE_PATH = RUNS_DIR / "surrogate" / "kpi_surrogate.pt"
INCIDENT_SCENARIO_IDS = [s for s in SCENARIOS if s != "energy_save"]

st.set_page_config(page_title="Навчання моделі", page_icon="🧪", layout="wide")
st.title("🧪 Навчання власної PPO-моделі")

st.markdown(
    """
Запустіть навчання з обраними **параметрами винагороди** та гіперпараметрами.
Після завершення модель зʼявиться у списку як **`custom · <назва>`** на сторінках
**Custom Scenario** та **Prepared Scenarios**.
"""
)

if not SURROGATE_PATH.exists():
    st.error(f"Немає surrogate-моделі: `{SURROGATE_PATH}`. Спочатку навчіть KPI-surrogate.")
    st.stop()

active_job = get_active_job()
is_running = active_job is not None and active_job.get("status") not in {
    "done",
    "stopped",
    "failed",
}

st.subheader("Параметри навчання")

col_l, col_r = st.columns(2)

with col_l:
    run_name = st.text_input("Назва експерименту", value="my_run", disabled=is_running)
    reward_mode = st.selectbox(
        "Reward mode",
        ["zone", "demo", "global"],
        index=0,
        format_func=lambda m: {
            "global": "global — вся мережа (586 сот)",
            "demo": "demo — 23 demo-соти",
            "zone": "zone — incident-зона (+ demo без інциденту)",
        }[m],
        disabled=is_running,
    )
    action_cost = st.slider(
        "Action cost (штраф за зміни CM)", 0.0, 0.2, 0.05, 0.01, disabled=is_running
    )
    scenario_prob = st.slider(
        "Ймовірність інциденту в train", 0.0, 1.0, 0.6, 0.05, disabled=is_running
    )
    train_scenarios = st.multiselect(
        "Сценарії в train",
        INCIDENT_SCENARIO_IDS,
        default=INCIDENT_SCENARIO_IDS,
        format_func=lambda s: SCENARIOS[s]["title_uk"],
        disabled=is_running,
    )
    incident_channels = st.checkbox(
        "Incident-канали в obs (8204)", value=True, disabled=is_running
    )

with col_r:
    n_envs = st.slider("Кількість envs", 1, 8, 4, disabled=is_running)
    timesteps_k = st.slider(
        "Кроків навчання (тисяч)", 10, 500, 100, 10, disabled=is_running
    )
    learning_rate = st.select_slider(
        "Learning rate",
        options=[1e-5, 3e-5, 1e-4, 3e-4, 1e-3],
        value=3e-4,
        disabled=is_running,
    )
    ent_coef = st.slider(
        "Entropy coef (ent_coef)", 0.0, 0.05, 0.01, 0.005, disabled=is_running
    )

col_a, col_b, _ = st.columns([1, 1, 4])
with col_a:
    start_clicked = st.button("▶ Старт", width="stretch", disabled=is_running, type="primary")
with col_b:
    stop_clicked = st.button("⏹ Стоп", width="stretch", disabled=not is_running)

st.divider()

if start_clicked:
    if not run_name.strip():
        st.error("Вкажіть назву експерименту.")
    elif reward_mode != "global" and scenario_prob > 0 and not train_scenarios:
        st.error("Оберіть хоча б один сценарій для train.")
    else:
        try:
            cfg = TrainConfig(
                name=run_name.strip(),
                reward_mode=reward_mode,
                action_cost=action_cost,
                scenario_prob=scenario_prob if train_scenarios else 0.0,
                scenarios=train_scenarios,
                incident_channels=incident_channels,
                n_envs=n_envs,
                timesteps=int(timesteps_k) * 1000,
                learning_rate=float(learning_rate),
                ent_coef=ent_coef,
            )
            start_training(cfg, PROJECT_ROOT)
            st.cache_resource.clear()
            st.rerun()
        except RuntimeError as exc:
            st.error(str(exc))

if stop_clicked:
    stop_training()
    st.rerun()


@st.fragment(run_every=timedelta(seconds=2))
def _training_monitor() -> None:
    job = get_active_job()
    if not job:
        return

    run_dir = Path(job["run_dir"])
    progress = read_progress(run_dir) or {}
    status = progress.get("status", job.get("status", "running"))
    pct = float(progress.get("percent", 0)) / 100.0
    msg = progress.get("message", "")

    st.subheader(f"Прогрес: {job.get('label', job.get('name', ''))}")
    st.progress(min(max(pct, 0.0), 1.0), text=msg or status)

    c1, c2, c3 = st.columns(3)
    c1.metric("Статус", status)
    c2.metric("Кроки", f"{progress.get('timesteps_done', 0):,} / {progress.get('timesteps_total', 0):,}")
    c3.metric("PID", job.get("pid", "—"))

    log_tail = read_log_tail(run_dir)
    if log_tail:
        st.text_area("Лог (останні рядки)", log_tail, height=220, disabled=True)

    if status in {"done", "stopped", "failed"}:
        if status == "done":
            st.success(
                f"Модель збережено: `{run_dir / 'ppo_son_final.zip'}`. "
                "Вона вже доступна у списку моделей на Custom / Prepared."
            )
            st.cache_resource.clear()
        elif status == "stopped":
            st.warning("Навчання зупинено. Збережено останній checkpoint як `ppo_son_final.zip`.")
            st.cache_resource.clear()
        else:
            st.error(f"Помилка навчання: {msg}")

        if st.button("Закрити панель прогресу", key="clear_job"):
            clear_finished_job()
            st.rerun()


if active_job:
    _training_monitor()
    st.divider()

st.subheader("Навчені в UI моделі")
custom = discover_custom_models()
if custom:
    for label, path, channels, hint in custom:
        st.markdown(f"- **{label}** — `{path}` · {'obs 8204' if channels else 'obs 6446'} — {hint}")
else:
    st.caption("Ще немає моделей у `runs/ui_training/`.")

st.caption(
    f"Активних моделей у селекторі: **{len(get_model_options())}** "
    "(включно з вбудованими checkpoint-ами)."
)
