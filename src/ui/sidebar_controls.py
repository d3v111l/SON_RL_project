"""Shared sidebar widgets for scenario pages."""

from __future__ import annotations

import streamlit as st

from src.ui.loaders import get_model_options

MAX_ROLLOUT_STEPS = 12
DEFAULT_ROLLOUT_STEPS = 12


def render_rollout_slider(*, key: str = "rollout_steps") -> int:
    """How many sequential policy actions to apply in one episode."""
    max_steps = st.slider(
        "Кроків rollout (policy)",
        1,
        MAX_ROLLOUT_STEPS,
        DEFAULT_ROLLOUT_STEPS,
        key=key,
        help=(
            "Скільки разів policy поспіль змінює tilt/power у demo-кластері. "
            "1 крок ≈ 1 годинний SON-цикл (зміна CM + очікування KPI). "
            "Максимум 12 — операційне вікно реакції на інцидент."
        ),
    )
    st.caption(
        "Кожен **крок** — одна дія PPO по demo-сотах (tilt ±5° або power ±1 dBm). "
        "Baselines (noop/random) — завжди **1** крок. При rollout >1 з'явиться слайдер кадрів."
    )
    if max_steps >= MAX_ROLLOUT_STEPS:
        st.info("12 кроків ≈ 12 годин операційного вікна (1 KPI snapshot / год).")
    return int(max_steps)


def render_compare_controls(
    model_label: str,
    *,
    prefix: str,
) -> tuple[bool, str | None]:
    """Model B selector — must live outside st.form for instant UI feedback."""
    compare = st.checkbox(
        "Порівняти з іншою моделлю",
        key=f"{prefix}_compare",
        help="Оберіть модель B і натисніть **Запустити** — з'явиться блок порівняння над аналітикою.",
    )
    compare_label: str | None = None
    if compare:
        opts = list(get_model_options().keys())
        other = [k for k in opts if k != model_label] or opts
        compare_label = st.selectbox("Модель B (порівняння)", other, key=f"{prefix}_model_b")
        st.info(
            "Натисніть **Запустити** — виконаються **два** епізоди (A і B) на одному сценарії. "
            "Порівняння з'явиться **над** графіками KPI."
        )
    return compare, compare_label
