"""Home / information page."""

from __future__ import annotations

import streamlit as st

from src.ui.loaders import get_model_options, model_meta_line

st.title("📡 LTE SON оптимізація з Reinforcement Learning (PPO)")

st.markdown(
    """
Інтерактивна демонстрація дипломної роботи: PPO-агент керує конфігурацією
(**antenna tilt** і **transmit power**) сот у demo-зоні та реагує на інциденти
в мережі. Стан мережі моделюється KPI-surrogate з physics-residual.
"""
)

col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("Demo-зона")
    st.markdown(
        """
- **6 сайтів / 23 сектори** реальної LTE-мережі (586 сот у повному стані).
- Соти показані на **координатній площині** (метри), а не на геокарті: позиція
  кожного сайту — з реальних координат, а кожен сектор — це «пелюстка», що
  спрямована за своїм **азимутом**.
- Колір сектора кодує зміну KPI після дії політики:
  🟩 покращено · ⬜ ~без змін · 🟥 погіршено. Incident-сота виділена контуром.
"""
    )

    st.subheader("Baselines")
    st.markdown(
        """
- **noop** — повна відсутність дії (tilt/power не змінюються). Сильний baseline
  на спокійних даних.
- **random** — випадкові зміни tilt/power; перевірка, що політика осмислена.
- Оцінювання виконується **без action mask** — це чиста поведінка RL-моделі.
"""
    )

with col2:
    st.subheader("Сторінки")
    st.page_link("pages/1_Prepared_Scenarios.py", label="1 · Підготовлені сценарії", icon="🎯")
    st.page_link("pages/2_Custom_Scenario.py", label="2 · Власний сценарій", icon="🛠️")
    st.page_link("pages/3_Train_Model.py", label="3 · Навчання моделі", icon="🧪")
    if get_model_options():
        lines = [
            f"- **{label}** — {model_meta_line(label)}"
            for label in get_model_options()
        ]
        st.markdown(
            "**Моделі** (оберіть у sidebar, рекомендовано **v4 · Incident FT**):\n"
            + "\n".join(lines)
            + "\n\n**Сценарії**: blackout · overload · energy_save · interference · збережені власні."
        )
    else:
        st.warning("PPO-моделі не знайдено в `runs/`. Перевірте шляхи у `src/ui/loaders.py`.")
    st.info(
        "Один крок епізоду виконується онлайн (deterministic). Перший запуск "
        "завантажує середовище й модель (кілька секунд), далі — миттєво."
    )

st.divider()
st.caption(
    "Метрики: demo Δscore — composite score по 23 demo-сотах; "
    "zone Δscore — incident-сота та її сусіди. "
    "Rollout до 12 кроків (1 крок ≈ 1 год SON-циклу)."
)
