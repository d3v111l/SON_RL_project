"""Page 2 — custom scenario builder (online evaluation)."""

from __future__ import annotations

import streamlit as st

from src.ui.components import render_baseline_comparison, render_model_selector
from src.ui.loaders import (
    get_model_options,
    load_demo_cell_ids,
    load_geometry,
    model_scenario_hint,
    render_scenario_model_recommendation,
)
from src.ui.runner import DEFAULT_SEED, build_custom_inject, preview_zone_cell_ids, run_demo
from src.ui.deployment import DeployContext, clear_prod_state
from src.ui.saved_scenarios import (
    build_scenario_from_custom,
    delete_scenario,
    load_saved_scenarios,
    save_scenario,
)
from src.ui.scenario_page import (
    render_analytics_section,
    render_map_panel,
    render_rollout_step_selector,
)
from src.ui.sidebar_controls import render_compare_controls, render_rollout_slider

st.set_page_config(page_title="Власний сценарій", page_icon="🛠️", layout="wide")
st.title("🛠️ Власний сценарій")

st.warning(
    "Власні сценарії оцінюються **онлайн** на обраному seed і можуть відрізнятися "
    "від підготовлених/валідованих результатів зі сторінки 1."
)

geom = load_geometry()
site_of = {cid: cell.site_id for cid, cell in geom.cells.items()}
demo_cell_ids = load_demo_cell_ids()

INCIDENT_KINDS = {
    "blackout": "Блекаут (соту вимкнено)",
    "overload": "Перевантаження соти",
    "interference": "Підвищена інтерференція",
    "low_load": "Низьке навантаження / енергозбереження (весь кластер)",
}

if not get_model_options():
    st.error("Немає жодної PPO-моделі в runs/. Перевірте шляхи у src/ui/loaders.py.")
    st.stop()

with st.sidebar:
    st.header("Конструктор сценарію")
    model_label = render_model_selector()
    st.caption(model_scenario_hint(model_label))
    kind = st.selectbox(
        "Тип інциденту",
        list(INCIDENT_KINDS.keys()),
        format_func=lambda k: INCIDENT_KINDS[k],
    )
    cell_id: str | None = None
    if kind != "low_load":
        cell_id = st.selectbox("Incident-сота", demo_cell_ids)
    scenario_id = None if kind == "low_load" else kind
    render_scenario_model_recommendation(
        "energy_save" if kind == "low_load" else kind, model_label
    )
    compare, compare_label = render_compare_controls(model_label, prefix="p2")
    baselines = st.multiselect(
        "Baselines для порівняння",
        ["noop", "random"],
        default=["noop", "random"],
    )
    max_steps = render_rollout_slider(key="p2_rollout")
    seed = st.number_input("Seed", min_value=0, max_value=9999, value=DEFAULT_SEED)
    submitted = st.button("▶ Запустити", width="stretch", key="p2_run")

    with st.expander("💾 Зберегти сценарій", expanded=False):
        save_name = st.text_input(
            "Назва",
            placeholder="Напр. Блекаут на 938511-40",
            key="p2_save_name",
        )
        save_desc = st.text_area(
            "Опис (необов'язково)",
            height=68,
            key="p2_save_desc",
        )
        if st.button("Зберегти", width="stretch", key="p2_save"):
            if not save_name.strip():
                st.error("Вкажіть назву сценарію.")
            else:
                draft = build_scenario_from_custom(
                    kind,
                    cell_id or demo_cell_ids[0],
                    demo_cell_ids,
                    title_uk=save_name.strip(),
                    description_uk=save_desc,
                )
                new_id = save_scenario(draft, title_uk=save_name.strip())
                st.success(f"Збережено як **{new_id}**. Доступно на сторінці «Підготовлені сценарії».")

    saved = load_saved_scenarios()
    if saved:
        with st.expander(f"Збережені ({len(saved)})", expanded=False):
            for sid, meta in sorted(saved.items(), key=lambda x: x[1].get("title_uk", x[0])):
                cols = st.columns([4, 1])
                with cols[0]:
                    st.caption(f"**{meta.get('title_uk', sid)}** · `{sid}`")
                with cols[1]:
                    if st.button("🗑", key=f"p2_del_{sid}", help="Видалити"):
                        delete_scenario(sid)
                        st.rerun()

incident = [] if kind == "low_load" or cell_id is None else [cell_id]
zone_preview = preview_zone_cell_ids(incident)

if kind == "low_load":
    st.caption("Низьке навантаження застосовується до **всього demo-кластера**.")
else:
    st.caption(f"Інцидент **{INCIDENT_KINDS[kind]}** → сота **{cell_id}**.")

if submitted:
    clear_prod_state("p2")
    inject, incident_run = build_custom_inject(
        cell_id or demo_cell_ids[0], kind, demo_cell_ids
    )
    opts = get_model_options()
    with st.spinner("Виконання епізоду..."):
        st.session_state.p2_out = run_demo(
            model_path=opts[model_label],
            inject_scenario=inject,
            incident_cell_ids=incident_run,
            scenario_id=scenario_id,
            site_of=site_of,
            seed=int(seed),
            baselines=tuple(baselines),
            is_energy=(kind == "low_load"),
            max_steps=max_steps,
            model_label=model_label,
        )
        st.session_state.p2_compare_out = None
        if compare and compare_label:
            st.session_state.p2_compare_out = run_demo(
                model_path=opts[compare_label],
                inject_scenario=inject,
                incident_cell_ids=incident_run,
                scenario_id=scenario_id,
                site_of=site_of,
                seed=int(seed),
                baselines=tuple(baselines),
                is_energy=(kind == "low_load"),
                max_steps=max_steps,
                model_label=compare_label,
            )
            st.session_state.p2_compare_label = compare_label
    st.session_state.p2_title = f"{model_label} · {INCIDENT_KINDS[kind]}"
    st.session_state.p2_kind = kind
    st.session_state.p2_cell_id = cell_id
    st.session_state.p2_deploy_ctx = DeployContext(
        model_path=str(opts[model_label]),
        inject_scenario=inject,
        incident_cell_ids=incident_run,
        scenario_id=scenario_id,
        is_energy=(kind == "low_load"),
        seed=int(seed),
        max_steps=max_steps,
        model_label=model_label,
    ).to_dict()

out = st.session_state.get("p2_out")
has_run = (
    out is not None
    and st.session_state.get("p2_kind") == kind
    and (kind == "low_load" or st.session_state.get("p2_cell_id") == cell_id)
)

if not has_run:
    left, right = st.columns([3, 2])
    with left:
        render_map_panel(
            geom=geom,
            out=None,
            has_run=False,
            incident_cell_ids=incident,
            zone_cell_ids=zone_preview,
            scenario_id=scenario_id,
            scenario_title=INCIDENT_KINDS.get(kind or "", kind),
            site_of=site_of,
            map_key="p2_map",
            focus_zone=bool(incident),
        )
    with right:
        st.markdown("**Карта demo-зони**")
        st.caption("Натисніть **Запустити** для метрик, baselines та аналітики.")
    st.info("Сконструюйте сценарій у боковій панелі та натисніть **Запустити**.")
    st.stop()

active_out, selected_step = render_rollout_step_selector(out, "p2")
compare_raw = st.session_state.get("p2_compare_out")
compare_active = (
    compare_raw.at_step(selected_step)
    if compare_raw is not None and selected_step
    else compare_raw
)

left, right = st.columns([3, 2])
with left:
    render_map_panel(
        geom=geom,
        out=active_out,
        has_run=has_run,
        incident_cell_ids=incident,
        zone_cell_ids=active_out.zone_cell_ids,
        scenario_id=scenario_id,
        scenario_title=INCIDENT_KINDS.get(kind or "", kind),
        site_of=site_of,
        map_key=f"p2_map{f'_s{selected_step}' if selected_step else ''}",
        focus_zone=bool(incident),
    )
with right:
    render_baseline_comparison(active_out)

render_analytics_section(
    active_out,
    st.session_state.get("p2_title", ""),
    prefix="p2",
    full_out=out,
    compare_out=compare_active,
    compare_label=st.session_state.get("p2_compare_label"),
    primary_label=model_label,
    step=selected_step,
    deploy_ctx=(
        DeployContext.from_dict(st.session_state["p2_deploy_ctx"])
        if st.session_state.get("p2_deploy_ctx")
        else None
    ),
)
