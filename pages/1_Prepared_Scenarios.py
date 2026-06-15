"""Page 1 — prepared, validated incident scenarios."""

from __future__ import annotations

import streamlit as st

from src.ui.components import render_baseline_comparison, render_model_selector
from src.ui.saved_scenarios import (
    get_scenario_by_id,
    recommendation_scenario_id,
    scenario_display_label,
    scenario_inject_for_run,
    scenario_is_energy,
    scenario_map_kind,
    scenario_select_options,
)
from src.ui.loaders import (
    get_model_options,
    load_geometry,
    model_scenario_hint,
    render_scenario_model_recommendation,
)
from src.ui.runner import DEFAULT_SEED, preview_zone_cell_ids, run_demo
from src.ui.deployment import DeployContext, clear_prod_state
from src.ui.scenario_page import (
    render_analytics_section,
    render_map_panel,
    render_rollout_step_selector,
)
from src.ui.sidebar_controls import render_compare_controls, render_rollout_slider

st.set_page_config(page_title="Підготовлені сценарії", page_icon="🎯", layout="wide")
st.title("🎯 Підготовлені сценарії")

geom = load_geometry()
site_of = {cid: cell.site_id for cid, cell in geom.cells.items()}

if not get_model_options():
    st.error("Немає жодної PPO-моделі в runs/. Перевірте шляхи у src/ui/loaders.py.")
    st.stop()

with st.sidebar:
    st.header("Параметри запуску")
    model_label = render_model_selector()
    st.caption(model_scenario_hint(model_label))
    scenario_id = st.selectbox(
        "Сценарій",
        scenario_select_options(),
        format_func=scenario_display_label,
    )
    render_scenario_model_recommendation(
        recommendation_scenario_id(get_scenario_by_id(scenario_id), scenario_id),
        model_label,
    )
    compare, compare_label = render_compare_controls(model_label, prefix="p1")
    baselines = st.multiselect(
        "Baselines для порівняння",
        ["noop", "random"],
        default=["noop", "random"],
    )
    max_steps = render_rollout_slider(key="p1_rollout")
    seed = st.number_input("Seed", min_value=0, max_value=9999, value=DEFAULT_SEED)
    submitted = st.button("▶ Запустити", width="stretch", key="p1_run")

scenario = get_scenario_by_id(scenario_id)
incident = list(scenario.get("incident_cells", []))
zone_preview = preview_zone_cell_ids(incident)
map_kind = scenario_map_kind(scenario, scenario_id)
st.caption(f"**{scenario['title_uk']}** — {scenario['description_uk']}")

if submitted:
    clear_prod_state("p1")
    inject = scenario_inject_for_run(scenario)
    opts = get_model_options()
    with st.spinner("Виконання епізоду..."):
        st.session_state.p1_out = run_demo(
            model_path=opts[model_label],
            inject_scenario=inject,
            incident_cell_ids=incident,
            scenario_id=map_kind or scenario_id,
            site_of=site_of,
            seed=int(seed),
            baselines=tuple(baselines),
            is_energy=scenario_is_energy(scenario, scenario_id),
            max_steps=max_steps,
            model_label=model_label,
        )
        st.session_state.p1_compare_out = None
        if compare and compare_label:
            st.session_state.p1_compare_out = run_demo(
                model_path=opts[compare_label],
                inject_scenario=inject,
                incident_cell_ids=incident,
                scenario_id=map_kind or scenario_id,
                site_of=site_of,
                seed=int(seed),
                baselines=tuple(baselines),
                is_energy=scenario_is_energy(scenario, scenario_id),
                max_steps=max_steps,
                model_label=compare_label,
            )
            st.session_state.p1_compare_label = compare_label
    st.session_state.p1_title = f"{model_label} · {scenario_id}"
    st.session_state.p1_scenario_id = scenario_id
    st.session_state.p1_deploy_ctx = DeployContext(
        model_path=str(opts[model_label]),
        inject_scenario=inject,
        incident_cell_ids=incident,
        scenario_id=map_kind or scenario_id,
        is_energy=scenario_is_energy(scenario, scenario_id),
        seed=int(seed),
        max_steps=max_steps,
        model_label=model_label,
    ).to_dict()

out = st.session_state.get("p1_out")
has_run = out is not None and st.session_state.get("p1_scenario_id") == scenario_id

if not has_run:
    left, right = st.columns([3, 2])
    with left:
        render_map_panel(
            geom=geom,
            out=None,
            has_run=False,
            incident_cell_ids=incident,
            zone_cell_ids=zone_preview,
            scenario_id=map_kind,
            scenario_title=scenario["title_uk"],
            site_of=site_of,
            map_key="p1_map",
            focus_zone=bool(incident),
        )
    with right:
        st.markdown("**Карта demo-зони**")
        st.caption(
            "Сектори: нейтральні до запуску; після **Запустити** — Δ KPI, зона інциденту, baselines."
        )
    st.info("Оберіть параметри в боковій панелі та натисніть **Запустити**.")
    st.stop()

active_out, selected_step = render_rollout_step_selector(out, "p1")
compare_raw = st.session_state.get("p1_compare_out")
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
        zone_cell_ids=active_out.zone_cell_ids if has_run else zone_preview,
        scenario_id=map_kind,
        scenario_title=scenario["title_uk"],
        site_of=site_of,
        map_key=f"p1_map{f'_s{selected_step}' if selected_step else ''}",
        focus_zone=bool(incident),
    )
with right:
    render_baseline_comparison(active_out)
    st.caption(
        "Результати з **поточного** запуску. Після зміни параметрів натисніть **Запустити**."
    )

render_analytics_section(
    active_out,
    st.session_state.get("p1_title", ""),
    prefix="p1",
    full_out=out,
    compare_out=compare_active,
    compare_label=st.session_state.get("p1_compare_label"),
    primary_label=model_label,
    step=selected_step,
    deploy_ctx=(
        DeployContext.from_dict(st.session_state["p1_deploy_ctx"])
        if st.session_state.get("p1_deploy_ctx")
        else None
    ),
)
