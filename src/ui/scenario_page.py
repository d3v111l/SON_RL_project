"""Shared scenario page layout: map, analytics, export, compare."""

from __future__ import annotations

import streamlit as st

from src.ui.analytics import (
    render_demo_delta_trajectory,
    render_export_buttons,
    render_kpi_cell_chart,
    render_model_comparison,
    render_score_sparkline,
)
from src.ui.deployment import DeployContext, render_deployment_panel
from src.ui.components import (
    render_before_after_table,
    render_baseline_comparison,
    render_incident_info,
    render_metric_cards,
)
from src.ui.geometry import ClusterGeom
from src.ui.plots import build_cluster_figure, build_cluster_preview_figure
from src.ui.runner import RunOutput


def render_rollout_step_selector(out: RunOutput, prefix: str) -> tuple[RunOutput, int | None]:
    """Single step slider; all page widgets should use the returned view."""
    if not out.step_views or len(out.step_views) <= 1:
        return out, None

    n = len(out.step_views)
    step = st.slider(
        "Крок rollout (усі метрики на сторінці)",
        1,
        n,
        n,
        key=f"{prefix}_global_step",
    )
    st.caption(
        f"Показано policy після **{step}/{n}** дій (від початку епізоду). "
        "Baselines (noop/random) — окремий **1-кроковий** епізод і **не** змінюються."
    )
    return out.at_step(step), step


def render_map_panel(
    *,
    geom: ClusterGeom,
    out: RunOutput | None,
    has_run: bool,
    incident_cell_ids: list[str],
    zone_cell_ids: list[str] | None,
    scenario_id: str | None,
    scenario_title: str | None,
    site_of: dict[str, str],
    map_key: str,
    focus_zone: bool,
) -> None:
    zone = zone_cell_ids or (out.zone_cell_ids if out else [])
    render_incident_info(
        incident_cell_ids, zone, site_of, scenario_id, scenario_title
    )
    focus = st.checkbox(
        "Фокус / zoom на зоні інциденту", value=focus_zone, key=f"{map_key}_focus"
    )

    if has_run and out is not None:
        fig = build_cluster_figure(
            geom,
            out.info_df,
            out.incident_cell_ids,
            zone_cell_ids=zone,
            scenario_id=scenario_id,
            focus_zone=focus,
        )
    else:
        fig = build_cluster_preview_figure(
            geom,
            incident_cell_ids,
            zone_cell_ids=zone,
            scenario_id=scenario_id,
            focus_zone=focus,
        )
    st.plotly_chart(fig, width="stretch", key=map_key)


def render_analytics_section(
    out: RunOutput,
    title: str,
    *,
    prefix: str,
    full_out: RunOutput | None = None,
    compare_out: RunOutput | None = None,
    compare_label: str | None = None,
    primary_label: str | None = None,
    step: int | None = None,
    deploy_ctx: DeployContext | None = None,
) -> None:
    step_suffix = f"_s{step}" if step else ""
    traj_source = full_out or out
    if step is not None:
        title = f"{title} · крок {step}/{out.max_steps}"

    st.subheader(title)
    render_metric_cards(out)

    st.divider()
    render_demo_delta_trajectory(
        traj_source,
        selected_step=step,
        key=f"{prefix}_demo_traj{step_suffix}",
    )

    if compare_out is not None and compare_label and primary_label:
        render_model_comparison(
            out,
            primary_label,
            compare_out,
            compare_label,
            chart_key=f"{prefix}_compare{step_suffix}",
        )
        st.divider()
    elif st.session_state.get(f"{prefix}_compare"):
        st.warning(
            "Увімкнено порівняння моделей — натисніть **Запустити** в боковій панелі, "
            "щоб побачити блок **⚖️ Порівняння двох моделей**."
        )
        st.divider()

    st.subheader("Аналітика KPI")
    c1, c2 = st.columns(2)
    with c1:
        render_kpi_cell_chart(out, key=f"{prefix}_kpi{step_suffix}")
    with c2:
        render_score_sparkline(out, key=f"{prefix}_spark{step_suffix}")

    st.divider()
    st.subheader("Конфігурація до/після (per cell)")
    st.caption(
        "План CM за результатами симуляції. Крок 1 «Застосувати CM за результатами симуляції» "
        "переносить цей фінальний rollout на demo-кластер."
    )
    render_before_after_table(traj_source, key=f"{prefix}_table{step_suffix}")

    st.divider()
    render_deployment_panel(
        traj_source,
        prefix=prefix,
        deploy_ctx=deploy_ctx,
    )

    st.divider()
    render_export_buttons(out, title, prefix=f"{prefix}{step_suffix}")
