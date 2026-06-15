"""Charts, export, and model comparison for scenario pages."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui.runner import RunOutput

_KPI_CHART = "cell_avail_pct"
_KPI_LABEL = "Доступність (cell_avail_pct)"


def render_kpi_cell_chart(out: RunOutput, *, key: str = "kpi_chart") -> None:
    """Bar chart: KPI before/after per demo cell (zone first if incident)."""
    df = out.report_df.copy()
    if out.zone_cell_ids:
        zone = set(out.zone_cell_ids)
        df["_z"] = df["cell_id"].map(lambda c: 0 if c in zone else 1)
        df = df.sort_values(["_z", "cell_id"]).drop(columns=["_z"])
    else:
        df = df.sort_values("cell_id")

    bcol, acol = f"{_KPI_CHART}_before", f"{_KPI_CHART}_after"
    if bcol not in df.columns:
        st.caption("KPI-дані недоступні для графіка.")
        return

    fig = go.Figure()
    fig.add_trace(go.Bar(name="До", x=df["cell_id"], y=df[bcol], marker_color="#64748b"))
    fig.add_trace(go.Bar(name="Після", x=df["cell_id"], y=df[acol], marker_color="#2ca02c"))
    fig.update_layout(
        barmode="group",
        title=_KPI_LABEL,
        height=320,
        margin=dict(l=40, r=20, t=40, b=80),
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        font=dict(color="#fafafa"),
        legend=dict(orientation="h", y=1.12),
        xaxis=dict(tickangle=-45, tickfont=dict(size=9)),
    )
    st.plotly_chart(fig, width="stretch", key=key)


_MODE_STYLE: dict[str, dict[str, str]] = {
    "policy": {"label": "Policy", "color": "#2ca02c", "dash": "solid"},
    "noop": {"label": "Noop (1 крок)", "color": "#94a3b8", "dash": "dash"},
    "random": {"label": "Random (1 крок)", "color": "#f59e0b", "dash": "dash"},
}


def _demo_delta_at_view(view: RunOutput) -> float | None:
    v = view.metrics.get("demo_delta")
    if v is not None:
        return float(v)
    pol = view.results.get("policy", {})
    raw = pol.get("score_delta_demo")
    return float(raw) if raw is not None else None


def render_demo_delta_trajectory(
    full_out: RunOutput,
    *,
    selected_step: int | None = None,
    key: str = "demo_delta_traj",
) -> None:
    """Line chart: policy demo Δ per rollout step; baselines as reference lines."""
    st.markdown("**Динаміка demo Δscore по mode**")

    if full_out.step_views:
        steps = [v.view_step or i + 1 for i, v in enumerate(full_out.step_views)]
        policy_y = [_demo_delta_at_view(v) for v in full_out.step_views]
    else:
        steps = [1]
        policy_y = [_demo_delta_at_view(full_out)]

    if all(y is None for y in policy_y):
        st.caption("Немає даних demo Δ для графіка.")
        return

    x_max = max(steps) if steps else 1
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=steps,
            y=policy_y,
            mode="lines+markers",
            name=_MODE_STYLE["policy"]["label"],
            line=dict(color=_MODE_STYLE["policy"]["color"], width=2.5),
            marker=dict(size=8),
            connectgaps=True,
        )
    )

    for mode in ("noop", "random"):
        if mode not in full_out.results:
            continue
        val = full_out.results[mode].get("score_delta_demo")
        if val is None:
            continue
        style = _MODE_STYLE[mode]
        fig.add_trace(
            go.Scatter(
                x=[1, x_max],
                y=[val, val],
                mode="lines",
                name=style["label"],
                line=dict(color=style["color"], width=2, dash=style["dash"]),
            )
        )

    if selected_step is not None and 1 <= selected_step <= x_max:
        fig.add_vline(
            x=selected_step,
            line_width=1.5,
            line_dash="dot",
            line_color="#fafafa",
            opacity=0.55,
        )
        idx = selected_step - 1
        if full_out.step_views and idx < len(policy_y) and policy_y[idx] is not None:
            fig.add_trace(
                go.Scatter(
                    x=[selected_step],
                    y=[policy_y[idx]],
                    mode="markers",
                    name="Обраний крок",
                    marker=dict(size=14, color="#fafafa", line=dict(color="#2ca02c", width=2)),
                    showlegend=True,
                )
            )

    fig.update_layout(
        height=360,
        margin=dict(l=56, r=24, t=20, b=72),
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        font=dict(color="#fafafa"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            x=0.5,
            xanchor="center",
        ),
        xaxis=dict(title="Крок rollout", dtick=1 if x_max <= 20 else None),
        yaxis=dict(
            title="demo Δscore",
            title_standoff=10,
            zeroline=True,
            zerolinecolor="#31333f",
            automargin=True,
        ),
    )
    st.plotly_chart(fig, width="stretch", key=key)
    st.caption(
        "**Policy** — кумулятивний demo Δ від початку епізоду до кроку N. "
        "**Noop / Random** — горизонтальні лінії: результат **одного** baseline-кроку."
    )


def render_score_sparkline(out: RunOutput, *, key: str = "sparkline") -> None:
    if not out.cell_delta:
        return
    items = sorted(out.cell_delta.items(), key=lambda x: x[1], reverse=True)
    fig = go.Figure(go.Bar(
        x=[c for c, _ in items],
        y=[v for _, v in items],
        marker_color=[
            "#2ca02c" if v > 0.01 else "#ef4444" if v < -0.01 else "#6b7280"
            for _, v in items
        ],
    ))
    fig.update_layout(
        title="Δ composite score по сотах (policy)",
        height=260,
        margin=dict(l=40, r=20, t=40, b=80),
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        font=dict(color="#fafafa"),
        xaxis=dict(tickangle=-45, tickfont=dict(size=9)),
    )
    st.plotly_chart(fig, width="stretch", key=key)


def _run_export_payload(out: RunOutput, title: str) -> dict[str, Any]:
    policy = out.results.get("policy", {})
    return {
        "title": title,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "model_label": out.model_label,
        "scenario_id": out.scenario_id,
        "seed": out.seed,
        "max_steps": out.max_steps,
        "view_step": out.view_step,
        "incident_cell_ids": out.incident_cell_ids,
        "zone_cell_ids": out.zone_cell_ids,
        "metrics": out.metrics,
        "policy": {k: policy.get(k) for k in (
            "score_delta_demo", "score_delta_zone", "coverage_delta_zone",
            "total_reward", "steps",
        )},
        "baselines": {
            mode: {
                "score_delta_demo": r.get("score_delta_demo"),
                "score_delta_zone": r.get("score_delta_zone"),
                "coverage_delta_zone": r.get("coverage_delta_zone"),
            }
            for mode, r in out.results.items() if mode != "policy"
        },
    }


def render_export_buttons(out: RunOutput, title: str, *, prefix: str = "run") -> None:
    st.markdown("**Експорт результатів**")
    summary = _run_export_payload(out, title)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "⬇ CSV (per cell)",
            data=out.report_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{prefix}_cells.csv",
            mime="text/csv",
            width="stretch",
        )
    with c2:
        st.download_button(
            "⬇ JSON (зведення)",
            data=json.dumps(summary, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=f"{prefix}_summary.json",
            mime="application/json",
            width="stretch",
        )


def render_model_comparison(
    out_a: RunOutput,
    label_a: str,
    out_b: RunOutput,
    label_b: str,
    *,
    chart_key: str = "model_compare_bar",
) -> None:
    st.subheader("⚖️ Порівняння двох моделей")
    st.caption(f"**A:** {label_a} · **B:** {label_b} · один сценарій, один seed")

    rows = []
    for label, out in ((label_a, out_a), (label_b, out_b)):
        p = out.results.get("policy", {})
        rows.append({
            "Модель": label,
            "demo Δ": p.get("score_delta_demo"),
            "zone Δ": p.get("score_delta_zone"),
            "coverage Δ": p.get("coverage_delta_zone"),
            "gain vs noop": out.metrics.get("demo_gain_vs_noop"),
            "tilt змін": out.metrics.get("cells_tilt_changed"),
            "power змін": out.metrics.get("cells_power_changed"),
        })
    df = pd.DataFrame(rows)

    demo_vals = [(label_a, rows[0]["demo Δ"]), (label_b, rows[1]["demo Δ"])]
    valid = [(l, v) for l, v in demo_vals if v is not None]
    if len(valid) == 2:
        winner, win_val = max(valid, key=lambda x: x[1])
        loser_val = min(valid, key=lambda x: x[1])[1]
        c1, c2 = st.columns(2)
        with c1:
            st.metric(f"{'🏆 ' if winner == label_a else ''}{label_a}", f"{rows[0]['demo Δ']:+.4f}")
        with c2:
            st.metric(f"{'🏆 ' if winner == label_b else ''}{label_b}", f"{rows[1]['demo Δ']:+.4f}")
        st.success(
            f"Кращий **demo Δ**: **{winner}** ({win_val:+.4f} vs {loser_val:+.4f})"
        )

        fig = go.Figure(go.Bar(
            x=[label_a, label_b],
            y=[rows[0]["demo Δ"], rows[1]["demo Δ"]],
            marker_color=[
                "#2ca02c" if label_a == winner else "#64748b",
                "#2ca02c" if label_b == winner else "#64748b",
            ],
            text=[f"{rows[0]['demo Δ']:+.4f}", f"{rows[1]['demo Δ']:+.4f}"],
            textposition="outside",
        ))
        fig.update_layout(
            height=300,
            margin=dict(l=52, r=24, t=24, b=56),
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            font=dict(color="#fafafa"),
            yaxis=dict(title="demo Δ", title_standoff=10, automargin=True),
        )
        st.plotly_chart(fig, width="stretch", key=chart_key)

    st.markdown("**Детальна таблиця**")
    st.dataframe(
        df.style.format({
            c: "{:+.4f}" for c in ("demo Δ", "zone Δ", "coverage Δ", "gain vs noop")
            if c in df.columns
        }, na_rep="—"),
        width="stretch",
        hide_index=True,
    )
