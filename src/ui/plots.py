"""Plotly coordinate-plane figure of the demo cluster sector petals."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from src.ui.geometry import ClusterGeom

DELTA_EPS = 0.01

COLOR_IMPROVED = "#2ca02c"
COLOR_NEUTRAL = "#6b7280"
COLOR_WORSE = "#ef4444"
COLOR_ZONE_OUTLINE = "#ffffff"
COLOR_INCIDENT_BLACKOUT = "#d62728"
COLOR_INCIDENT_OVERLOAD = "#ff7f0e"
COLOR_INCIDENT_INTERFERENCE = "#c084fc"
COLOR_INCIDENT_LINE = "#f0f2f6"
COLOR_SITE = "#7eb8ff"

THEME_BG = "#0e1117"
THEME_GRID = "#31333f"
THEME_TEXT = "#fafafa"

_INCIDENT_FILL = {
    "blackout": COLOR_INCIDENT_BLACKOUT,
    "overload": COLOR_INCIDENT_OVERLOAD,
    "interference": COLOR_INCIDENT_INTERFERENCE,
}

def _delta_color(delta: float) -> str:
    if delta > DELTA_EPS:
        return COLOR_IMPROVED
    if delta < -DELTA_EPS:
        return COLOR_WORSE
    return COLOR_NEUTRAL


def _incident_fill(scenario_id: str | None) -> str:
    if scenario_id and scenario_id in _INCIDENT_FILL:
        return _INCIDENT_FILL[scenario_id]
    return COLOR_NEUTRAL


def _incident_legend_label(scenario_id: str | None) -> str:
    labels = {
        "blackout": "Інцидент · блекаут",
        "overload": "Інцидент · перевантаження",
        "interference": "Інцидент · інтерференція",
    }
    return labels.get(scenario_id or "", "Інцидентна сота")


def _zone_bounds(
    geom: ClusterGeom,
    cell_ids: list[str],
    *,
    padding: float = 55.0,
) -> tuple[float, float, float, float] | None:
    xs: list[float] = []
    ys: list[float] = []
    for cid in cell_ids:
        if cid not in geom.cells:
            continue
        xs.extend(geom.cells[cid].xs)
        ys.extend(geom.cells[cid].ys)
    if not xs:
        return None
    return (
        min(xs) - padding,
        max(xs) + padding,
        min(ys) - padding,
        max(ys) + padding,
    )


def _hover_text(cid: str, row: pd.Series) -> str:
    lines = [
        f"<b>{cid}</b>  ({row['site_id']})",
        f"Δscore: {row['score_delta']:+.3f}",
        f"tilt: {row['tilt_before']:.0f} → {row['tilt_after']:.0f}",
        f"power: {row['power_before_dbm']:.1f} → {row['power_after_dbm']:.1f} dBm",
        f"доступність: {row.get('cell_avail_pct_before', float('nan')):.2f} → "
        f"{row.get('cell_avail_pct_after', float('nan')):.2f}",
        f"PRB DL: {row.get('prb_util_dl_pct_before', float('nan')):.2f} → "
        f"{row.get('prb_util_dl_pct_after', float('nan')):.2f}",
        f"UL інтерф.: {row.get('ul_interference_dbm_before', float('nan')):.2f} → "
        f"{row.get('ul_interference_dbm_after', float('nan')):.2f}",
    ]
    if row.get("is_incident"):
        lines.append("<b>⚡ інцидентна сота</b>")
    elif row.get("is_zone"):
        lines.append("<b>◉ зона інциденту (сусід)</b>")
    return "<br>".join(lines)


def _apply_theme_layout(
    fig: go.Figure,
    *,
    title: str = "",
    height: int = 620,
    axis_range: tuple[float, float, float, float] | None = None,
) -> None:
    layout: dict = dict(
        height=height,
        margin=dict(l=40, r=20, t=50 if title else 36, b=40),
        plot_bgcolor=THEME_BG,
        paper_bgcolor=THEME_BG,
        font=dict(color=THEME_TEXT, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=THEME_TEXT, size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(bgcolor="#262730", font_color=THEME_TEXT, font_size=12),
    )
    if title:
        layout["title"] = dict(text=title, font=dict(color=THEME_TEXT, size=14))
    fig.update_layout(**layout)
    axis_kw = dict(
        zeroline=True,
        zerolinecolor=THEME_GRID,
        gridcolor=THEME_GRID,
        linecolor=THEME_GRID,
        tickfont=dict(color=THEME_TEXT),
        title_font=dict(color=THEME_TEXT),
    )
    fig.update_xaxes(title_text="x, м", constrain="domain", **axis_kw)
    fig.update_yaxes(title_text="y, м", scaleanchor="x", scaleratio=1, **axis_kw)
    if axis_range:
        x0, x1, y0, y1 = axis_range
        fig.update_xaxes(range=[x0, x1])
        fig.update_yaxes(range=[y0, y1])


def _cell_style(
    cid: str,
    incident: set[str],
    zone: set[str],
    scenario_id: str | None,
    score_delta: float | None,
    *,
    preview: bool,
) -> tuple[str, dict, float]:
    is_incident = cid in incident
    is_zone = cid in zone and not is_incident
    if is_incident:
        fill = _incident_fill(scenario_id)
        line = dict(color=COLOR_INCIDENT_LINE, width=3.5)
        opacity = 0.9
    elif is_zone:
        if preview:
            fill = COLOR_NEUTRAL
        else:
            fill = _delta_color(float(score_delta or 0.0))
        line = dict(color=COLOR_ZONE_OUTLINE, width=2.5)
        opacity = 0.45 if preview else 0.65
    elif preview:
        fill = COLOR_NEUTRAL
        line = dict(color=COLOR_NEUTRAL, width=1.0)
        opacity = 0.45
    else:
        fill = _delta_color(float(score_delta or 0.0))
        line = dict(color=fill, width=1.0)
        opacity = 0.6
    return fill, line, opacity


def build_cluster_preview_figure(
    geom: ClusterGeom,
    incident_cell_ids: list[str] | None = None,
    zone_cell_ids: list[str] | None = None,
    scenario_id: str | None = None,
    title: str = "",
    focus_zone: bool = True,
) -> go.Figure:
    incident = set(incident_cell_ids or [])
    zone = set(zone_cell_ids or []) - incident
    fig = go.Figure()

    for cid in geom.order:
        cell = geom.cells[cid]
        fill, line, opacity = _cell_style(
            cid, incident, zone, scenario_id, None, preview=True
        )
        hover = f"<b>{cid}</b><br>{cell.site_id}"
        if cid in incident:
            hover += "<br><b>⚡ інцидентна сота</b>"
        elif cid in zone:
            hover += "<br><b>◉ зона інциденту</b>"
        fig.add_trace(
            go.Scatter(
                x=cell.xs, y=cell.ys, fill="toself", mode="lines",
                line=line, fillcolor=fill, opacity=opacity,
                hoveron="fills", hoverinfo="text", text=hover,
                name=cid, showlegend=False,
            )
        )

    _add_sites(fig, geom)
    _add_legend(fig, has_incident=bool(incident), has_zone=bool(zone), scenario_id=scenario_id)
    axis_range = None
    if focus_zone and (incident or zone):
        axis_range = _zone_bounds(geom, list(incident | zone))
    _apply_theme_layout(fig, title=title, axis_range=axis_range)
    return fig


def build_cluster_figure(
    geom: ClusterGeom,
    info_df: pd.DataFrame,
    incident_cell_ids: list[str] | None = None,
    zone_cell_ids: list[str] | None = None,
    scenario_id: str | None = None,
    title: str = "",
    focus_zone: bool = True,
) -> go.Figure:
    incident = set(incident_cell_ids or [])
    zone = set(zone_cell_ids or []) - incident
    fig = go.Figure()

    for cid in geom.order:
        if cid not in info_df.index:
            continue
        cell = geom.cells[cid]
        row = info_df.loc[cid].copy()
        row["is_zone"] = cid in zone
        fill, line, opacity = _cell_style(
            cid, incident, zone, scenario_id, float(row["score_delta"]), preview=False
        )
        fig.add_trace(
            go.Scatter(
                x=cell.xs, y=cell.ys, fill="toself", mode="lines",
                line=line, fillcolor=fill, opacity=opacity,
                hoveron="fills", hoverinfo="text", text=_hover_text(cid, row),
                name=cid, showlegend=False,
            )
        )

    _add_sites(fig, geom)
    _add_legend(fig, has_incident=bool(incident), has_zone=bool(zone), scenario_id=scenario_id)
    axis_range = None
    if focus_zone and (incident or zone):
        axis_range = _zone_bounds(geom, list(incident | zone))
    _apply_theme_layout(fig, title=title, axis_range=axis_range)
    return fig


def _add_sites(fig: go.Figure, geom: ClusterGeom) -> None:
    sx = [p[0] for p in geom.site_points.values()]
    sy = [p[1] for p in geom.site_points.values()]
    snames = list(geom.site_points.keys())
    fig.add_trace(
        go.Scatter(
            x=sx, y=sy, mode="markers+text",
            marker=dict(symbol="triangle-up", size=11, color=COLOR_SITE,
                        line=dict(color=THEME_TEXT, width=1)),
            text=[n.replace("SITE_", "") for n in snames],
            textposition="bottom center",
            textfont=dict(size=10, color=COLOR_SITE),
            hovertext=snames, hoverinfo="text",
            name="Сайти", showlegend=False,
        )
    )


def _legend_trace(label: str, color: str) -> go.Scatter:
    return go.Scatter(
        x=[None], y=[None], mode="markers",
        marker=dict(size=12, color=color, symbol="square"),
        name=label, showlegend=True,
    )


def _legend_outline_trace(label: str) -> go.Scatter:
    return go.Scatter(
        x=[None], y=[None], mode="markers",
        marker=dict(
            size=12, color=COLOR_NEUTRAL, symbol="square",
            line=dict(color=COLOR_ZONE_OUTLINE, width=2),
        ),
        name=label, showlegend=True,
    )


def _add_legend(
    fig: go.Figure,
    *,
    has_incident: bool,
    has_zone: bool,
    scenario_id: str | None,
) -> None:
    for label, color in [
        ("KPI покращено", COLOR_IMPROVED),
        ("KPI погіршено", COLOR_WORSE),
        ("Без суттєвих змін", COLOR_NEUTRAL),
    ]:
        fig.add_trace(_legend_trace(label, color))
    if has_zone:
        fig.add_trace(_legend_outline_trace("Зона інциденту — білий контур"))
    if has_incident:
        fig.add_trace(
            _legend_trace(_incident_legend_label(scenario_id), _incident_fill(scenario_id))
        )
