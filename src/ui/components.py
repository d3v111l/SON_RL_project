"""Shared Streamlit render helpers for metrics and before/after tables."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui.loaders import (
    default_model_index,
    get_model_options,
    model_hint,
    model_meta_line,
)
from src.ui.runner import HOVER_KPIS, RunOutput

_SESSION_MODEL_KEY = "ui_model_label"

# Ukrainian display labels for the before/after configuration table.
_TABLE_COL_LABELS: dict[str, str] = {
    "tilt_before": "Тілт до",
    "tilt_after": "Тілт після",
    "tilt_delta": "Тілт Δ",
    "power_before_dbm": "Потужн. до",
    "power_after_dbm": "Потужн. після",
    "power_delta_dbm": "Потужн. Δ",
    "cell_avail_pct_before": "Доступ. до",
    "cell_avail_pct_after": "Доступ. після",
    "prb_util_dl_pct_before": "PRB DL до",
    "prb_util_dl_pct_after": "PRB DL після",
    "ul_interference_dbm_before": "Інтерф. до",
    "ul_interference_dbm_after": "Інтерф. після",
    "erab_drop_rate_pct_before": "Drop до",
    "erab_drop_rate_pct_after": "Drop після",
}

_DELTA_COLS = ("Тілт Δ", "Потужн. Δ")

def render_model_selector(key: str = _SESSION_MODEL_KEY) -> str:
    """Model dropdown with live hint; shared across Streamlit pages."""
    model_options = get_model_options()
    model_keys = list(model_options.keys())
    if key not in st.session_state or st.session_state[key] not in model_keys:
        st.session_state[key] = model_keys[default_model_index()]

    label = st.selectbox("Модель", model_keys, key=key)
    st.caption(f"{model_meta_line(label)} — {model_hint(label)}")
    return label


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:+.{digits}f}"


def _fmt_table_delta(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    return f"{float(v):+.4f}"


def _fmt_table_count(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    return str(int(v))


def render_baseline_comparison(out: RunOutput) -> None:
    """Policy vs noop/random — winner cards + compact table."""
    render_winner_cards(out)
    rows: list[dict] = []
    for mode in ("policy", "noop", "random"):
        if mode not in out.results:
            continue
        r = out.results[mode]
        row = {
            "mode": mode,
            "demo Δ": r.get("score_delta_demo"),
            "zone Δ": r.get("score_delta_zone"),
            "coverage Δ": r.get("coverage_delta_zone"),
            "tilt Δ": None,
            "power Δ": None,
        }
        if mode == "policy":
            row["tilt Δ"] = int((out.report_df["tilt_delta"] != 0).sum())
            row["power Δ"] = int((out.report_df["power_delta_dbm"] != 0).sum())
        rows.append(row)
    if not rows:
        return
    df = pd.DataFrame(rows).set_index("mode")
    st.markdown("**Деталі baselines:**")
    formatters = {
        "demo Δ": _fmt_table_delta,
        "zone Δ": _fmt_table_delta,
        "coverage Δ": _fmt_table_delta,
        "tilt Δ": _fmt_table_count,
        "power Δ": _fmt_table_count,
    }
    st.dataframe(
        df.style.format({c: formatters[c] for c in df.columns if c in formatters}),
        width="stretch",
    )


def render_winner_cards(out: RunOutput) -> None:
    """Gain vs noop/random as highlighted winner cards."""
    policy = out.results.get("policy", {})
    pol_demo = policy.get("score_delta_demo")
    if pol_demo is None:
        return

    candidates: list[tuple[str, float, str]] = [("Policy", pol_demo, "🟢")]
    if "noop" in out.results:
        v = out.results["noop"].get("score_delta_demo")
        if v is not None:
            candidates.append(("Noop", v, "⚪"))
    if "random" in out.results:
        v = out.results["random"].get("score_delta_demo")
        if v is not None:
            candidates.append(("Random", v, "🟡"))

    winner = max(candidates, key=lambda x: x[1])[0]
    st.markdown("**demo Δscore — хто кращий?**")
    cols = st.columns(len(candidates))
    for col, (name, val, icon) in zip(cols, candidates):
        is_win = name == winner
        col.metric(
            f"{icon} {name}" + (" · переможець" if is_win else ""),
            _fmt(val),
        )


def render_incident_info(
    incident_cell_ids: list[str],
    zone_cell_ids: list[str],
    site_of: dict[str, str],
    scenario_id: str | None,
    scenario_title: str | None = None,
) -> None:
    """Short incident-cell description for the map panel."""
    if not incident_cell_ids:
        if scenario_id == "energy_save":
            st.markdown("**Сценарій:** економія енергії (кластер, без окремої incident-соти)")
        return
    for cid in incident_cell_ids:
        site = site_of.get(cid, "—")
        kind = scenario_title or scenario_id or "інцидент"
        neighbors = [c for c in zone_cell_ids if c != cid]
        st.markdown(
            f"**Incident-сота:** `{cid}` · **сайт:** `{site}` · **тип:** {kind}"
        )
        if neighbors:
            st.caption(f"Зона (+ сусіди): {', '.join(neighbors[:6])}" + (
                f" … (+{len(neighbors) - 6})" if len(neighbors) > 6 else ""
            ))


def render_metric_cards(out: RunOutput) -> None:
    m = out.metrics
    if out.is_energy:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("demo Δscore (policy)", _fmt(m.get("demo_delta")))
        c2.metric("Зниження power (avg)", f"{m.get('mean_power_delta_dbm', 0.0):+.2f} dBm")
        c3.metric("Зниження power", f"{m.get('power_reduction_pct', 0.0):+.2f} %")
        c4.metric("Сот зі зміною power", f"{m.get('cells_power_changed', 0)}")
        return

    cols = st.columns(5 if out.incident_cell_ids else 4)
    cols[0].metric("demo Δscore (policy)", _fmt(m.get("demo_delta")))
    cols[1].metric("Виграш vs noop", _fmt(m.get("demo_gain_vs_noop")))
    if out.incident_cell_ids and "zone_delta" in m:
        cols[2].metric("zone Δscore (policy)", _fmt(m.get("zone_delta")))
        cols[3].metric("coverage Δ (zone)", _fmt(m.get("coverage_delta_zone")))
        cols[4].metric("Виграш vs random", _fmt(m.get("demo_gain_vs_random")))
    else:
        cols[2].metric("Зниження power", f"{m.get('power_reduction_pct', 0.0):+.2f} %")
        cols[3].metric("Виграш vs random", _fmt(m.get("demo_gain_vs_random")))


def _changed_mask(df: pd.DataFrame) -> pd.Series:
    return (df["tilt_delta"] != 0) | (df["power_delta_dbm"] != 0)


def _cell_display_name(
    cell_id: str, incident_ids: set[str], zone_ids: set[str]
) -> str:
    if cell_id in incident_ids:
        return f"⚡ {cell_id}  ·  ІНЦИДЕНТ"
    if zone_ids and cell_id in zone_ids:
        return f"◉ {cell_id}  ·  зона"
    return str(cell_id)


def _zone_changed_df(out: RunOutput) -> pd.DataFrame:
    """Only cells in the incident zone that actually changed tilt or power."""
    df = out.report_df.copy()
    if out.incident_cell_ids and out.zone_cell_ids:
        df = df[df["cell_id"].isin(out.zone_cell_ids)]
    df = df[_changed_mask(df)]
    return df


def _compact_config_table_css() -> None:
    st.markdown(
        """
        <style>
        div[data-testid="stDataFrame"] table {
            font-size: 0.82rem;
        }
        div[data-testid="stDataFrame"] th,
        div[data-testid="stDataFrame"] td {
            padding: 0.2rem 0.45rem !important;
            white-space: nowrap;
        }
        div[data-testid="stDataFrame"] th:not(:first-child),
        div[data-testid="stDataFrame"] td:not(:first-child) {
            max-width: 4.8rem;
        }
        div[data-testid="stDataFrame"] th:first-child,
        div[data-testid="stDataFrame"] td:first-child {
            max-width: 13rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_before_after_table(out: RunOutput, key: str = "filter") -> None:
    del key  # kept for call-site compatibility
    df = _zone_changed_df(out)

    base_cols = [
        "cell_id",
        "tilt_before", "tilt_after", "tilt_delta",
        "power_before_dbm", "power_after_dbm", "power_delta_dbm",
    ]
    kpi_cols: list[str] = []
    for kpi in HOVER_KPIS:
        for suffix in ("before", "after"):
            col = f"{kpi}_{suffix}"
            if col in df.columns:
                kpi_cols.append(col)

    incident_ids = set(out.incident_cell_ids)
    zone_ids = set(out.zone_cell_ids) - incident_ids

    show = df[base_cols + kpi_cols].copy()
    if show.empty:
        st.info("У зоні інциденту немає змінених конфігурацій (tilt/power).")
        return

    show["сота"] = show["cell_id"].map(
        lambda c: _cell_display_name(c, incident_ids, zone_ids)
    )

    def _sort_key(cid: str) -> tuple[int, str]:
        if cid in incident_ids:
            return (0, cid)
        if cid in zone_ids:
            return (1, cid)
        return (2, cid)

    show["_sort"] = show["cell_id"].map(_sort_key)
    show = show.sort_values("_sort").drop(columns=["_sort", "cell_id"])
    show = show[["сота"] + [c for c in show.columns if c != "сота"]]
    show = show.rename(columns=_TABLE_COL_LABELS)

    if incident_ids:
        ids_txt = ", ".join(f"**{c}**" for c in out.incident_cell_ids)
        st.markdown(f"Incident-сота: {ids_txt}")

    show = show.reset_index(drop=True)
    fmt_cols: dict[str, str] = {}
    for c in show.columns:
        if c == "сота":
            continue
        if c in ("Тілт до", "Тілт після", "Тілт Δ"):
            fmt_cols[c] = "{:.0f}"
        elif c.startswith("Потужн."):
            fmt_cols[c] = "{:.1f}"
        else:
            fmt_cols[c] = "{:.2f}"

    delta_subset = [c for c in _DELTA_COLS if c in show.columns]
    styled = show.style.format(fmt_cols)
    if delta_subset:
        styled = styled.background_gradient(cmap="RdYlGn", subset=delta_subset)

    _compact_config_table_css()
    st.dataframe(
        styled,
        width="stretch",
        height=min(400, 44 + 32 * len(show)),
        hide_index=True,
    )
    if incident_ids:
        st.caption(
            "Показано лише **змінені** соти в incident-зоні. "
            "⚡ **ІНЦИДЕНТ** — сота з інцидентом · ◉ **зона** — сусіди"
        )
    else:
        st.caption("Показано лише соти зі зміною tilt/power у demo-зоні.")
