"""Mock OSS/RET: forecast apply (open-loop) + prod SON agent (autonomous closed-loop)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.env.lteson_env import LTESONEnvironment
from src.ui.loaders import get_env, get_model, model_action_config, model_needs_channels
from src.ui.runner import RunOutput, _apply_scenario_state


@dataclass
class DeployContext:
    model_path: str
    inject_scenario: dict
    incident_cell_ids: list[str]
    scenario_id: str | None
    is_energy: bool
    seed: int
    max_steps: int
    model_label: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeployContext:
        return cls(
            model_path=str(data["model_path"]),
            inject_scenario=dict(data["inject_scenario"]),
            incident_cell_ids=list(data["incident_cell_ids"]),
            scenario_id=data.get("scenario_id"),
            is_energy=bool(data.get("is_energy", False)),
            seed=int(data["seed"]),
            max_steps=int(data["max_steps"]),
            model_label=str(data.get("model_label", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path,
            "inject_scenario": self.inject_scenario,
            "incident_cell_ids": self.incident_cell_ids,
            "scenario_id": self.scenario_id,
            "is_energy": self.is_energy,
            "seed": self.seed,
            "max_steps": self.max_steps,
            "model_label": self.model_label,
        }


def clear_prod_state(prefix: str) -> None:
    """Reset prod ledger when a new sandbox forecast run starts."""
    for key in (
        f"{prefix}_prod_ledger",
        f"{prefix}_last_apply",
        f"{prefix}_last_live_export",
    ):
        st.session_state.pop(key, None)


def _ledger_key(prefix: str) -> str:
    return f"{prefix}_prod_ledger"


def _get_ledger(prefix: str) -> dict[str, Any] | None:
    return st.session_state.get(_ledger_key(prefix))


def _make_env(ctx: DeployContext) -> tuple[LTESONEnvironment, Any]:
    env = get_env(
        device="cpu",
        incident_channels=model_needs_channels(ctx.model_path),
        action_config=model_action_config(ctx.model_path),
    )
    env.max_steps = 10_000
    _apply_scenario_state(
        env, ctx.inject_scenario, ctx.incident_cell_ids, ctx.scenario_id
    )
    model = get_model(ctx.model_path, env)
    return env, model


def _snapshot_env(env: LTESONEnvironment) -> dict[str, Any]:
    return {
        "seq": int(env._seq),
        "step_count": int(env._step_count),
        "tilt": env._tilt.tolist(),
        "power": env._power.tolist(),
        "tilt_baseline": env._tilt_baseline.tolist(),
        "power_baseline": env._power_baseline.tolist(),
        "pm": env._pm.tolist(),
        "frozen_overrides": {
            str(cell_i): {str(fi): float(v) for fi, v in feats.items()}
            for cell_i, feats in env._frozen_overrides.items()
        },
    }


def _init_prod_ledger(env: LTESONEnvironment, *, source: str) -> dict[str, Any]:
    snap = _snapshot_env(env)
    return {
        **snap,
        "active": False,
        "source": source,
        "started_at": None,
        "stopped_at": None,
        "baseline_pm": snap["pm"],
        "baseline_tilt": snap["tilt"],
        "baseline_power": snap["power"],
    }


def build_cm_orders(report_df: pd.DataFrame) -> list[dict[str, Any]]:
    orders: list[dict[str, Any]] = []
    for _, row in report_df.iterrows():
        cid = str(row["cell_id"])
        tilt_d = float(row.get("tilt_delta", 0.0))
        power_d = float(row.get("power_delta_dbm", 0.0))
        if abs(tilt_d) > 1e-6:
            orders.append({
                "cell_id": cid,
                "parameter": "electrical_tilt_deg",
                "value_before": float(row["tilt_before"]),
                "value_after": float(row["tilt_after"]),
                "delta": tilt_d,
            })
        if abs(power_d) > 1e-6:
            orders.append({
                "cell_id": cid,
                "parameter": "tx_power_dbm",
                "value_before": float(row["power_before_dbm"]),
                "value_after": float(row["power_after_dbm"]),
                "delta": power_d,
            })
    return orders


def build_apply_payload(
    *,
    mode: str,
    ctx: DeployContext | None,
    orders: list[dict[str, Any]],
    demo_delta: float | None,
    zone_delta: float | None = None,
    status: str = "simulated_accepted",
    cycles: int | None = None,
) -> dict[str, Any]:
    return {
        "request_type": "cm_batch_apply",
        "mode": mode,
        "scenario_id": ctx.scenario_id if ctx else None,
        "model_label": ctx.model_label if ctx else "",
        "seed": ctx.seed if ctx else None,
        "status": status,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "prod_cycles": cycles,
        "demo_delta": demo_delta,
        "zone_delta": zone_delta,
        "note": (
            "Прототип: запит не надсилається на live OSS/RAN. "
            "RET-антена виконує tilt на цільовому RAN."
        ),
        "changes": orders,
    }


def push_forecast_cm_to_prod(
    full_out: RunOutput,
    ctx: DeployContext,
    prefix: str,
) -> dict[str, Any]:
    """Open-loop: copy sandbox forecast CM/KPI state → prod ledger (mock BS)."""
    policy = full_out.results["policy"]
    env, _ = _make_env(ctx)
    env.reset(seed=ctx.seed)
    ledger = _init_prod_ledger(env, source="forecast_apply")
    ledger["tilt"] = policy["tilt_after"].tolist()
    ledger["power"] = policy["power_after"].tolist()
    ledger["pm"] = policy["pm_after"].tolist()
    ledger["active"] = False
    st.session_state[_ledger_key(prefix)] = ledger
    return ledger


def release_prod_agent(ctx: DeployContext, prefix: str) -> dict[str, Any]:
    """Start autonomous prod SON agent from current prod CM (or cluster baseline)."""
    ledger = _get_ledger(prefix)
    if ledger is None:
        env, _ = _make_env(ctx)
        env.reset(seed=ctx.seed)
        ledger = _init_prod_ledger(env, source="cluster_baseline")
    ledger["active"] = True
    ledger["started_at"] = datetime.now(timezone.utc).isoformat()
    ledger["stopped_at"] = None
    st.session_state[_ledger_key(prefix)] = ledger
    return ledger


def stop_prod_agent(prefix: str) -> None:
    ledger = _get_ledger(prefix)
    if ledger is None:
        return
    ledger["active"] = False
    ledger["stopped_at"] = datetime.now(timezone.utc).isoformat()
    st.session_state[_ledger_key(prefix)] = ledger


def _append_audit(prefix: str, entry: dict[str, Any]) -> None:
    key = f"{prefix}_deploy_audit"
    log: list[dict[str, Any]] = st.session_state.get(key, [])
    log.insert(0, entry)
    st.session_state[key] = log[:20]


def _prod_cm_summary(ledger: dict[str, Any], env: LTESONEnvironment) -> pd.DataFrame:
    tilt_b = np.array(ledger["baseline_tilt"], dtype=np.float64)
    tilt_a = np.array(ledger["tilt"], dtype=np.float64)
    power_b = np.array(ledger["baseline_power"], dtype=np.float64)
    power_a = np.array(ledger["power"], dtype=np.float64)
    rows = []
    for cell_idx in env.actionable_indices:
        cid = env.net.cell_order[cell_idx]
        if (
            abs(tilt_a[cell_idx] - tilt_b[cell_idx]) < 1e-6
            and abs(power_a[cell_idx] - power_b[cell_idx]) < 1e-6
        ):
            continue
        rows.append({
            "cell_id": cid,
            "tilt_baseline": float(tilt_b[cell_idx]),
            "tilt_prod": float(tilt_a[cell_idx]),
            "power_baseline_dbm": float(power_b[cell_idx]),
            "power_prod_dbm": float(power_a[cell_idx]),
        })
    return pd.DataFrame(rows)


def render_deployment_panel(
    full_out: RunOutput,
    *,
    prefix: str,
    deploy_ctx: DeployContext | None,
) -> None:
    st.subheader("Застосування на мережу (прототип OSS / RET)")
    st.caption(
        "**Симуляція** («Запустити») — розрахунок CM policy з відповіддю **surrogate-моделі**. "
        "**Крок 1** — одноразове застосування CM за результатами симуляції на БС. "
        "**Крок 2** — автономний SON-агент: CM на БС, KPI з **операційної мережі** (hourly PM)."
    )

    forecast_orders = build_cm_orders(full_out.report_df)
    n_cells = len({o["cell_id"] for o in forecast_orders})
    ledger = _get_ledger(prefix)

    c1, c2, c3 = st.columns(3)
    c1.metric("Прогноз: сот зі змінами", n_cells)
    c2.metric("Δ KPI demo-зони (симуляція)", f"{full_out.metrics.get('demo_delta', 0):+.4f}")
    prod_status = "Увімкнено" if ledger and ledger.get("active") else "Вимкнено"
    c3.metric("SON-агент", prod_status)

    col_apply, col_live = st.columns(2)

    with col_apply:
        st.markdown("**1 · Застосування CM за результатами симуляції (відкритий контур)**")
        st.caption(
            "Одноразове перенесення **фінальної CM із симуляційного середовища** "
            "до конфігураційного реєстру базових станцій. SON-агент **не** активується."
        )
        confirm = st.checkbox(
            "Підтверджую застосування конфігураційних параметрів (CM) "
            "за результатами симуляції до базових станцій",
            key=f"{prefix}_apply_confirm",
        )
        if st.button(
            "Застосувати CM за результатами симуляції",
            width="stretch",
            key=f"{prefix}_apply_btn",
            disabled=not confirm or not forecast_orders or deploy_ctx is None,
        ):
            push_forecast_cm_to_prod(full_out, deploy_ctx, prefix)
            payload = build_apply_payload(
                mode="forecast_provisioning",
                ctx=deploy_ctx,
                orders=forecast_orders,
                demo_delta=full_out.metrics.get("demo_delta"),
                zone_delta=full_out.metrics.get("zone_delta"),
            )
            st.session_state[f"{prefix}_last_apply"] = payload
            _append_audit(prefix, {
                "action": "forecast_apply",
                "timestamp": payload["timestamp"],
                "changes": len(forecast_orders),
            })
            st.success(
                f"Конфігурацію БС оновлено за результатами симуляції: "
                f"{len(forecast_orders)} змін для {n_cells} сот."
            )

        last_apply = st.session_state.get(f"{prefix}_last_apply")
        if last_apply:
            st.download_button(
                "⬇ Пакет CM — результати симуляції (JSON)",
                data=json.dumps(last_apply, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name=f"{prefix}_cm_forecast_apply.json",
                mime="application/json",
                key=f"{prefix}_apply_dl",
                width="stretch",
            )

    with col_live:
        st.markdown("**2 · Автономний SON-агент (замкнутий контур)**")
        st.caption(
            "Policy підключена до **реальної мережі** demo-кластера (TAC): "
            "кожну годину (SON-цикл) аналізує **реальні KPI** (hourly PM з OSS) "
            "і коригує CM на БС — **автоматично**, без ручного крокування. "
            "Surrogate на цьому етапі **не** використовується. Зупинка — оператором."
        )
        st.caption(
            "*Прототип: замість PM з OSS KPI імітуються surrogate; "
            "CM на БС — конфігураційний реєстр стенду.*"
        )
        if deploy_ctx is None:
            st.warning("Немає контексту запуску — перезапустіть сценарій.")
        else:
            ledger = _get_ledger(prefix)
            is_active = bool(ledger and ledger.get("active"))

            if ledger and ledger.get("source") == "forecast_apply" and not is_active:
                st.info(
                    "CM на БС уже відповідає **результатам симуляції** (крок 1). "
                    "SON-агент стартує з цих параметрів, а не з початкового baseline."
                )

            if not is_active:
                if st.button(
                    "Застосувати SON-агента до demo-кластера (TAC)",
                    width="stretch",
                    key=f"{prefix}_release_btn",
                    help=(
                        "Увімкнути автономний SON на TAC: policy керує CM на БС, "
                        "спостереження — hourly PM з мережі (у прототипі — surrogate)."
                    ),
                ):
                    release_prod_agent(deploy_ctx, prefix)
                    _append_audit(prefix, {
                        "action": "prod_release",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    })
                    st.success("SON-агент **увімкнено** на demo-кластері (TAC).")
                    st.rerun()
            else:
                st.success(
                    "SON-агент **активний** на demo-кластері (TAC). "
                    "Policy реагує на **кожен hourly PM** з мережі автоматично."
                )
                if st.button(
                    "Зупинити SON-агента",
                    width="stretch",
                    key=f"{prefix}_stop_btn",
                ):
                    stop_prod_agent(prefix)
                    _append_audit(prefix, {
                        "action": "prod_stop",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    })
                    st.rerun()

            ledger = _get_ledger(prefix)
            if ledger and ledger.get("active") and deploy_ctx:
                export = build_apply_payload(
                    mode="prod_son_autonomous",
                    ctx=deploy_ctx,
                    orders=[],
                    demo_delta=None,
                    status="simulated_prod_active",
                )
                export["note"] = (
                    "Агент увімкнено на TAC. CM/KPI оновлюються автоматично "
                    "по hourly PM (у прототипі — без live OSS)."
                )
                st.session_state[f"{prefix}_last_live_export"] = export
                st.download_button(
                    "⬇ Статус SON-агента (JSON)",
                    data=json.dumps(export, ensure_ascii=False, indent=2).encode("utf-8"),
                    file_name=f"{prefix}_son_agent_status.json",
                    mime="application/json",
                    key=f"{prefix}_live_dl",
                    width="stretch",
                )

    ledger = _get_ledger(prefix)
    if ledger and deploy_ctx:
        env, _ = _make_env(deploy_ctx)
        prod_df = _prod_cm_summary(ledger, env)
        with st.expander("CM базових станцій (операційний реєстр) — від baseline", expanded=False):
            if prod_df.empty:
                st.caption("CM БС = baseline кластера (ще без змін).")
            else:
                st.dataframe(prod_df, width="stretch", hide_index=True)

    audit = st.session_state.get(f"{prefix}_deploy_audit", [])
    if audit:
        with st.expander("Журнал операцій OSS (стенд)", expanded=False):
            st.dataframe(pd.DataFrame(audit), width="stretch", hide_index=True)
