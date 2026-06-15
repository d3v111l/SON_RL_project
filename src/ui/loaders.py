"""Cached loaders for models, environment, geometry and prepared results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data.constants import PROCESSED_DIR, RUNS_DIR
from src.env.lteson_env import LTESONEnvironment
from src.eval.common import load_policy
from src.training.train_meta import read_train_meta
from src.ui.geometry import ClusterGeom, build_cluster_geometry
from src.ui.training_job import discover_custom_models

# Chronological catalog: (UI label, path, incident_channels, short hint).
# Only entries whose zip exists on disk appear in MODEL_OPTIONS.
MODEL_CATALOG: list[tuple[str, Path, bool, str]] = [
    (
        "v0 · Base PPO (global / energy)",
        RUNS_DIR / "ppo" / "ppo_son_final.zip",
        False,
        "Перше навчання, global reward. Краще для energy_save.",
    ),
    (
        "v1 · Finetuned (zone + scenarios)",
        RUNS_DIR / "ppo" / "finetuned" / "ppo_son_finetuned.zip",
        False,
        "Перший fine-tune на інциденти (без incident-каналів у obs).",
    ),
    (
        "v2 · Finetuned v2",
        RUNS_DIR / "ppo" / "finetuned_v2" / "ppo_son_finetuned.zip",
        False,
        "Другий етап fine-tune (v2).",
    ),
    (
        "v3 · Finetuned v3 (інциденти)",
        RUNS_DIR / "ppo" / "finetuned_v3" / "ppo_son_finetuned.zip",
        False,
        "v3 — zone reward, сценарії. Без incident-каналів у спостереженні.",
    ),
    (
        "v3b · Finetuned blackout (експ.)",
        RUNS_DIR / "ppo" / "finetuned_blackout" / "ppo_son_finetuned.zip",
        False,
        "Експериментальний fine-tune лише на blackout.",
    ),
    (
        "v4 · Incident base",
        RUNS_DIR / "ppo_son_final.zip",
        True,
        "v4 base: incident-канали + виправлені сценарії. KPI трохи вищий за FT.",
    ),
    (
        "v4 · Incident FT (фінал)",
        RUNS_DIR / "ppo_incident" / "finetuned" / "ppo_son_finetuned.zip",
        True,
        "v4 після донавчання: менше зайвих tilt-змін, той самий zone-KPI.",
    ),
]

# Observation sizes (586 cells): legacy PM+CM vs +incident channels.
OBS_DIM_LEGACY = 6446
OBS_DIM_INCIDENT = 8204

# Preferred default when several models exist (newest / recommended first).
_DEFAULT_PRIORITY = [
    "v4 · Incident FT (фінал)",
    "v4 · Incident base",
    "v3 · Finetuned v3 (інциденти)",
    "v2 · Finetuned v2",
    "v1 · Finetuned (zone + scenarios)",
    "v0 · Base PPO (global / energy)",
]


def get_model_catalog() -> list[tuple[str, Path, bool, str]]:
    """Built-in checkpoints plus UI-trained custom runs (newest custom first)."""
    seen: set[str] = set()
    catalog: list[tuple[str, Path, bool, str]] = []
    for entry in discover_custom_models() + MODEL_CATALOG:
        path = entry[1]
        if not path.exists():
            continue
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        catalog.append(entry)
    return catalog


def get_model_options() -> dict[str, Path]:
    return {label: path for label, path, _, _ in get_model_catalog()}


def _catalog_maps() -> tuple[dict[str, bool], dict[str, str]]:
    channels = {str(path.resolve()): ch for _, path, ch, _ in get_model_catalog()}
    hints = {label: hint for label, _, _, hint in get_model_catalog()}
    return channels, hints


# Backward-compatible alias (rebuilt at import; pages call get_model_options()).
MODEL_OPTIONS: dict[str, Path] = get_model_options()


def model_action_config(model_path: str | Path) -> str:
    path = Path(model_path).resolve()
    meta = read_train_meta(path)
    if "action_config" in meta:
        return str(meta["action_config"])
    return "v4"


def model_needs_channels(model_path: str | Path) -> bool:
    path = Path(model_path).resolve()
    channels, _ = _catalog_maps()
    if str(path) in channels:
        return channels[str(path)]
    meta = path.parent / "train_meta.json"
    if meta.exists():
        try:
            return bool(json.loads(meta.read_text(encoding="utf-8")).get("incident_channels", False))
        except (json.JSONDecodeError, OSError):
            pass
    return False


def model_hint(label: str) -> str:
    _, hints = _catalog_maps()
    return hints.get(label, "")


def model_obs_dim(label: str) -> int:
    path = get_model_options().get(label)
    if path is None:
        return OBS_DIM_LEGACY
    return OBS_DIM_INCIDENT if model_needs_channels(path) else OBS_DIM_LEGACY


def model_meta_line(label: str) -> str:
    """Short technical line for UI caption (obs size + channel flag)."""
    path = get_model_options().get(label)
    if path is None:
        return ""
    dim = model_obs_dim(label)
    acfg = model_action_config(path) if path else "v4"
    ch = "incident-канали" if model_needs_channels(path) else "без incident-каналів"
    return f"obs {dim} · {ch} · action {acfg}"


def recommended_model_labels(scenario_id: str | None) -> list[str]:
    """Catalog labels best suited for a scenario (for UI hints)."""
    keys = list(get_model_options().keys())
    if scenario_id == "energy_save" or scenario_id is None:
        preferred = [k for k in keys if k.startswith("v0")]
        return preferred or keys[:1]
    preferred = [k for k in keys if k.startswith("v4") or "Incident" in k]
    return preferred or keys[:1]


def render_scenario_model_recommendation(scenario_id: str | None, current_label: str) -> None:
    """Streamlit info/warning if selected model is not ideal for scenario."""
    rec = recommended_model_labels(scenario_id)
    if not rec:
        return
    best = rec[0]
    if current_label in rec[:2]:
        st.info(f"✓ **Рекомендована модель** для цього сценарію: **{best}**")
    else:
        st.warning(
            f"Для сценарію **{scenario_id or 'energy_save'}** краще **{best}** "
            f"(зараз: {current_label})."
        )


def model_scenario_hint(label: str) -> str:
    """Recommended scenarios for the selected model (demo guidance)."""
    if label.startswith("custom"):
        return "Власна модель з UI Train — перевірте на Custom / Prepared сценаріях."
    if label.startswith("v0"):
        return "Рекомендований сценарій: **energy_save**."
    if label.startswith("v4"):
        return (
            "Рекомендовані сценарії: **blackout**, **overload**, **interference**. "
            "Rollout до **12** кроків (≈12 год операційного вікна)."
        )
    return "Інциденти: blackout / overload / interference; energy_save — для v0."


def default_model_index() -> int:
    """Index into MODEL_OPTIONS keys for the recommended default model."""
    keys = list(get_model_options().keys())
    if not keys:
        return 0
    for preferred in _DEFAULT_PRIORITY:
        if preferred in keys:
            return keys.index(preferred)
    return len(keys) - 1


# Legacy aliases (other modules may import these).
FINAL_MODEL_PATH = RUNS_DIR / "ppo" / "finetuned_v3" / "ppo_son_finetuned.zip"
ENERGY_MODEL_PATH = RUNS_DIR / "ppo" / "ppo_son_final.zip"
INCIDENT_MODEL_PATH = RUNS_DIR / "ppo_incident" / "finetuned" / "ppo_son_finetuned.zip"


@st.cache_resource(show_spinner="Завантаження середовища (surrogate + мережа)...")
def get_env(
    device: str = "cpu",
    incident_channels: bool = False,
    action_config: str = "v4",
) -> LTESONEnvironment:
    return LTESONEnvironment(
        split="val",
        max_steps=1,
        incident_channels=incident_channels,
        action_config=action_config,
        device=device,
    )


@st.cache_resource(show_spinner="Завантаження PPO-моделі...")
def get_model(model_path: str, _env: LTESONEnvironment):
    return load_policy(Path(model_path), _env)


@st.cache_data(show_spinner=False)
def load_geometry() -> ClusterGeom:
    with open(PROCESSED_DIR / "demo_cluster.json", encoding="utf-8") as f:
        demo = json.load(f)
    cm = pd.read_csv(PROCESSED_DIR / "cm_data.csv", usecols=["cell_id", "azimuth_deg"])
    azimuth = dict(zip(cm["cell_id"], cm["azimuth_deg"].astype(float)))
    return build_cluster_geometry(demo["sites"], azimuth)


@st.cache_data(show_spinner=False)
def load_demo_sites() -> list[dict]:
    with open(PROCESSED_DIR / "demo_cluster.json", encoding="utf-8") as f:
        return json.load(f)["sites"]


@st.cache_data(show_spinner=False)
def load_demo_cell_ids() -> list[str]:
    with open(PROCESSED_DIR / "demo_cluster.json", encoding="utf-8") as f:
        return json.load(f)["cell_ids"]
