"""Load/save user-built scenarios for the Prepared Scenarios page."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.data.constants import DATA_DIR
from src.eval.scenarios import SCENARIOS, scenario_inject_dict
from src.ui.runner import build_custom_inject

SAVED_DIR = DATA_DIR / "saved_scenarios"
SAVED_INDEX = SAVED_DIR / "user_scenarios.json"

_BUILTIN_ORDER = ("blackout", "overload", "interference", "energy_save")


def _ensure_dir() -> None:
    SAVED_DIR.mkdir(parents=True, exist_ok=True)


def _load_index() -> dict[str, dict[str, Any]]:
    _ensure_dir()
    if not SAVED_INDEX.exists():
        return {}
    try:
        data = json.loads(SAVED_INDEX.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_index(scenarios: dict[str, dict[str, Any]]) -> None:
    _ensure_dir()
    SAVED_INDEX.write_text(
        json.dumps(scenarios, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_saved_scenarios() -> dict[str, dict[str, Any]]:
    return _load_index()


def is_user_scenario(scenario_id: str) -> bool:
    return scenario_id in load_saved_scenarios()


def _slugify(title: str) -> str:
    s = re.sub(r"[^\w\s-]", "", title.lower(), flags=re.UNICODE)
    s = re.sub(r"[\s_-]+", "_", s.strip())
    return (s[:40] or "scenario").strip("_")


def _make_scenario_id(title: str, existing: set[str]) -> str:
    base = f"user_{_slugify(title)}"
    reserved = set(SCENARIOS) | existing
    if base not in reserved:
        return base
    for i in range(2, 100):
        cand = f"{base}_{i}"
        if cand not in reserved:
            return cand
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"user_{ts}"


def build_scenario_from_custom(
    kind: str,
    cell_id: str,
    demo_cell_ids: list[str],
    *,
    title_uk: str,
    description_uk: str = "",
) -> dict[str, Any]:
    """Full scenario dict (SCENARIOS-compatible) from the custom builder."""
    inject, incident_cells = build_custom_inject(cell_id, kind, demo_cell_ids)
    title = title_uk.strip()
    if kind == "low_load":
        return {
            "title_uk": title,
            "description_uk": description_uk.strip()
            or "Збережений сценарій: низьке навантаження на demo-кластері.",
            "source_kind": "low_load",
            "incident_cells": [],
            "pm_overrides": inject["pm_overrides"],
            "user_saved": True,
        }
    desc = description_uk.strip()
    if not desc:
        cell_txt = incident_cells[0] if incident_cells else cell_id
        desc = f"Збережений сценарій: {kind} на соті {cell_txt}."
    scenario: dict[str, Any] = {
        "title_uk": title,
        "description_uk": desc,
        "source_kind": kind,
        "incident_cells": list(incident_cells),
        "user_saved": True,
    }
    if inject.get("incident_overrides"):
        scenario["incident_overrides"] = inject["incident_overrides"]
    if inject.get("neighbor_overrides_delta"):
        scenario["neighbor_overrides_delta"] = inject["neighbor_overrides_delta"]
    if "freeze_incident" in inject:
        scenario["freeze_incident"] = inject["freeze_incident"]
    return scenario


def save_scenario(scenario: dict[str, Any], *, title_uk: str) -> str:
    """Persist scenario; returns assigned id."""
    saved = _load_index()
    scenario_id = _make_scenario_id(title_uk, set(saved))
    entry = dict(scenario)
    entry["id"] = scenario_id
    entry["title_uk"] = title_uk.strip()
    entry["saved_at"] = datetime.now(timezone.utc).isoformat()
    saved[scenario_id] = entry
    _write_index(saved)
    return scenario_id


def delete_scenario(scenario_id: str) -> bool:
    saved = _load_index()
    if scenario_id not in saved:
        return False
    del saved[scenario_id]
    _write_index(saved)
    return True


def get_scenario_by_id(scenario_id: str) -> dict[str, Any]:
    if scenario_id in SCENARIOS:
        return SCENARIOS[scenario_id]
    saved = load_saved_scenarios()
    if scenario_id in saved:
        return saved[scenario_id]
    raise KeyError(f"Unknown scenario '{scenario_id}'")


def scenario_select_options() -> list[str]:
    saved = load_saved_scenarios()
    builtin = [k for k in _BUILTIN_ORDER if k in SCENARIOS]
    user_ids = sorted(saved.keys(), key=lambda k: saved[k].get("title_uk", k).lower())
    return builtin + user_ids


def scenario_display_label(scenario_id: str) -> str:
    sc = get_scenario_by_id(scenario_id)
    if sc.get("user_saved") or is_user_scenario(scenario_id):
        cells = sc.get("incident_cells") or []
        suffix = cells[0] if cells else "кластер"
        return f"⭐ {sc['title_uk']} · {suffix}"
    return f"{scenario_id} — {sc['title_uk']}"


def scenario_map_kind(scenario: dict[str, Any], scenario_id: str) -> str | None:
    """Incident color key for map legend (built-in id or source template kind)."""
    sk = scenario.get("source_kind")
    if sk == "low_load":
        return None
    if sk in ("blackout", "overload", "interference"):
        return sk
    if scenario_id in ("blackout", "overload", "interference", "energy_save"):
        return scenario_id if scenario_id != "energy_save" else None
    return None


def scenario_is_energy(scenario: dict[str, Any], scenario_id: str) -> bool:
    if scenario_id == "energy_save":
        return True
    if scenario.get("source_kind") == "low_load":
        return True
    return bool(scenario.get("is_energy"))


def recommendation_scenario_id(scenario: dict[str, Any], scenario_id: str) -> str:
    sk = scenario.get("source_kind")
    if sk == "low_load":
        return "energy_save"
    if sk in ("blackout", "overload", "interference"):
        return sk
    return scenario_id


def scenario_inject_for_run(scenario: dict[str, Any]) -> dict:
    return scenario_inject_dict(scenario)
