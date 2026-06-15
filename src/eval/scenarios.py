"""Predefined demo scenarios for policy evaluation.

Each scenario can specify:
  - incident_overrides: {cell_id: {PM feature: value}} absolute values forced on
    the incident cell(s) at injection time.
  - neighbor_overrides_delta: {PM feature: delta} additive change applied to ALL
    neighbors of the incident cell(s). This models displaced traffic: when a cell
    is degraded/dead, its users spill over to neighbors, so neighbor load rises.
    This is the *signal* that tells the agent the zone needs optimization.
  - freeze_incident: if True, the incident_overrides on incident cells are kept
    frozen across every step (the surrogate cannot "heal" a dead cell). This is
    what makes a blackout a real coverage hole the neighbors must compensate for.
  - pm_overrides: {cell_id: {PM feature: value}} absolute values (used for
    cluster-wide scenarios like energy_save, and legacy/custom injects).

All values are normalized 0-1 unless noted.
"""

from __future__ import annotations

import copy

INCIDENT_SCENARIO_IDS = ("blackout", "overload", "interference")

# Demo incident cells — scripts/sweep_demo_cells.py (v4 base, seed=42).
# One strong cell per scenario, each on a *different site* (3 різні eNodeB / сайти).
#   blackout      939520-89  SITE_DC7855  score=0.86  gain_zone=+0.206
#   overload      938511-40  SITE_77E21D  score=0.68  gain_zone=+0.156
#   interference  938572-38  SITE_00F5A5  score=0.56  gain_zone=+0.133
DEMO_INCIDENT_CELL: dict[str, str] = {
    "blackout": "939520-89",
    "overload": "938511-40",
    "interference": "938572-38",
}

SCENARIOS: dict[str, dict] = {
    "blackout": {
        "id": "blackout",
        "title_uk": "Блекаут соти",
        "title_en": "Cell blackout",
        "description_uk": (
            "Одна сота повністю недоступна (availability=0) і лишається мертвою. "
            "Її абоненти перетікають на сусідів → util/RRC/трафік сусідів зростає. "
            "Очікується: tilt↓ / power↑ у сусідів, щоб закрити дірку покриття."
        ),
        "description_en": (
            "One cell is fully unavailable and stays dead. Its users spill over to "
            "neighbors, raising their load. Expected: lower tilt / higher power on "
            "neighbors to refill the coverage hole."
        ),
        "incident_cells": [DEMO_INCIDENT_CELL["blackout"]],
        "incident_overrides": {
            DEMO_INCIDENT_CELL["blackout"]: {
                "cell_avail_pct": 0.0,
                "prb_util_dl_pct": 0.0,
                "prb_util_ul_pct": 0.0,
                "pdcp_vol_dl_mb": 0.0,
                "pdcp_vol_ul_mb": 0.0,
                "rrc_connected_mean": 0.0,
            },
        },
        "freeze_incident": True,
        "neighbor_overrides_delta": {
            "prb_util_dl_pct": 0.28,
            "prb_util_ul_pct": 0.20,
            "rrc_connected_mean": 0.25,
            "pdcp_vol_dl_mb": 0.18,
            "erab_drop_rate_pct": 0.10,
            "ho_succ_rate": -0.10,
        },
    },
    "overload": {
        "id": "overload",
        "title_uk": "Перевантаження соти",
        "title_en": "Cell overload",
        "description_uk": (
            "Високе навантаження на одній соті, частина трафіку тисне на сусідів. "
            "Очікується: power↑/tilt-балансування у сусідів для розвантаження."
        ),
        "description_en": (
            "High load on one cell, partially spilling to neighbors. "
            "Expected: higher power / tilt balancing on neighbors to offload."
        ),
        "incident_cells": [DEMO_INCIDENT_CELL["overload"]],
        "incident_overrides": {
            DEMO_INCIDENT_CELL["overload"]: {
                "prb_util_dl_pct": 0.95,
                "rrc_connected_mean": 0.95,
                "pdcp_vol_dl_mb": 0.9,
            },
        },
        "freeze_incident": False,
        "neighbor_overrides_delta": {
            "prb_util_dl_pct": 0.12,
            "rrc_connected_mean": 0.10,
            "pdcp_vol_dl_mb": 0.08,
        },
    },
    "energy_save": {
        "id": "energy_save",
        "title_uk": "Економія енергії",
        "title_en": "Energy saving",
        "description_uk": "Низьке навантаження на demo-кластері. Очікується: power↓.",
        "description_en": "Low load on demo cluster. Expected: lower TX power.",
        "incident_cells": [],
        "pm_overrides": {
            cid: {
                "prb_util_dl_pct": 0.12,
                "rrc_connected_mean": 0.1,
                "pdcp_vol_dl_mb": 0.08,
            }
            for cid in [
                "938511-37", "938511-38", "938511-39", "938511-40",
                "938572-37", "938572-38", "938572-39", "938572-40",
                "938714-37", "938714-38", "938714-39",
                "939105-37", "939105-38", "939105-39",
                "939469-37", "939469-38", "939469-39",
                "939520-37", "939520-38", "939520-39",
                "939520-87", "939520-88", "939520-89",
            ]
        },
    },
    "interference": {
        "id": "interference",
        "title_uk": "Підвищена інтерференція",
        "title_en": "High interference",
        "description_uk": (
            "Погіршена UL interference на соті, що частково зачіпає сусідів "
            "(co-channel). Очікується: коригування tilt/power для приглушення."
        ),
        "description_en": (
            "Degraded UL interference on a cell, partly affecting neighbors "
            "(co-channel). Expected: tilt/power adjustment to mitigate."
        ),
        "incident_cells": [DEMO_INCIDENT_CELL["interference"]],
        "incident_overrides": {
            DEMO_INCIDENT_CELL["interference"]: {
                "ul_interference_dbm": 0.85,
                "prb_util_dl_pct": 0.7,
            },
        },
        "freeze_incident": False,
        "neighbor_overrides_delta": {
            "ul_interference_dbm": 0.15,
            "prb_util_dl_pct": 0.08,
        },
    },
}


def get_scenario(scenario_id: str) -> dict:
    if scenario_id not in SCENARIOS:
        raise KeyError(f"Unknown scenario '{scenario_id}'. Available: {list(SCENARIOS.keys())}")
    return SCENARIOS[scenario_id]


def scenario_at_cell(scenario_id: str, cell_id: str) -> dict:
    """Clone an incident scenario template and move the incident to *cell_id*."""
    if scenario_id not in INCIDENT_SCENARIO_IDS:
        raise ValueError(f"scenario_at_cell supports {INCIDENT_SCENARIO_IDS}, got {scenario_id!r}")
    base = get_scenario(scenario_id)
    if not base.get("incident_overrides"):
        raise ValueError(f"Scenario {scenario_id!r} has no incident_overrides template")
    template_key = next(iter(base["incident_overrides"]))
    template = base["incident_overrides"][template_key]
    out = copy.deepcopy(base)
    out["incident_cells"] = [cell_id]
    out["incident_overrides"] = {cell_id: dict(template)}
    return out


def scenario_inject_dict(scenario: dict) -> dict:
    """Build the inject spec consumed by LTESONEnvironment._apply_scenario_injection."""
    spec: dict = {}
    if scenario.get("incident_overrides"):
        spec["incident_overrides"] = scenario["incident_overrides"]
    if scenario.get("neighbor_overrides_delta"):
        spec["neighbor_overrides_delta"] = scenario["neighbor_overrides_delta"]
    if scenario.get("pm_overrides"):
        spec["pm_overrides"] = scenario["pm_overrides"]
    spec["freeze_incident"] = bool(scenario.get("freeze_incident", False))
    return spec
