"""Column mappings and feature definitions for SON RL pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RUNS_DIR = PROJECT_ROOT / "runs"

# Raw CSV columns
RAW_PM_COLS = [
    "PRB_USED_DL",
    "PRB_USED_UL",
    "DCELL_THROUGHPUT_DL",
    "DCELL_THROUGHPUT_UL",
    "INTERF_4G_AVG",
    "CELL_UNAVAILTIMEAUTO",
    "CELL_UNAVAILTIMEMAN",
    "DDROP_RATE",
    "DMSR_EXEC",
    "NMSR_EXEC",
    "DMSR_PREP",
    "NMSR_PREP",
]

RAW_CM_COLS = [
    "AZIMUTH",
    "ANGLE",
    "RRUPOWER_DBM",
    "PMAX",
    "DLRSBOOST",
    "EARFCNDL",
    "ULBANDWIDTH",
    "DLBANDWIDTH",
]

# Processed PM feature names (used by env + surrogate)
PM_FEATURE_COLS = [
    "prb_util_dl_pct",
    "prb_util_ul_pct",
    "pdcp_vol_dl_mb",
    "pdcp_vol_ul_mb",
    "ho_succ_rate",
    "erab_drop_rate_pct",
    "ul_interference_dbm",
    "cell_avail_pct",
    "rrc_connected_mean",
]

# CM features controlled by RL agent
CM_ACTION_COLS = ["electrical_tilt_deg", "tx_power_dbm"]

# CM static features (observation only)
CM_STATIC_COLS = ["azimuth_deg", "earfcn_dl"]

N_PM = len(PM_FEATURE_COLS)
N_CM_ACTION = len(CM_ACTION_COLS)

# Optional per-cell incident-awareness channels appended to the observation.
# These are derived purely from observable PM + topology (an anomaly-detection
# feature layer), NOT from privileged scenario labels. They tell the agent WHERE
# a problem is; the policy still learns WHAT to do via RL (no action is forced).
INCIDENT_CHANNEL_COLS = ["is_dead", "load_anomaly", "is_zone"]
N_INCIDENT_CH = len(INCIDENT_CHANNEL_COLS)

# KPI thresholds (on normalized 0-1 PM) used to flag the measured load_anomaly
# channel. is_dead / is_zone are alarm/topology driven (see env), not threshold.
HIGH_LOAD_THRESH = 0.80  # prb_util_dl above this => congestion
HIGH_INTERF_THRESH = 0.70  # ul_interference above this => interference
HIGH_DROP_THRESH = 0.50  # erab_drop_rate above this => degraded service

# Action discretization
TILT_STEP = 5.0
TILT_MIN = 0.0
TILT_MAX = 120.0
POWER_STEP = 1.0
POWER_MIN = 39.0
POWER_MAX = 46.0
# {-1, 0, +1} per parameter
N_ACTION_LEVELS = 3

# Train/val/test split by seq hour index
TRAIN_SEQ_END = 167  # inclusive, 7 days
VAL_SEQ_END = 239  # inclusive
# test: 240..312

DATETIME_ANCHOR = "2024-03-01"

# Demo cluster sites (auto-selected, compact urban cluster)
DEMO_SITES = [
    "SITE_D696AF",
    "SITE_E42847",
    "SITE_CABB05",
    "SITE_00F5A5",
    "SITE_77E21D",
    "SITE_DC7855",
]
