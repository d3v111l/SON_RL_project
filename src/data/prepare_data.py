"""Prepare PM/CM tables, scalers, and metadata from raw dataset.csv."""

from __future__ import annotations

import argparse
import json
from math import radians, sin, cos, asin, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.constants import (
    DATETIME_ANCHOR,
    DEMO_SITES,
    PM_FEATURE_COLS,
    PROCESSED_DIR,
    TRAIN_SEQ_END,
    VAL_SEQ_END,
)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    return 2 * r * asin(sqrt(min(1.0, a)))


def build_seq(df: pd.DataFrame) -> pd.DataFrame:
    """Assign global hour index per cell from HH wrap."""
    parts = []
    for _, g in df.groupby("cell_id", sort=False):
        g = g.copy()
        wrap = (g["HH"].diff() < 0).cumsum()
        g["seq"] = wrap * 24 + g["HH"]
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def transform_pm(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw columns to processed PM features."""
    out = df[["cell_id", "seq", "SITE", "ENBID"]].copy()
    out["prb_util_dl_pct"] = df["PRB_USED_DL"].astype(float)
    out["prb_util_ul_pct"] = df["PRB_USED_UL"].astype(float)
    out["pdcp_vol_dl_mb"] = df["DCELL_THROUGHPUT_DL"].fillna(0).astype(float)
    out["pdcp_vol_ul_mb"] = df["DCELL_THROUGHPUT_UL"].fillna(0).astype(float)

    ho_succ = df["DMSR_EXEC"].fillna(0).astype(float)
    ho_fail = df["NMSR_EXEC"].fillna(0).astype(float)
    ho_att = ho_succ + ho_fail
    out["ho_succ_rate"] = np.where(ho_att > 0, ho_succ / ho_att, 1.0)

    out["erab_drop_rate_pct"] = df["DDROP_RATE"].fillna(0).astype(float)
    out["ul_interference_dbm"] = df["INTERF_4G_AVG"].fillna(-110.0).astype(float)

    unavail = (
        df["CELL_UNAVAILTIMEAUTO"].fillna(0) + df["CELL_UNAVAILTIMEMAN"].fillna(0)
    ).astype(float)
    out["cell_avail_pct"] = np.clip(1.0 - unavail / 3600.0, 0.0, 1.0)

    # Proxy load indicators normalized later on train split
    out["rrc_connected_mean"] = out["prb_util_dl_pct"].astype(float)
    return out


def build_cm_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per cell with static CM + neighbors."""
    last = df.sort_values("seq").groupby("cell_id").tail(1).copy()
    cm = pd.DataFrame(
        {
            "cell_id": last["cell_id"],
            "site_id": last["SITE"],
            "enodeb_id": last["ENBID"],
            "latitude": last["LAT"],
            "longitude": last["LON"],
            "azimuth_deg": last["AZIMUTH"].astype(float),
            "tx_power_dbm": last["RRUPOWER_DBM"].astype(float),
            "electrical_tilt_deg": last["ANGLE"].fillna(last["ANGLE"].median()),
            "earfcn_dl": last["EARFCNDL"].astype(int),
        }
    )

    # Same-eNB neighbors
    enb_groups = cm.groupby("enodeb_id")["cell_id"].apply(list).to_dict()
    neighbor_ids = []
    for _, row in cm.iterrows():
        same = [c for c in enb_groups[row["enodeb_id"]] if c != row["cell_id"]]
        neighbor_ids.append(same)
    cm["neighbor_cell_ids"] = [json.dumps(x) for x in neighbor_ids]

    # Spatial k-NN within 1.5 km (max 6)
    coords = cm[["cell_id", "latitude", "longitude"]].set_index("cell_id")
    spatial_neighbors: dict[str, list[str]] = {}
    for cid, row in coords.iterrows():
        dists = []
        for oid, orow in coords.iterrows():
            if oid == cid:
                continue
            d = haversine_km(row["latitude"], row["longitude"], orow["latitude"], orow["longitude"])
            if d <= 1.5:
                dists.append((d, oid))
        dists.sort()
        spatial_neighbors[cid] = [x[1] for x in dists[:6]]
    cm["spatial_neighbor_ids"] = [json.dumps(spatial_neighbors[cid]) for cid in cm["cell_id"]]
    return cm.sort_values("cell_id").reset_index(drop=True)


def fit_scalers(train_pm: pd.DataFrame) -> dict[str, list[float]]:
    scalers = {}
    for col in PM_FEATURE_COLS:
        vals = train_pm[col].astype(float)
        lo, hi = float(vals.min()), float(vals.max())
        if hi <= lo:
            hi = lo + 1.0
        scalers[col] = [lo, hi]
    return scalers


def apply_scalers(pm: pd.DataFrame, scalers: dict[str, list[float]]) -> pd.DataFrame:
    out = pm.copy()
    for col in PM_FEATURE_COLS:
        lo, hi = scalers[col]
        out[col] = ((out[col].astype(float) - lo) / (hi - lo)).clip(0.0, 1.0)
    return out


def build_demo_cluster(cm: pd.DataFrame) -> dict:
    demo_cm = cm[cm["site_id"].isin(DEMO_SITES)].copy()
    cells = demo_cm["cell_id"].tolist()
    sites = []
    for site in DEMO_SITES:
        site_cells = demo_cm[demo_cm["site_id"] == site]
        if site_cells.empty:
            continue
        row = site_cells.iloc[0]
        sites.append(
            {
                "site_id": site,
                "latitude": float(row["latitude"]),
                "longitude": float(row["longitude"]),
                "cells": site_cells["cell_id"].tolist(),
            }
        )
    return {
        "sites": sites,
        "cell_ids": cells,
        "n_cells": len(cells),
        "description": "Demo cluster for Streamlit UI (6 sites, ~23 sectors)",
    }


def prepare(input_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(input_path, low_memory=False)
    raw["cell_id"] = raw["ENBID"].astype(str) + "-" + raw["CELLID"].astype(str)

    raw = build_seq(raw)
    pm = transform_pm(raw)
    pm["datetime"] = pd.to_datetime(DATETIME_ANCHOR) + pd.to_timedelta(pm["seq"], unit="h")

    cm = build_cm_table(raw)

    train_mask = pm["seq"] <= TRAIN_SEQ_END
    val_mask = (pm["seq"] > TRAIN_SEQ_END) & (pm["seq"] <= VAL_SEQ_END)
    test_mask = pm["seq"] > VAL_SEQ_END

    scalers = fit_scalers(pm.loc[train_mask])
    pm_scaled = apply_scalers(pm, scalers)

    pm_train = pm_scaled.loc[train_mask].reset_index(drop=True)
    pm_val = pm_scaled.loc[val_mask].reset_index(drop=True)
    pm_test = pm_scaled.loc[test_mask].reset_index(drop=True)
    pm_all = pm_scaled.reset_index(drop=True)

    # Also save unscaled for analysis
    pm_train_raw = pm.loc[train_mask].reset_index(drop=True)

    cm.to_csv(output_dir / "cm_data.csv", index=False)
    pm_train.to_csv(output_dir / "pm_train.csv", index=False)
    pm_val.to_csv(output_dir / "pm_val.csv", index=False)
    pm_test.to_csv(output_dir / "pm_test.csv", index=False)
    pm_all.to_csv(output_dir / "pm_all.csv", index=False)
    pm_train_raw.to_csv(output_dir / "pm_train_raw.csv", index=False)

    with open(output_dir / "pm_scalers.json", "w", encoding="utf-8") as f:
        json.dump(scalers, f, indent=2)

    cell_order = cm["cell_id"].tolist()
    with open(output_dir / "cell_order.json", "w", encoding="utf-8") as f:
        json.dump(cell_order, f, indent=2)

    demo = build_demo_cluster(cm)
    with open(output_dir / "demo_cluster.json", "w", encoding="utf-8") as f:
        json.dump(demo, f, indent=2)

    meta = {
        "n_rows": int(len(pm)),
        "n_cells": int(cm["cell_id"].nunique()),
        "n_train_timesteps": int(pm_train["seq"].nunique()),
        "n_val_timesteps": int(pm_val["seq"].nunique()) if len(pm_val) else 0,
        "n_test_timesteps": int(pm_test["seq"].nunique()) if len(pm_test) else 0,
        "train_seq_range": [0, TRAIN_SEQ_END],
        "val_seq_range": [TRAIN_SEQ_END + 1, VAL_SEQ_END],
        "test_seq_range": [VAL_SEQ_END + 1, int(pm["seq"].max())],
        "cell_id_format": "ENBID-CELLID",
        "pm_features": PM_FEATURE_COLS,
        "demo_cluster_cells": demo["n_cells"],
    }
    with open(output_dir / "dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Prepared {meta['n_cells']} cells, {meta['n_rows']} PM rows -> {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PM/CM data from dataset.csv")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("dataset.csv"),
        help="Path to raw dataset.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DIR,
        help="Output directory for processed files",
    )
    args = parser.parse_args()
    prepare(args.input, args.output)


if __name__ == "__main__":
    main()
