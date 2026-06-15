"""Load processed PM/CM tables for training and environment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.constants import (
    CM_ACTION_COLS,
    PM_FEATURE_COLS,
    PROCESSED_DIR,
    TILT_MAX,
    TILT_MIN,
    POWER_MAX,
    POWER_MIN,
)


class NetworkData:
    """In-memory network state indexed by fixed cell order."""

    def __init__(self, processed_dir: Path | None = None):
        self.processed_dir = processed_dir or PROCESSED_DIR
        self.cell_order: list[str] = self._load_cell_order()
        self.n_cells = len(self.cell_order)
        self.cell_index = {c: i for i, c in enumerate(self.cell_order)}

        self.cm = pd.read_csv(self.processed_dir / "cm_data.csv")
        self.cm = self.cm.set_index("cell_id").loc[self.cell_order].reset_index()

        with open(self.processed_dir / "demo_cluster.json", encoding="utf-8") as f:
            demo = json.load(f)
        self.demo_cell_ids = demo["cell_ids"]
        self.demo_cell_indices = [self.cell_index[c] for c in self.demo_cell_ids]

        self.pm_train = pd.read_csv(self.processed_dir / "pm_train.csv")
        self.pm_val = pd.read_csv(self.processed_dir / "pm_val.csv")
        self.pm_all = pd.read_csv(self.processed_dir / "pm_all.csv")

        with open(self.processed_dir / "pm_scalers.json", encoding="utf-8") as f:
            self.scalers = json.load(f)

        self._build_neighbor_matrix()
        self._build_cm_arrays()

    def _load_cell_order(self) -> list[str]:
        with open(self.processed_dir / "cell_order.json", encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _parse_id_list(val) -> list[str]:
        if isinstance(val, list):
            return val
        if isinstance(val, str) and val.strip().startswith("["):
            return json.loads(val)
        return []

    def _build_neighbor_matrix(self) -> None:
        n = self.n_cells
        self.neighbor_matrix = np.zeros((n, n), dtype=np.float32)
        for i, row in self.cm.iterrows():
            neighbors = set(self._parse_id_list(row.get("neighbor_cell_ids")))
            neighbors.update(self._parse_id_list(row.get("spatial_neighbor_ids")))
            for nid in neighbors:
                if nid in self.cell_index:
                    j = self.cell_index[nid]
                    self.neighbor_matrix[i, j] = 1.0
        self.neighbor_matrix = np.maximum(self.neighbor_matrix, self.neighbor_matrix.T)

    def _build_cm_arrays(self) -> None:
        self.cm_tilt = self.cm["electrical_tilt_deg"].astype(float).values
        self.cm_power = self.cm["tx_power_dbm"].astype(float).values
        self.cm_azimuth = self.cm["azimuth_deg"].astype(float).values

    def normalize_tilt(self, tilt: np.ndarray) -> np.ndarray:
        return ((tilt - TILT_MIN) / (TILT_MAX - TILT_MIN)).clip(0, 1)

    def normalize_power(self, power: np.ndarray) -> np.ndarray:
        return ((power - POWER_MIN) / (POWER_MAX - POWER_MIN)).clip(0, 1)

    def get_cm_action_array(self, tilt: np.ndarray | None = None, power: np.ndarray | None = None) -> np.ndarray:
        tilt = tilt if tilt is not None else self.cm_tilt.copy()
        power = power if power is not None else self.cm_power.copy()
        return np.stack([self.normalize_tilt(tilt), self.normalize_power(power)], axis=1).astype(np.float32)

    def sample_timestep(self, split: str = "train", rng: np.random.Generator | None = None) -> int:
        rng = rng or np.random.default_rng()
        pm = {"train": self.pm_train, "val": self.pm_val, "all": self.pm_all}[split]
        return int(rng.choice(pm["seq"].unique()))

    def pm_matrix_at_seq(self, seq: int, pm_df: pd.DataFrame | None = None) -> np.ndarray:
        pm_df = pm_df if pm_df is not None else self.pm_all
        block = pm_df[pm_df["seq"] == seq].set_index("cell_id")
        mat = np.zeros((self.n_cells, len(PM_FEATURE_COLS)), dtype=np.float32)
        for i, cid in enumerate(self.cell_order):
            if cid in block.index:
                mat[i] = block.loc[cid, PM_FEATURE_COLS].values.astype(float)
        return mat

    def hour_features(self, seq: int) -> np.ndarray:
        hour = seq % 24
        ang = 2 * np.pi * hour / 24.0
        return np.array([np.sin(ang), np.cos(ang)], dtype=np.float32)
