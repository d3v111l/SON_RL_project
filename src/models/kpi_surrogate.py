"""KPI surrogate model: predicts PM from network state + CM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.data.constants import N_PM, PM_FEATURE_COLS


class KpiSurrogate(nn.Module):
    """Per-cell shared MLP: features -> PM vector."""

    def __init__(self, n_pm: int = N_PM, hidden: int = 128):
        super().__init__()
        # pm(9) + tilt + power + azimuth + hour_sin + hour_cos + neighbor_pm_mean(9)
        in_dim = n_pm + 2 + 1 + 2 + n_pm
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_pm),
        )

    def forward(
        self,
        pm: torch.Tensor,
        cm: torch.Tensor,
        azimuth: torch.Tensor,
        hour: torch.Tensor,
        neighbor_pm: torch.Tensor,
    ) -> torch.Tensor:
        """
        pm: (B, N, n_pm)
        cm: (B, N, 2) normalized tilt/power
        azimuth: (B, N, 1) normalized 0-1
        hour: (B, 2) sin/cos
        neighbor_pm: (B, N, n_pm) mean PM of neighbors
        """
        b, n, _ = pm.shape
        hour_exp = hour.unsqueeze(1).expand(b, n, 2)
        x = torch.cat([pm, cm, azimuth, hour_exp, neighbor_pm], dim=-1)
        return self.net(x)


def neighbor_mean_pm(pm: np.ndarray, neighbor_matrix: np.ndarray) -> np.ndarray:
    """pm: (N, F), neighbor_matrix: (N, N)"""
    counts = neighbor_matrix.sum(axis=1, keepdims=True)
    counts = np.maximum(counts, 1.0)
    return (neighbor_matrix @ pm) / counts


class SurrogatePredictor:
    """Wrapper for inference in RL env."""

    def __init__(
        self,
        model: KpiSurrogate,
        neighbor_matrix: np.ndarray,
        azimuth_norm: np.ndarray,
        device: str = "cpu",
    ):
        self.model = model.eval()
        self.neighbor_matrix = neighbor_matrix
        self.azimuth_norm = azimuth_norm
        self.device = device

    @classmethod
    def from_checkpoint(cls, path: Path, neighbor_matrix: np.ndarray, azimuth_norm: np.ndarray, device: str = "cpu"):
        model = KpiSurrogate()
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()
        return cls(model, neighbor_matrix, azimuth_norm, device)

    @torch.no_grad()
    def predict(
        self,
        pm: np.ndarray,
        cm: np.ndarray,
        hour: np.ndarray,
        tilt_raw: np.ndarray,
        power_raw: np.ndarray,
        tilt_new: np.ndarray,
        power_new: np.ndarray,
        physics_fn,
    ) -> np.ndarray:
        from src.models.physics import apply_physics_residual

        nbr_pm = neighbor_mean_pm(pm, self.neighbor_matrix)
        pm_t = torch.tensor(pm, dtype=torch.float32, device=self.device).unsqueeze(0)
        cm_t = torch.tensor(cm, dtype=torch.float32, device=self.device).unsqueeze(0)
        az_t = torch.tensor(self.azimuth_norm, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(-1)
        hour_t = torch.tensor(hour, dtype=torch.float32, device=self.device).unsqueeze(0)
        nbr_t = torch.tensor(nbr_pm, dtype=torch.float32, device=self.device).unsqueeze(0)

        # Use new CM in forward pass
        cm_new = cm.copy()
        from src.data.constants import TILT_MIN, TILT_MAX, POWER_MIN, POWER_MAX

        cm_new[:, 0] = np.clip((tilt_new - TILT_MIN) / (TILT_MAX - TILT_MIN), 0, 1)
        cm_new[:, 1] = np.clip((power_new - POWER_MIN) / (POWER_MAX - POWER_MIN), 0, 1)
        cm_new_t = torch.tensor(cm_new, dtype=torch.float32, device=self.device).unsqueeze(0)

        pred = self.model(pm_t, cm_new_t, az_t, hour_t, nbr_t).squeeze(0).cpu().numpy()
        residual = apply_physics_residual(
            pm, tilt_raw, power_raw, tilt_new, power_new, self.neighbor_matrix
        )
        return np.clip(pred + residual, 0.0, 1.0)
