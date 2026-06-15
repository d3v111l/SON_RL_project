"""Train KPI surrogate on processed PM/CM data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.data.constants import PM_FEATURE_COLS, PROCESSED_DIR, RUNS_DIR
from src.data.loader import NetworkData
from src.models.kpi_surrogate import KpiSurrogate, neighbor_mean_pm


class PMDataset(Dataset):
    def __init__(self, net: NetworkData, pm_df, seqs: list[int]):
        self.net = net
        self.pm_df = pm_df
        self.seqs = seqs
        self.azimuth_norm = (net.cm_azimuth % 360) / 360.0

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int):
        seq = self.seqs[idx]
        pm = net.pm_matrix_at_seq(seq, self.pm_df)
        cm = net.get_cm_action_array()
        hour = net.hour_features(seq)
        nbr = neighbor_mean_pm(pm, net.neighbor_matrix)
        return (
            torch.tensor(pm, dtype=torch.float32),
            torch.tensor(cm, dtype=torch.float32),
            torch.tensor(self.azimuth_norm, dtype=torch.float32),
            torch.tensor(hour, dtype=torch.float32),
            torch.tensor(nbr, dtype=torch.float32),
            torch.tensor(pm, dtype=torch.float32),  # target
        )


def train(
    processed_dir: Path,
    output_dir: Path,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: str = "cpu",
) -> Path:
    global net
    net = NetworkData(processed_dir)
    train_seqs = sorted(net.pm_train["seq"].unique().tolist())
    val_seqs = sorted(net.pm_val["seq"].unique().tolist()) if len(net.pm_val) else train_seqs[-20:]

    train_ds = PMDataset(net, net.pm_train, train_seqs)
    val_ds = PMDataset(net, net.pm_val if len(net.pm_val) else net.pm_train, val_seqs)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = KpiSurrogate().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    ckpt_path = output_dir / "kpi_surrogate.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for pm, cm, az, hour, nbr, target in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            pm, cm, az, hour, nbr, target = [t.to(device) for t in (pm, cm, az, hour, nbr, target)]
            pred = model(pm, cm, az.unsqueeze(-1), hour, nbr)
            loss = loss_fn(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for pm, cm, az, hour, nbr, target in val_loader:
                pm, cm, az, hour, nbr, target = [t.to(device) for t in (pm, cm, az, hour, nbr, target)]
                pred = model(pm, cm, az.unsqueeze(-1), hour, nbr)
                val_loss += loss_fn(pred, target).item()

        train_loss /= max(len(train_loader), 1)
        val_loss /= max(len(val_loader), 1)
        print(f"Epoch {epoch}: train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "epoch": epoch,
                },
                ckpt_path,
            )

    print(f"Saved best surrogate -> {ckpt_path} (val_loss={best_val:.6f})")
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "surrogate")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    train(args.processed, args.output, epochs=args.epochs, batch_size=args.batch_size, device=args.device)


if __name__ == "__main__":
    main()
