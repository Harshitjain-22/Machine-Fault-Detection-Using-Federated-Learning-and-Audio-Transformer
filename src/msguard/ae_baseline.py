"""Dense autoencoder anomaly detector, following the DCASE Task 2 AE baseline.

Architecture (DCASE baseline): 640 -> [128 x4] -> 8 -> [128 x4] -> 640, each hidden layer
Linear + BatchNorm + ReLU. Trained with MSE on normal frame vectors only (Adam, lr 1e-3, batch 256).
Anomaly score of a clip = mean reconstruction MSE over its frame vectors.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _block(i: int, o: int) -> list[nn.Module]:
    return [nn.Linear(i, o), nn.BatchNorm1d(o), nn.ReLU()]


class DenseAE(nn.Module):
    def __init__(self, dim: int = 640, hidden: int = 128, bottleneck: int = 8, layers: int = 4) -> None:
        super().__init__()
        enc = _block(dim, hidden) + sum((_block(hidden, hidden) for _ in range(layers - 1)), [])
        enc += _block(hidden, bottleneck)
        dec = _block(bottleneck, hidden) + sum((_block(hidden, hidden) for _ in range(layers - 1)), [])
        self.net = nn.Sequential(*enc, *dec, nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_ae(x: np.ndarray, epochs: int = 100, batch: int = 256, lr: float = 1e-3, seed: int = 0,
             device: str | None = None, log_every: int = 10) -> DenseAE:
    """Train on normal frame vectors ``x`` [n, 640]."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = DenseAE(x.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    data = torch.from_numpy(x)
    model.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(data), generator=gen)
        total = 0.0
        for i in range(0, len(data) - batch + 1, batch):     # drop the last partial batch (BatchNorm)
            b = data[perm[i:i + batch]].to(device, non_blocking=True)
            loss = nn.functional.mse_loss(model(b), b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(b)
        if log_every and (ep % log_every == 0 or ep == 1):
            print(f"    epoch {ep:3d}/{epochs}  train MSE {total / max(1, (len(data) // batch) * batch):.3f}",
                  flush=True)
    return model.eval()


@torch.no_grad()
def clip_score(model: DenseAE, vectors: np.ndarray) -> float:
    device = next(model.parameters()).device
    v = torch.from_numpy(vectors).to(device)
    return float(((model(v) - v) ** 2).mean())
