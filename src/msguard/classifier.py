"""Self-supervised "which machine / setting is this?" classifier, used only as an embedding.

The strongest DCASE Task 2 systems train a network to tell apart the normal sounds of different
machine types and operating settings (attributes in the file names); a faulty machine then lands
away from its own class in the learned embedding, and kNN distance to normal training clips is the
anomaly score. No anomalous clip is used anywhere.

Input: 64-frame (~2 s) crops of the 128-band log-mel; small CNN; embedding = global-average-pooled
last conv features (256-d). A clip's embedding is the mean over overlapping crops, L2-normalised.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

CROP = 64


def _conv(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.MaxPool2d(2))


class CropCNN(nn.Module):
    def __init__(self, n_classes: int, width: int = 32) -> None:
        super().__init__()
        self.body = nn.Sequential(_conv(1, width), _conv(width, 2 * width), _conv(2 * width, 4 * width),
                                  _conv(4 * width, 8 * width))
        self.head = nn.Linear(8 * width, n_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:          # x [B, 128, CROP]
        return self.body(x[:, None]).mean((2, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))


def train_classifier(logmels: list[np.ndarray], labels: np.ndarray, epochs: int = 40, batch: int = 64,
                     lr: float = 1e-3, seed: int = 0, device: str | None = None,
                     log_every: int = 10) -> tuple[CropCNN, float, float]:
    """``logmels``: per-clip [frames, 128]. Classes are balanced by sampling (target classes are tiny).
    Returns (model, input mean, input std)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    allf = np.concatenate(logmels)
    mu, sd = float(allf.mean()), float(allf.std())
    n_cls = int(labels.max()) + 1
    model = CropCNN(n_cls).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = max(1, len(logmels) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    w = 1.0 / np.bincount(labels)[labels]
    w /= w.sum()
    model.train()
    for ep in range(1, epochs + 1):
        tot, correct = 0.0, 0
        for _ in range(steps):
            pick = rng.choice(len(logmels), batch, p=w)
            crops = []
            for i in pick:
                lm = logmels[i]
                s = rng.integers(0, lm.shape[0] - CROP + 1)
                crops.append(lm[s:s + CROP].T)
            x = torch.from_numpy((np.stack(crops) - mu) / sd).float().to(device)
            y = torch.from_numpy(labels[pick]).long().to(device)
            out = model(x)
            loss = nn.functional.cross_entropy(out, y, label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            correct += int((out.argmax(1) == y).sum())
        if log_every and (ep % log_every == 0 or ep == 1):
            print(f"    epoch {ep:3d}/{epochs}  loss {tot / steps:.3f}  crop acc {correct / (steps * batch):.3f}",
                  flush=True)
    return model.eval(), mu, sd


@torch.no_grad()
def clip_embedding(model: CropCNN, lm: np.ndarray, mu: float, sd: float, hop: int = 16) -> np.ndarray:
    device = next(model.parameters()).device
    starts = range(0, lm.shape[0] - CROP + 1, hop)
    x = torch.from_numpy((np.stack([lm[s:s + CROP].T for s in starts]) - mu) / sd).float().to(device)
    e = model.embed(x).mean(0)
    return (e / e.norm().clamp_min(1e-8)).cpu().numpy()
