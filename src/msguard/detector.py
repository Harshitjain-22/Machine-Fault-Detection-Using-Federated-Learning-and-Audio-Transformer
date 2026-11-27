"""A saved, ready-to-use detector for one machine type: clip in -> score, p-value, alarm with a guarantee.

Built from the normal TRAIN clips only:
  * features: ``melx`` log-mel statistics (no trained network, so every train clip may calibrate);
  * scorer: domain-aware 1-NN distance (one memory bank per domain);
  * calibration: leave-one-out scores of every train clip of each site (machine, domain) - valid
    full conformal for 1-NN, so the alarm threshold for a target false-alarm rate alpha holds per site;
  * below the distribution-free limit 1/(n+1) (10 target clips -> ~9%), an optional threshold that
    borrows across sites under the scale-family assumption (clearly marked as assumption-based).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .conformal import conformal_threshold, min_certifiable_alpha, scaled_pooled_thresholds
from .dcase import list_clips
from .features import load_wav, melx_embedding
from .knn import DomainKNN

DOMAINS = ("source", "target")


@dataclass
class Verdict:
    score: float
    p_value: float              # conformal p-value: share of calibration clips at least as unusual
    threshold: float
    alarm: bool
    certified: bool             # True = distribution-free guarantee; False = assumption-based or none
    method: str
    n_cal: int
    min_alpha: float


@dataclass
class MachineDetector:
    machine: str
    knn: DomainKNN
    cal: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def build(cls, raw_dir: Path, machine: str, embeddings: np.ndarray | None = None) -> "MachineDetector":
        clips = list_clips(raw_dir, machine)
        idx = {d: [i for i, c in enumerate(clips) if c.split == "train" and c.domain == d and c.anomaly == 0]
               for d in DOMAINS}
        if embeddings is None:
            embeddings = np.stack([melx_embedding(load_wav(clips[i].path)) for d in DOMAINS for i in idx[d]])
            banks, k = {}, 0
            for d in DOMAINS:
                banks[d], k = embeddings[k:k + len(idx[d])], k + len(idx[d])
        else:
            banks = {d: embeddings[idx[d]] for d in DOMAINS}
        knn = DomainKNN(1, "source").fit(banks)
        return cls(machine, knn, {d: knn.loo_scores(d) for d in DOMAINS})

    def save(self, path: Path) -> None:
        np.savez(path, machine=self.machine, mu=self.knn.mu, sd=self.knn.sd,
                 **{f"bank_{d}": b for d, b in self.knn.banks.items()},
                 **{f"cal_{d}": c for d, c in self.cal.items()})

    @classmethod
    def load(cls, path: Path) -> "MachineDetector":
        z = np.load(path)
        knn = DomainKNN(1, "source")
        knn.mu, knn.sd = z["mu"], z["sd"]
        knn.banks = {d: z[f"bank_{d}"] for d in DOMAINS}
        knn.scale = {d: 1.0 for d in DOMAINS}
        return cls(str(z["machine"]), knn, {d: z[f"cal_{d}"] for d in DOMAINS})

    def score_embedding(self, emb: np.ndarray) -> float:
        return float(self.knn.score(emb[None])[0])

    def threshold(self, domain: str, alpha: float, borrow: bool = True) -> tuple[float, bool, str]:
        t = conformal_threshold(self.cal[domain], alpha)
        if math.isfinite(t):
            return t, True, "per-site conformal (distribution-free)"
        if borrow:
            tb = scaled_pooled_thresholds({(self.machine, d): c for d, c in self.cal.items()}, alpha)
            return tb[(self.machine, domain)], False, "borrowed from other domain (scale-family assumption)"
        return math.inf, False, "not certifiable with this many clips"

    def judge(self, emb: np.ndarray, domain: str, alpha: float, borrow: bool = True) -> Verdict:
        s = self.score_embedding(emb)
        cal = self.cal[domain]
        p = (1 + int((cal >= s).sum())) / (len(cal) + 1)
        t, cert, method = self.threshold(domain, alpha, borrow)
        return Verdict(s, p, t, bool(s > t), cert, method, len(cal), min_certifiable_alpha(len(cal)))
