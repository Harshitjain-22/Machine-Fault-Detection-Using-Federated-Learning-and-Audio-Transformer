"""Clip embeddings + nearest-neighbour anomaly scores (the DCASE 2023+ "kNN on embeddings" recipe).

A clip is turned into one vector (an embedding). The anomaly score of a test clip is its distance
to the closest NORMAL training clip. Because the target domain has only ~10 normal clips, we keep a
separate memory bank per domain and take the smaller distance (as in DCASE 2023 kNN baselines), so a
target clip is not penalised just for being far from the many source clips.
"""

from __future__ import annotations

import numpy as np

from .features import N_MELS


def logmel_stats_embedding(frame_vectors: np.ndarray) -> np.ndarray:
    """Clip embedding from cached stacked log-mel vectors [T, FRAMES*N_MELS]:
    mean and std over time of the log-mel frames (first N_MELS dims of each stacked vector)."""
    lm = frame_vectors[:, :N_MELS]
    return np.concatenate([lm.mean(0), lm.std(0)]).astype(np.float32)


def _min_dist(bank: np.ndarray, query: np.ndarray, k: int) -> np.ndarray:
    d2 = (query ** 2).sum(1)[:, None] + (bank ** 2).sum(1)[None, :] - 2.0 * query @ bank.T
    d = np.sqrt(np.maximum(d2, 0.0))
    k = min(k, bank.shape[0])
    return np.sort(d, axis=1)[:, :k].mean(1)


def _own_loo(b: np.ndarray) -> np.ndarray:
    d2 = (b ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2.0 * b @ b.T
    np.fill_diagonal(d2, np.inf)
    return np.sqrt(np.maximum(d2, 0.0)).min(1)


def _local(bank: np.ndarray, query: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """min over bank clips j of dist(query, j) / scale_j (scale = j's own 1-NN distance)."""
    d2 = (query ** 2).sum(1)[:, None] + (bank ** 2).sum(1)[None, :] - 2.0 * query @ bank.T
    return (np.sqrt(np.maximum(d2, 0.0)) / scale[None, :]).min(1)


class DomainKNN:
    """kNN scorer with one memory bank per domain; score = min over domains of mean k-NN distance."""

    def __init__(self, k: int = 1, norm_from: str | None = None, density: bool | str = False) -> None:
        """``norm_from``: domain whose bank sets the feature standardisation (None = all banks).
        ``density``: divide each bank's distances by that bank's median leave-one-out 1-NN distance, so a
        sparse bank (10 target clips) and a dense one (990 source clips) give comparable scores.
        ``density="local"``: divide the distance to the nearest bank clip by THAT clip's own leave-one-out
        1-NN distance (LOF-style), so normal clips from rare, sparsely sampled operating settings are not
        flagged just for being rare. Needs k = 1.
        ``density="size"``: divide each bank by the median 1-NN distance of a same-size random subset of the
        ``norm_from`` bank (corrects only for bank size)."""
        self.k = k
        self.norm_from = norm_from
        self.density = density
        self.banks: dict[str, np.ndarray] = {}

    def fit(self, banks: dict[str, np.ndarray]) -> "DomainKNN":
        ref = banks[self.norm_from] if self.norm_from else np.concatenate([b for b in banks.values() if len(b)])
        self.mu = ref.mean(0)
        self.sd = ref.std(0) + 1e-6
        self.banks = {d: (b - self.mu) / self.sd for d, b in banks.items() if len(b)}
        self.scale = {d: (float(np.median(_own_loo(b))) if self.density is True and len(b) > 1 else 1.0)
                      for d, b in self.banks.items()}
        if self.density == "size":
            # sample-size-matched scale: every bank is divided by the median 1-NN distance that a bank of
            # the SAME SIZE drawn from the reference (norm_from) bank has. This corrects for a bank being
            # small (10 clips are naturally far apart) without rewarding a bank for covering many settings.
            ref_b = self.banks[self.norm_from]
            rng = np.random.default_rng(0)
            self.scale = {}
            for d, b in self.banks.items():
                if len(b) >= len(ref_b) or len(b) < 2:
                    self.scale[d] = float(np.median(_own_loo(ref_b)))
                else:
                    self.scale[d] = float(np.mean([np.median(_own_loo(ref_b[rng.choice(len(ref_b), len(b), replace=False)]))
                                                   for _ in range(50)]))
        if self.density == "local":
            if self.k != 1:
                raise ValueError("local density needs k = 1")
            self.local = {d: np.maximum(_own_loo(b), 1e-8) if len(b) > 1 else np.ones(len(b))
                          for d, b in self.banks.items()}
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        z = (np.asarray(x, dtype=np.float64) - self.mu) / self.sd
        if self.density == "local":
            return np.min([_local(b, z, self.local[d]) for d, b in self.banks.items()], axis=0)
        return np.min([_min_dist(b, z, self.k) / self.scale[d] for d, b in self.banks.items()], axis=0)

    def loo_scores(self, domain: str) -> np.ndarray:
        """Leave-one-out score of every member of ``domain``'s bank: distance to its nearest OTHER
        member, min with the other domains' banks (k = 1 only).

        Calibration with these scores is valid full conformal for a 1-NN score: in the symmetric
        "score each of the n+1 clips against the other n" construction, a calibration clip may also be
        near the test clip, so its symmetric score is <= its LOO score, while the test clip's score is
        exactly ``score``. LOO calibration scores are therefore never smaller, the threshold never lower,
        and P(false alarm) <= alpha still holds - while every train clip serves as both memory and
        calibration (no split). Exact when the standardisation does not depend on ``domain``'s bank
        (use ``norm_from`` = another domain); otherwise approximate to O(1/n). With ``density`` the bank's
        scale also depends on the calibration clip, so validity is approximate to O(1/n) as well.
        """
        if self.k != 1:
            raise ValueError("loo_scores needs k = 1")
        b = self.banks[domain]
        if self.density == "local":          # approximate: the neighbour's own scale may involve this clip
            d2 = (b ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2.0 * b @ b.T
            np.fill_diagonal(d2, np.inf)
            own = (np.sqrt(np.maximum(d2, 0.0)) / self.local[domain][None, :]).min(1)
            others = [_local(o, b, self.local[d]) for d, o in self.banks.items() if d != domain]
            return np.min([own, *others], axis=0)
        own = _own_loo(b) / self.scale[domain]
        others = [_min_dist(o, b, 1) / self.scale[d] for d, o in self.banks.items() if d != domain]
        return np.min([own, *others], axis=0)
