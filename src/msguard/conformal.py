"""Split-conformal alarm thresholds with a guaranteed false-alarm rate, per site.

Setting: an anomaly detector gives each audio clip a score (higher = more unusual). For one site
(machine type, unit, recording condition) we hold out ``n`` NORMAL calibration clips with scores
s_1..s_n. Alarm on a new clip when its score exceeds

    t = the k-th smallest calibration score,   k = ceil((n + 1) * (1 - alpha)).

If the new healthy clip's score is exchangeable with the calibration scores (same site, same
conditions), then

    P(false alarm) = P(score > t) <= alpha.

The guarantee is marginal over the random calibration set, and it needs k <= n, i.e.
``n >= ceil(1/alpha) - 1``. With fewer clips no finite threshold certifies ``alpha``: we return
``inf`` (never alarm), so the caller must report this instead of silently using a weaker threshold.
The smallest certifiable alpha for n clips is 1 / (n + 1).
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping

import numpy as np


def conformal_rank(n: int, alpha: float) -> int:
    """Rank k (1-based) of the calibration score used as threshold. May exceed n."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if n < 0:
        raise ValueError("n must be >= 0")
    # small epsilon guards against float error, e.g. (19 + 1) * 0.95 = 19.000000000000004
    return math.ceil((n + 1) * (1.0 - alpha) - 1e-9)


def min_certifiable_alpha(n: int) -> float:
    """Smallest false-alarm rate a split-conformal threshold can guarantee with ``n`` clips."""
    return 1.0 / (n + 1)


def min_calibration_size(alpha: float) -> int:
    """Smallest number of normal calibration clips that gives a finite threshold for ``alpha``."""
    n = 0
    while conformal_rank(n, alpha) > n:
        n += 1
    return n


def conformal_threshold(cal_scores: np.ndarray, alpha: float) -> float:
    """Alarm threshold from normal calibration scores; ``inf`` if ``alpha`` is not certifiable."""
    s = np.sort(np.asarray(cal_scores, dtype=float).ravel())
    if np.isnan(s).any():
        raise ValueError("calibration scores contain NaN")
    k = conformal_rank(len(s), alpha)
    return float(s[k - 1]) if k <= len(s) else math.inf


def site_thresholds(cal_scores_by_site: Mapping[Hashable, np.ndarray], alpha: float
                    ) -> dict[Hashable, dict[str, float | int | bool]]:
    """Per-site thresholds plus what each site can actually guarantee."""
    out = {}
    for site, scores in cal_scores_by_site.items():
        n = int(np.asarray(scores).size)
        t = conformal_threshold(scores, alpha)
        out[site] = {"threshold": t, "n_cal": n, "certified": math.isfinite(t),
                     "min_certifiable_alpha": min_certifiable_alpha(n)}
    return out


def global_threshold(cal_scores_by_site: Mapping[Hashable, np.ndarray], alpha: float) -> float:
    """One threshold from all sites pooled (the baseline that can break per site)."""
    pooled = np.concatenate([np.asarray(s, dtype=float).ravel() for s in cal_scores_by_site.values()])
    return conformal_threshold(pooled, alpha)


def false_alarm_rate(normal_scores: np.ndarray, threshold: float) -> float:
    """Fraction of NORMAL clips that would raise an alarm (score > threshold)."""
    s = np.asarray(normal_scores, dtype=float).ravel()
    return float(np.mean(s > threshold)) if s.size else math.nan


def miss_rate(anomalous_scores: np.ndarray, threshold: float) -> float:
    """Fraction of ANOMALOUS clips that would NOT raise an alarm."""
    s = np.asarray(anomalous_scores, dtype=float).ravel()
    return float(np.mean(s <= threshold)) if s.size else math.nan


def scaled_pooled_thresholds(cal_scores_by_site: Mapping[Hashable, np.ndarray], alpha: float,
                             group_of=lambda site: site[0]) -> dict[Hashable, float]:
    """Borrow calibration clips across sites to reach small alpha with few clips per site.

    Distribution-free, a site with n clips cannot certify alpha < 1/(n+1) (10 target clips -> ~9%).
    To go lower we ADD an assumption (a "scale family"): within a group (e.g. one machine type), the
    normal scores of every site are the same random variable times a site-specific scale,
    score = scale_site * Z. Each site's scores are divided by their own median (the scale estimate),
    pooled over the group, and one split-conformal quantile q of the pooled, scale-free scores is used:
    threshold_site = q * median_site. With known scales this is exact for every site; with medians
    estimated from few clips it is approximate, and a drift check on the scale-free scores is the
    guard that the assumption still holds. Sites whose median is not positive fall back to inf.
    """
    scale = {s: float(np.median(c)) for s, c in cal_scores_by_site.items()}
    groups: dict[Hashable, list] = {}
    for s in cal_scores_by_site:
        groups.setdefault(group_of(s), []).append(s)
    out = {}
    for g, sites in groups.items():
        pooled = np.concatenate([np.asarray(cal_scores_by_site[s], dtype=float) / scale[s]
                                 for s in sites if scale[s] > 0])
        q = conformal_threshold(pooled, alpha)
        for s in sites:
            out[s] = q * scale[s] if scale[s] > 0 else math.inf
    return out
