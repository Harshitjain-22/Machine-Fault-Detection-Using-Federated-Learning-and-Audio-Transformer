"""DCASE Task 2 evaluation metrics.

For each section: AUC for each domain uses that domain's NORMAL test clips plus ALL anomalous test
clips of the section; pAUC (max FPR 0.1) uses all test clips. The official baseline computes both
with ``sklearn.metrics.roc_auc_score`` (pAUC with ``max_fpr``, i.e. McClish-standardised).
The official score is the harmonic mean over machine types, sections and domains.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import hmean
from sklearn.metrics import roc_auc_score

MAX_FPR = 0.1


def dcase_section_metrics(scores: np.ndarray, anomaly: np.ndarray, domain: np.ndarray) -> dict[str, float]:
    scores, anomaly, domain = map(np.asarray, (scores, anomaly, domain))
    out = {}
    for d in ("source", "target"):
        keep = (domain == d) | (anomaly == 1)
        if (anomaly[keep] == 0).any() and (anomaly[keep] == 1).any():
            out[f"auc_{d}"] = float(roc_auc_score(anomaly[keep], scores[keep]))
    out["pauc"] = float(roc_auc_score(anomaly, scores, max_fpr=MAX_FPR))
    return out


def harmonic_mean(values: list[float]) -> float:
    v = [x for x in values if np.isfinite(x)]
    return float(hmean(v)) if v else float("nan")
