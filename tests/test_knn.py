import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msguard.knn import DomainKNN, logmel_stats_embedding  # noqa: E402


def test_domain_knn_uses_closest_domain_bank():
    rng = np.random.default_rng(0)
    src = rng.normal(0, 1, (200, 4))
    tgt = rng.normal(5, 1, (5, 4))
    knn = DomainKNN(k=1).fit({"source": src, "target": tgt})
    near_tgt = np.full((1, 4), 5.0)
    far_away = np.full((1, 4), -8.0)
    assert knn.score(near_tgt)[0] < knn.score(far_away)[0]
    assert knn.score(src[:3]).max() < 1e-6          # bank members have distance 0


def test_logmel_stats_embedding_shape():
    v = np.random.default_rng(0).normal(size=(30, 640)).astype(np.float32)
    assert logmel_stats_embedding(v).shape == (256,)


def test_loo_calibration_keeps_false_alarm_guarantee():
    """Full-conformal LOO for 1-NN: average FAR over many draws stays <= alpha with only 10 target clips."""
    from msguard.conformal import conformal_threshold, false_alarm_rate
    rng = np.random.default_rng(1)
    src = rng.normal(0, 1, (300, 3))
    alpha, fars = 0.1, []
    for _ in range(1500):
        tgt = rng.normal(3, 1, (10, 3))
        knn = DomainKNN(k=1, norm_from="source").fit({"source": src, "target": tgt})
        t = conformal_threshold(knn.loo_scores("target"), alpha)
        assert np.isfinite(t)                          # 10 clips certify alpha = 0.1
        fars.append(false_alarm_rate(knn.score(rng.normal(3, 1, (20, 3))), t))
    assert np.mean(fars) <= alpha + 0.01


def test_loo_scores_exclude_self():
    rng = np.random.default_rng(2)
    knn = DomainKNN(k=1).fit({"source": rng.normal(size=(50, 4))})
    assert (knn.loo_scores("source") > 0).all()
