import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msguard.conformal import (conformal_rank, conformal_threshold, false_alarm_rate, global_threshold,  # noqa: E402
                               min_calibration_size, min_certifiable_alpha, miss_rate, site_thresholds)


def test_rank_and_minimum_sizes():
    assert conformal_rank(19, 0.05) == 19          # n=19 is exactly enough for alpha=0.05
    assert min_calibration_size(0.05) == 19
    assert min_calibration_size(0.1) == 9
    assert min_certifiable_alpha(10) == pytest.approx(1 / 11)
    with pytest.raises(ValueError):
        conformal_rank(10, 0.0)


def test_too_few_clips_gives_no_threshold():
    # DCASE-like target domain: 10 normal clips cannot certify a 5% false-alarm rate
    assert conformal_threshold(np.arange(10.0), 0.05) == math.inf
    assert math.isfinite(conformal_threshold(np.arange(10.0), 0.1))


def test_false_alarm_guarantee_holds_on_average():
    # exchangeable normal scores: average realised FAR over many calibration draws must be <= alpha
    rng = np.random.default_rng(0)
    alpha, n, fars = 0.1, 50, []
    for _ in range(2000):
        t = conformal_threshold(rng.normal(size=n), alpha)
        fars.append(false_alarm_rate(rng.normal(size=500), t))
    mean_far = float(np.mean(fars))
    assert mean_far <= alpha + 0.005
    assert mean_far >= alpha - 1 / (n + 1) - 0.01   # and not wastefully conservative


def test_global_threshold_breaks_per_site_but_per_site_does_not():
    # two sites with different normal score levels (e.g. a noisy and a quiet machine).
    # The guarantee is marginal (on average over calibration draws), so average over many draws.
    rng = np.random.default_rng(1)
    alpha, mu = 0.1, {"quiet": 0.0, "noisy": 2.0}
    far_global = {s: [] for s in mu}
    far_site = {s: [] for s in mu}
    for _ in range(300):
        cal = {s: rng.normal(m, 1, 200) for s, m in mu.items()}
        test = {s: rng.normal(m, 1, 2000) for s, m in mu.items()}
        g = global_threshold(cal, alpha)
        per = site_thresholds(cal, alpha)
        assert all(v["certified"] for v in per.values())
        for s in mu:
            far_global[s].append(false_alarm_rate(test[s], g))
            far_site[s].append(false_alarm_rate(test[s], per[s]["threshold"]))
    # pooled threshold: about 2x alpha on the noisy site, almost no alarms on the quiet one (measured 0.19 / 0.002)
    assert np.mean(far_global["noisy"]) > 1.5 * alpha
    assert np.mean(far_global["quiet"]) < 0.5 * alpha
    assert all(np.mean(f) <= alpha + 0.005 for f in far_site.values())   # per-site meets alpha


def test_miss_rate():
    assert miss_rate(np.array([1.0, 2.0, 3.0, 4.0]), 2.5) == 0.5


def test_scaled_pooled_reaches_small_alpha_with_few_target_clips():
    """Scale family: target has 10 clips (alone it can't certify 3%), pooled with a 300-clip source."""
    import numpy as np
    from msguard.conformal import conformal_threshold, false_alarm_rate, scaled_pooled_thresholds
    rng = np.random.default_rng(0)
    alpha, fars = 0.03, []
    for _ in range(400):
        cal = {("m", "source"): rng.lognormal(0, 0.3, 300), ("m", "target"): 4 * rng.lognormal(0, 0.3, 10)}
        assert conformal_threshold(cal[("m", "target")], alpha) == float("inf")
        t = scaled_pooled_thresholds(cal, alpha)[("m", "target")]
        fars.append(false_alarm_rate(4 * rng.lognormal(0, 0.3, 200), t))
    assert np.mean(fars) < 0.05            # near 3% (scale estimated from 10 clips adds a little)
