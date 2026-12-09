import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msguard.detector import MachineDetector  # noqa: E402
from msguard.knn import DomainKNN  # noqa: E402


def _det(rng):
    knn = DomainKNN(1, "source").fit({"source": rng.normal(0, 1, (300, 4)), "target": rng.normal(3, 1, (10, 4))})
    return MachineDetector("toy", knn, {d: knn.loo_scores(d) for d in ("source", "target")})


def test_judge_and_save_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    det = _det(rng)
    v = det.judge(np.full(4, 9.0), "source", 0.1)
    assert v.alarm and v.certified and v.p_value < 0.01
    det.save(tmp_path / "toy.npz")
    det2 = MachineDetector.load(tmp_path / "toy.npz")
    x = rng.normal(0, 1, 4)
    assert abs(det.score_embedding(x) - det2.score_embedding(x)) < 1e-9


def test_target_small_alpha_needs_borrowing():
    det = _det(np.random.default_rng(1))
    t, cert, _ = det.threshold("target", 0.03, borrow=False)
    assert not np.isfinite(t) and not cert                  # 10 clips cannot certify 3%
    t, cert, method = det.threshold("target", 0.03, borrow=True)
    assert np.isfinite(t) and not cert and "assumption" in method
