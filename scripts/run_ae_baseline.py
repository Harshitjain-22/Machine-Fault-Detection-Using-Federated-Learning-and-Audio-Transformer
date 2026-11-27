"""Week 1: reproduce the DCASE autoencoder baseline on downloaded machine types.

For each machine: log-mel features (cached in data/features/), AE trained on all normal TRAIN clips
(990 source + 10 target), scores on the test clips, DCASE metrics. Writes
results/ae_baseline/<machine>_scores.csv and results/ae_baseline/summary.csv.

Usage:
    python scripts/run_ae_baseline.py fan valve bearing
    python scripts/run_ae_baseline.py fan --epochs 20      # quicker check
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msguard.ae_baseline import clip_score, train_ae  # noqa: E402
from msguard.dcase import list_clips  # noqa: E402
from msguard.features import clip_vectors  # noqa: E402
from msguard.metrics import dcase_section_metrics, harmonic_mean  # noqa: E402


def features(machine: str, clips) -> tuple[np.ndarray, np.ndarray]:
    """All clip vectors concatenated + offsets, cached as data/features/<machine>_logmel.npz."""
    cache = ROOT / "data" / "features" / f"{machine}_logmel.npz"
    names = np.array([str(c.path.relative_to(ROOT / "data" / "raw")) for c in clips])
    if cache.exists():
        z = np.load(cache)
        if np.array_equal(z["names"], names):
            return z["vectors"], z["offsets"]
    t0 = time.perf_counter()
    vecs = [clip_vectors(c.path) for c in clips]
    offsets = np.cumsum([0] + [len(v) for v in vecs])
    vectors = np.concatenate(vecs).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, vectors=vectors, offsets=offsets, names=names)
    print(f"  features: {len(clips)} clips in {time.perf_counter() - t0:.0f} s -> {cache.name}")
    return vectors, offsets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("machines", nargs="+")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = ROOT / "results" / "ae_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in args.machines:
        print(f"== {m}")
        clips = list_clips(ROOT / "data" / "raw", m)
        vectors, offsets = features(m, clips)
        train_idx = [i for i, c in enumerate(clips) if c.split == "train" and c.anomaly == 0]
        test_idx = [i for i, c in enumerate(clips) if c.split == "test"]
        print(f"  clips: {len(train_idx)} train normal "
              f"({sum(clips[i].domain == 'target' for i in train_idx)} target), {len(test_idx)} test")
        x_train = np.concatenate([vectors[offsets[i]:offsets[i + 1]] for i in train_idx])
        t0 = time.perf_counter()
        model = train_ae(x_train, epochs=args.epochs, seed=args.seed)
        print(f"  trained on {len(x_train)} vectors in {time.perf_counter() - t0:.0f} s")
        scores = np.array([clip_score(model, vectors[offsets[i]:offsets[i + 1]]) for i in test_idx])
        an = np.array([clips[i].anomaly for i in test_idx])
        dom = np.array([clips[i].domain for i in test_idx])
        with open(out_dir / f"{m}_scores.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "section", "domain", "anomaly", "score"])
            for i, s in zip(test_idx, scores):
                c = clips[i]
                w.writerow([c.path.name, c.section, c.domain, c.anomaly, f"{s:.6f}"])
        for sec in sorted({clips[i].section for i in test_idx}):
            k = np.array([clips[i].section == sec for i in test_idx])
            met = dcase_section_metrics(scores[k], an[k], dom[k])
            rows.append({"machine": m, "section": sec, **met})
            print("  section " + sec + ": " + ", ".join(f"{a} {b:.3f}" for a, b in met.items()))
    keys = ["auc_source", "auc_target", "pauc"]
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["machine", "section"] + keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, "")) for k in w.fieldnames})
    allv = [r[k] for r in rows for k in keys if k in r]
    print(f"\nharmonic mean over machines/sections/domains (AUC_s, AUC_t, pAUC): {harmonic_mean(allv):.4f}")
    print(f"wrote {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
