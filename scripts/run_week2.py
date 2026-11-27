"""Week 2: kNN on clip embeddings + per-site vs global alarm thresholds with a target false-alarm rate.

For each machine, the normal TRAIN clips of every site (machine, domain) are split at random into
  * a memory bank for the kNN scorer, and
  * held-out normal CALIBRATION clips (default: 200 of 990 source clips, 5 of 10 target clips).
Thresholds are set on the calibration scores and judged on the TEST clips:
  factory_global  one threshold for all sites pooled (all machines, both domains)
  machine_global  one threshold per machine (both domains pooled)
  site_conformal  per-site split-conformal threshold (inf = "cannot certify alpha with this many clips")
  site_naive      per-site empirical (1-alpha) quantile, the usual uncertified choice
FAR = share of a site's normal test clips that alarm; miss = share of its anomalous test clips that don't.
The split is repeated over several seeds because the conformal guarantee is an average over splits.

Usage:
    python scripts/run_week2.py fan valve bearing
    python scripts/run_week2.py fan valve bearing --embedding ast     # data/embeddings/<m>_ast.npz
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msguard.conformal import conformal_threshold, false_alarm_rate, miss_rate  # noqa: E402
from msguard.dcase import list_clips  # noqa: E402
from msguard.knn import DomainKNN, logmel_stats_embedding  # noqa: E402
from msguard.metrics import dcase_section_metrics, harmonic_mean  # noqa: E402

METHODS = ["factory_global", "machine_global", "site_conformal", "site_naive"]


def load_embeddings(machine: str, clips, name: str) -> np.ndarray:
    if "+" in name:      # "melx+clf_s0": each block standardised on this machine's TRAIN clips, scaled to equal weight
        tr = np.array([c.split == "train" for c in clips])
        blocks = []
        for part in name.split("+"):
            e = load_embeddings(machine, clips, part)
            e = (e - e[tr].mean(0)) / (e[tr].std(0) + 1e-6)
            blocks.append(e / np.sqrt(e.shape[1]))
        return np.concatenate(blocks, axis=1)
    names = np.array([str(c.path.relative_to(ROOT / "data" / "raw")) for c in clips])
    if name == "logmel":
        z = np.load(ROOT / "data" / "features" / f"{machine}_logmel.npz")
        if not np.array_equal(z["names"], names):
            raise SystemExit(f"feature cache for {machine} is stale: rerun scripts/run_ae_baseline.py")
        v, o = z["vectors"], z["offsets"]
        return np.stack([logmel_stats_embedding(v[o[i]:o[i + 1]]) for i in range(len(clips))])
    base, _, layer = name.partition("_L")          # e.g. "ast_L6" -> layer 6 of data/embeddings/<m>_ast.npz
    z = np.load(ROOT / "data" / "embeddings" / f"{machine}_{base}.npz")
    idx = {n: i for i, n in enumerate(z["names"])}
    emb = z["layers"][:, int(layer)] if layer else z["emb"]
    return emb[[idx[n] for n in names]]


def load_calib_mask(machine: str, clips, name: str) -> np.ndarray:
    """Clips allowed for calibration: those no part of the embedding was trained on (all, if none trained)."""
    mask = np.ones(len(clips), dtype=bool)
    names = np.array([str(c.path.relative_to(ROOT / "data" / "raw")) for c in clips])
    for part in name.split("+"):
        f = ROOT / "data" / "embeddings" / f"{machine}_{part.partition('_L')[0]}.npz"
        if f.exists():
            z = np.load(f)
            if "calib" in z.files:
                idx = {n: i for i, n in enumerate(z["names"])}
                mask &= z["calib"][[idx[n] for n in names]]
    return mask


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("machines", nargs="+")
    ap.add_argument("--embedding", default="logmel")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--n-cal-source", type=int, default=200)
    ap.add_argument("--n-cal-target", type=int, default=5)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.1, 0.2])
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args()
    out_dir = ROOT / "results" / "week2"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = {}
    for m in args.machines:
        clips = list_clips(ROOT / "data" / "raw", m)
        data[m] = (clips, load_embeddings(m, clips, args.embedding))

    # 1) detection quality with ALL normal train clips in the bank (comparable to the AE baseline)
    auc_rows, allv = [], []
    for m, (clips, emb) in data.items():
        banks = {d: emb[[i for i, c in enumerate(clips) if c.split == "train" and c.domain == d]]
                 for d in ("source", "target")}
        test = [i for i, c in enumerate(clips) if c.split == "test"]
        s = DomainKNN(args.k).fit(banks).score(emb[test])
        met = dcase_section_metrics(s, np.array([clips[i].anomaly for i in test]),
                                    np.array([clips[i].domain for i in test]))
        auc_rows.append({"machine": m, **met})
        allv += list(met.values())
        print(f"{m:8s} " + "  ".join(f"{a} {b:.3f}" for a, b in met.items()))
    print(f"harmonic mean: {harmonic_mean(allv):.4f}\n")
    with open(out_dir / f"{args.embedding}_auc.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["machine", "auc_source", "auc_target", "pauc"])
        w.writeheader()
        w.writerows({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in auc_rows)

    # 2) thresholds: repeated random bank/calibration splits
    rows = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        cal, test_n, test_a = {}, {}, {}
        for m, (clips, emb) in data.items():
            banks = {}
            for d, n_cal in (("source", args.n_cal_source), ("target", args.n_cal_target)):
                tr = rng.permutation([i for i, c in enumerate(clips)
                                      if c.split == "train" and c.domain == d and c.anomaly == 0])
                banks[d], cal[(m, d)] = tr[n_cal:], tr[:n_cal]
            knn = DomainKNN(args.k).fit({d: emb[b] for d, b in banks.items()})
            for d in ("source", "target"):
                cal[(m, d)] = knn.score(emb[cal[(m, d)]])
                for store, a in ((test_n, 0), (test_a, 1)):
                    idx = [i for i, c in enumerate(clips) if c.split == "test" and c.domain == d and c.anomaly == a]
                    store[(m, d)] = knn.score(emb[idx])
        for alpha in args.alphas:
            fac = conformal_threshold(np.concatenate(list(cal.values())), alpha)
            mach = {m: conformal_threshold(np.concatenate([cal[(m, d)] for d in ("source", "target")]), alpha)
                    for m in data}
            for site, c in cal.items():
                thr = {"factory_global": fac, "machine_global": mach[site[0]],
                       "site_conformal": conformal_threshold(c, alpha),
                       "site_naive": float(np.quantile(c, 1 - alpha))}
                for meth, t in thr.items():
                    rows.append({"seed": seed, "alpha": alpha, "method": meth, "machine": site[0],
                                 "domain": site[1], "n_cal": len(c), "certified": int(math.isfinite(t)),
                                 "far": false_alarm_rate(test_n[site], t), "miss": miss_rate(test_a[site], t)})
    with open(out_dir / f"{args.embedding}_thresholds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # 3) summary: mean FAR per site over seeds (the quantity the guarantee is about)
    sites = list(cal)
    for alpha in args.alphas:
        print(f"alpha = {alpha}: mean false-alarm rate per site over {args.seeds} splits (target <= {alpha})")
        print(f"  {'method':15s}" + "".join(f"{m[:7] + '/' + d[:3]:>13s}" for m, d in sites)
              + f"{'worst':>8s}{'miss':>7s}")
        for meth in METHODS:
            r = [x for x in rows if x["alpha"] == alpha and x["method"] == meth]
            far = [np.mean([x["far"] for x in r if (x["machine"], x["domain"]) == s]) for s in sites]
            cert = [np.mean([x["certified"] for x in r if (x["machine"], x["domain"]) == s]) for s in sites]
            cells = "".join(f"{f:13.3f}" if c == 1 else f"{'no cert':>13s}" for f, c in zip(far, cert))
            print(f"  {meth:15s}{cells}{max(far):8.3f}{np.mean([x['miss'] for x in r]):7.3f}")
        print()
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
