"""Week 3: honest layer choice, leave-one-out calibration, a drift check and recalibration.

A. Feature choice without test peeking: for each machine, pick the candidate embedding (e.g. an AST
   layer) that scores best on the OTHER machines (leave-one-machine-out, as in DCASE where the
   evaluation machines are new).
B. Per-site thresholds, two calibration schemes, judged on each site's normal/anomalous test clips:
     split  week 2: hold out 200 source / 5 target train clips (random, averaged over seeds)
     loo    leave-one-out full conformal for 1-NN: every train clip is memory AND calibration
            (10 target clips -> alpha = 0.1 becomes certifiable; source keeps all 990 in memory)
C. Drift check: one-sided Mann-Whitney test "new healthy clips score higher than calibration clips"
   on m new normal clips. How often does it fire per site (should be ~5% when nothing changed)?
D. Recalibration: after a drift flag, re-set the threshold on r verified-normal new clips and check
   the false-alarm rate on the remaining new normal clips.

Usage:
    python scripts/run_week3.py fan valve bearing                       # candidates: AST layers 0-12
    python scripts/run_week3.py fan valve bearing --candidates logmel melx clf_s0
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from msguard.conformal import conformal_threshold, false_alarm_rate, miss_rate, scaled_pooled_thresholds  # noqa: E402
from msguard.dcase import list_clips  # noqa: E402
from msguard.knn import DomainKNN  # noqa: E402
from msguard.metrics import dcase_section_metrics, harmonic_mean  # noqa: E402
from run_week2 import load_calib_mask, load_embeddings  # noqa: E402

DOMAINS = ("source", "target")


def idx(clips, split, domain=None, anomaly=None):
    return [i for i, c in enumerate(clips) if c.split == split and (domain is None or c.domain == domain)
            and (anomaly is None or c.anomaly == anomaly)]


DENSITY = False


def split_cand(name):
    base, _, mode = name.partition("@")
    return base, {"local": "local", "global": True, "none": False, "size": "size"}.get(mode, DENSITY)


def full_auc(clips, emb, density=None):
    banks = {d: emb[idx(clips, "train", d, 0)] for d in DOMAINS}
    t = idx(clips, "test")
    s = DomainKNN(1, "source", DENSITY if density is None else density).fit(banks).score(emb[t])
    return dcase_section_metrics(s, np.array([clips[i].anomaly for i in t]), np.array([clips[i].domain for i in t]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("machines", nargs="+")
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--candidates", nargs="+", default=[f"ast_L{L}" for L in range(13)])
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--low-alphas", type=float, nargs="+", default=[0.01, 0.03, 0.05])
    ap.add_argument("--density", action="store_true", help="density-normalised kNN scores")
    args = ap.parse_args()
    global DENSITY
    DENSITY = args.density
    rng = np.random.default_rng(0)
    clips = {m: list_clips(ROOT / "data" / "raw", m) for m in args.machines}

    # A) leave-one-machine-out layer choice
    print("A) embedding chosen on the other machines (no test peeking for the machine itself)")
    auc = {(m, L): full_auc(clips[m], load_embeddings(m, clips[m], split_cand(L)[0]), split_cand(L)[1])
           for m in args.machines for L in args.candidates}
    chosen, allv = {}, []
    for m in args.machines:
        others = [o for o in args.machines if o != m]
        chosen[m] = max(args.candidates, key=lambda L: harmonic_mean([v for o in others for v in auc[(o, L)].values()]))
        met = auc[(m, chosen[m])]
        allv += list(met.values())
        print(f"  {m:8s} {chosen[m]:>8s}: " + "  ".join(f"{a} {b:.3f}" for a, b in met.items()))
    print(f"  harmonic mean: {harmonic_mean(allv):.4f}\n")

    a = args.alpha
    print(f"B) per-site false-alarm rate on normal test clips (target <= {a}) and miss rate on anomalies")
    print(f"  {'site':16s}{'split FAR':>10s}{'split miss':>11s}{'loo n':>7s}{'loo FAR':>9s}{'loo miss':>9s}")
    drift_data = {}
    for m in args.machines:
        base, dens = split_cand(chosen[m])
        c, emb = clips[m], load_embeddings(m, clips[m], base)
        ok = load_calib_mask(m, c, base)          # clips the embedding was never trained on
        tr = {d: idx(c, "train", d, 0) for d in DOMAINS}
        calpool = {d: [i for i in tr[d] if ok[i]] for d in DOMAINS}
        # split scheme, averaged over 20 random splits
        split = {d: [] for d in DOMAINS}
        for seed in range(20):
            r = np.random.default_rng(seed)
            ncal = {"source": 200, "target": 5}
            cal_i = {d: r.permutation(calpool[d])[:ncal[d]] for d in DOMAINS}
            knn = DomainKNN(1, "source", dens).fit(
                {d: emb[np.setdiff1d(tr[d], cal_i[d])] for d in DOMAINS})
            for d in DOMAINS:
                t = conformal_threshold(knn.score(emb[cal_i[d]]), a)
                split[d].append((false_alarm_rate(knn.score(emb[idx(c, "test", d, 0)]), t),
                                 miss_rate(knn.score(emb[idx(c, "test", d, 1)]), t), math.isfinite(t)))
        # leave-one-out scheme (deterministic)
        knn = DomainKNN(1, "source", dens).fit({d: emb[tr[d]] for d in DOMAINS})
        for d in DOMAINS:
            cal = knn.loo_scores(d)[[ok[i] for i in tr[d]]]
            t = conformal_threshold(cal, a)
            sn, sa = knn.score(emb[idx(c, "test", d, 0)]), knn.score(emb[idx(c, "test", d, 1)])
            s_far, s_miss, s_ok = np.array(split[d]).T
            sf = f"{s_far.mean():10.3f}{s_miss.mean():11.3f}" if s_ok.all() else f"{'no cert':>10s}{'-':>11s}"
            lf = f"{false_alarm_rate(sn, t):9.3f}{miss_rate(sa, t):9.3f}" if math.isfinite(t) else f"{'no cert':>9s}{'-':>9s}"
            print(f"  {m + '/' + d:16s}{sf}{len(cal):7d}{lf}")
            drift_data[(m, d)] = (cal, sn, sa)
    print()

    print(f"C) drift check: share of {args.reps} random batches of m new HEALTHY clips flagged (p < 0.05)")
    ms = (10, 25, 50)
    print(f"  {'site':16s}" + "".join(f"{'m=' + str(x):>8s}" for x in ms))
    for site, (cal, sn, _) in drift_data.items():
        rates = []
        for mm in ms:
            hits = [mannwhitneyu(rng.choice(sn, mm, replace=False), cal, alternative="greater").pvalue < 0.05
                    for _ in range(args.reps if mm < len(sn) else 1)]
            rates.append(np.mean(hits))
        print(f"  {site[0] + '/' + site[1]:16s}" + "".join(f"{x:8.2f}" for x in rates))
    print()

    r_new = 25
    print(f"D) recalibrate on {r_new} verified-normal new clips; FAR on the other new normal clips "
          f"(mean over {args.reps} draws)")
    print(f"  {'site':16s}{'before':>8s}{'after':>8s}{'miss after':>11s}")
    for site, (cal, sn, sa) in drift_data.items():
        before = false_alarm_rate(sn, conformal_threshold(cal, a))
        far, miss = [], []
        for _ in range(args.reps):
            p = rng.permutation(len(sn))
            t = conformal_threshold(sn[p[:r_new]], a)
            far.append(false_alarm_rate(sn[p[r_new:]], t))
            miss.append(miss_rate(sa, t))
        print(f"  {site[0] + '/' + site[1]:16s}{before:8.3f}{np.mean(far):8.3f}{np.mean(miss):11.3f}")

    print()
    print("E) small false-alarm targets: distribution-free per site vs borrowing across sites")
    print("   site_loo        per-site leave-one-out conformal (no assumption; needs n >= 1/alpha - 1)")
    print("   machine_scaled  scale-family pooling over the two domains of a machine")
    print("   factory_scaled  scale-family pooling over every site of every machine")
    cal_all = {s: v[0] for s, v in drift_data.items()}
    sites = list(drift_data)
    for la in args.low_alphas:
        thr = {"site_loo": {s: conformal_threshold(c, la) for s, c in cal_all.items()},
               "machine_scaled": scaled_pooled_thresholds(cal_all, la),
               "factory_scaled": scaled_pooled_thresholds(cal_all, la, group_of=lambda s: 0)}
        print(f"  alpha = {la}: false-alarm rate per site (cert = no finite threshold possible)")
        print(f"  {'method':16s}{'worst FAR':>10s}{'mean FAR':>9s}{'mean miss':>10s}  sites over 1.5*alpha")
        for meth, t in thr.items():
            far = {s: (false_alarm_rate(drift_data[s][1], t[s]) if math.isfinite(t[s]) else math.nan) for s in sites}
            miss = [miss_rate(drift_data[s][2], t[s]) for s in sites if math.isfinite(t[s])]
            ok = [f for f in far.values() if not math.isnan(f)]
            bad = [f"{s[0]}/{s[1][:3]}" for s, f in far.items() if not math.isnan(f) and f > 1.5 * la]
            nocert = sum(math.isnan(f) for f in far.values())
            print(f"  {meth:16s}{max(ok):10.3f}{np.mean(ok):9.3f}{np.mean(miss):10.3f}  "
                  f"{', '.join(bad) or '-'}" + (f"  [{nocert} sites no cert]" if nocert else ""))
        print()


if __name__ == "__main__":
    main()
