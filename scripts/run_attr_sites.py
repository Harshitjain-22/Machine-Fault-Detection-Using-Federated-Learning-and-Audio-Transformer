"""Finer sites: (machine, domain, operating setting) instead of (machine, domain).

Several DCASE machines record each operating setting (attribute in the file name, e.g. ToyCar car
model + speed) separately. If the MIX of settings in new recordings differs from training (ToyCar's
source test normals come mostly from settings that are rare in training), a per-domain threshold
breaks even though nothing is wrong with any single setting. An operator knows the current setting,
so we calibrate per setting. Each setting has few held-out clips (~11 for ToyCar), so we use the
scale-family pooling of conformal.scaled_pooled_thresholds over the settings of a machine/domain.
Target domains have ~1 clip per setting and stay per domain.

Usage:
    python scripts/run_attr_sites.py fan valve bearing slider gearbox ToyCar ToyTrain --embedding clf_ho_s2
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from embed_classifier import attribute  # noqa: E402
from msguard.conformal import conformal_threshold, false_alarm_rate, miss_rate, scaled_pooled_thresholds  # noqa: E402
from msguard.dcase import list_clips  # noqa: E402
from msguard.knn import DomainKNN  # noqa: E402
from run_week2 import load_calib_mask, load_embeddings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("machines", nargs="+")
    ap.add_argument("--embedding", default="clf_ho_s2")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.1, 0.03, 0.01])
    args = ap.parse_args()
    rows = {a: [] for a in args.alphas}
    for m in args.machines:
        c = list_clips(ROOT / "data" / "raw", m)
        emb, ok = load_embeddings(m, c, args.embedding), load_calib_mask(m, c, args.embedding)
        tr = {d: [i for i, x in enumerate(c) if x.split == "train" and x.domain == d] for d in ("source", "target")}
        knn = DomainKNN(1, "source", True).fit({d: emb[tr[d]] for d in tr})
        for d in ("source", "target"):
            loo = knn.loo_scores(d)
            cal_i = [i for i in tr[d] if ok[i]]
            cal = dict(zip(cal_i, loo[[ok[i] for i in tr[d]]]))
            te = [i for i, x in enumerate(c) if x.split == "test" and x.domain == d]
            s = dict(zip(te, knn.score(emb[te])))
            per_attr = d == "source" and len({attribute(c[i].path.name) for i in cal_i}) > 1
            key = (lambda i: attribute(c[i].path.name)) if per_attr else (lambda i: "all")
            groups: dict[str, list] = {}
            for i in cal_i:
                groups.setdefault(key(i), []).append(cal[i])
            for a in args.alphas:
                t_dom = conformal_threshold(np.array(list(cal.values())), a)
                t_attr = scaled_pooled_thresholds({(m, g): np.array(v) for g, v in groups.items()}, a)
                for name, thr in (("domain", lambda i: t_dom),
                                  ("setting", lambda i: t_attr.get((m, key(i)), math.inf))):
                    n = [s[i] for i in te if c[i].anomaly == 0]
                    tn = [thr(i) for i in te if c[i].anomaly == 0]
                    an = [s[i] for i in te if c[i].anomaly == 1]
                    ta = [thr(i) for i in te if c[i].anomaly == 1]
                    rows[a].append((f"{m}/{d}", name, len(groups),
                                    float(np.mean(np.array(n) > np.array(tn))),
                                    float(np.mean(np.array(an) <= np.array(ta)))))
    for a in args.alphas:
        print(f"alpha = {a}: false-alarm rate on normal test clips / miss rate on anomalies")
        print(f"  {'site':16s}{'#settings':>10s}{'domain FAR':>11s}{'miss':>7s}{'setting FAR':>12s}{'miss':>7s}")
        by = {}
        for site, name, ng, far, miss in rows[a]:
            by.setdefault(site, {})[name] = (ng, far, miss)
        for site, v in by.items():
            print(f"  {site:16s}{v['setting'][0]:10d}{v['domain'][1]:11.3f}{v['domain'][2]:7.3f}"
                  f"{v['setting'][1]:12.3f}{v['setting'][2]:7.3f}")
        far_d = [v["domain"][1] for v in by.values()]
        far_s = [v["setting"][1] for v in by.values()]
        print(f"  {'mean':16s}{'':10s}{np.mean(far_d):11.3f}{'':7s}{np.mean(far_s):12.3f}")
        print(f"  {'worst':16s}{'':10s}{max(far_d):11.3f}{'':7s}{max(far_s):12.3f}\n")


if __name__ == "__main__":
    main()
