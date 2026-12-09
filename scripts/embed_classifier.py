"""Train the machine/attribute classifier on NORMAL train clips of all given machines; save embeddings.

Classes = (machine, domain, attribute string from the file name), e.g. fan/source/n_A. Uses the
cached log-mel features from run_ae_baseline.py. Writes data/embeddings/<machine>_clf_s<seed>.npz.

With --holdout, 200 random source train clips per machine and ALL target train clips are kept out of
training and marked in the saved file (``calib``): calibration must use clips the network never saw,
or memorised training clips look "too normal" and the false-alarm guarantee breaks. Saved as clf_ho_s<seed>.

Usage:
    python scripts/embed_classifier.py fan valve bearing --seeds 0 1 2
    python scripts/embed_classifier.py fan valve bearing --seeds 0 --holdout
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msguard.classifier import clip_embedding, train_classifier  # noqa: E402
from msguard.dcase import list_clips  # noqa: E402
from msguard.features import N_MELS  # noqa: E402


def attribute(name: str) -> str:
    m = re.search(r"_(?:normal|anomaly)_\d{4}_(.*)\.wav$", name)
    return m.group(1) if m else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("machines", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--n-holdout-source", type=int, default=200)
    args = ap.parse_args()
    clips, lms = [], []
    for m in args.machines:
        cs = list_clips(ROOT / "data" / "raw", m)
        z = np.load(ROOT / "data" / "features" / f"{m}_logmel.npz")
        v, o = z["vectors"], z["offsets"]
        clips += cs
        lms += [v[o[i]:o[i + 1], :N_MELS] for i in range(len(cs))]   # log-mel frames (first frame of each stack)
    train = [i for i, c in enumerate(clips) if c.split == "train" and c.anomaly == 0]
    calib = np.zeros(len(clips), dtype=bool)
    if args.holdout:
        r = np.random.default_rng(1234)
        for m in args.machines:
            src = [i for i in train if clips[i].machine == m and clips[i].domain == "source"]
            calib[r.choice(src, args.n_holdout_source, replace=False)] = True
            calib[[i for i in train if clips[i].machine == m and clips[i].domain == "target"]] = True
        train = [i for i in train if not calib[i]]
    keys = sorted({(clips[i].machine, clips[i].domain, attribute(clips[i].path.name)) for i in train})
    cls = {k: j for j, k in enumerate(keys)}
    labels = np.array([cls[(clips[i].machine, clips[i].domain, attribute(clips[i].path.name))] for i in train])
    print(f"{len(train)} train clips, {len(keys)} classes: " + ", ".join("/".join(k) for k in keys))
    out = ROOT / "data" / "embeddings"
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        t0 = time.perf_counter()
        model, mu, sd = train_classifier([lms[i] for i in train], labels, epochs=args.epochs, seed=seed)
        emb = np.stack([clip_embedding(model, lm, mu, sd) for lm in lms]).astype(np.float32)
        for m in args.machines:
            k = [i for i, c in enumerate(clips) if c.machine == m]
            names = np.array([str(clips[i].path.relative_to(ROOT / "data" / "raw")) for i in k])
            tag = "clf_ho" if args.holdout else "clf"
            np.savez(out / f"{m}_{tag}_s{seed}.npz", names=names, emb=emb[k], calib=calib[k])
        print(f"seed {seed}: trained + embedded in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
