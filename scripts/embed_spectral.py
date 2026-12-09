"""Hand-made spectral clip embeddings (fast, no training), saved as data/embeddings/<machine>_<name>.npz.

  melx      128-band log-mel: mean, std, max, 10th and 90th percentile over time (640-d)
  lin       2048-point linear-frequency log power: mean and std over time (2050-d) - fine frequency
            resolution (7.8 Hz bins) for narrow tones such as a worn bearing or an unbalanced fan
  linmean   the time-mean half of ``lin`` only (1025-d)

Usage:
    python scripts/embed_spectral.py fan valve bearing
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msguard.dcase import list_clips  # noqa: E402
from msguard.features import load_wav, melx_embedding  # noqa: E402

N_LIN = 2048


def lin_logpow(x: np.ndarray) -> np.ndarray:
    s = torch.stft(torch.from_numpy(x), N_LIN, N_LIN // 2, window=torch.hann_window(N_LIN),
                   center=True, return_complex=True).abs() ** 2
    return (10.0 * torch.log10(s + 1e-10)).T.numpy()          # [frames, N_LIN/2 + 1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("machines", nargs="+")
    args = ap.parse_args()
    out = ROOT / "data" / "embeddings"
    out.mkdir(parents=True, exist_ok=True)
    for m in args.machines:
        clips = list_clips(ROOT / "data" / "raw", m)
        t0 = time.perf_counter()
        melx, lin = [], []
        for c in clips:
            x = load_wav(c.path)
            melx.append(melx_embedding(x))
            lp = lin_logpow(x)
            lin.append(np.concatenate([lp.mean(0), lp.std(0)]))
        names = np.array([str(c.path.relative_to(ROOT / "data" / "raw")) for c in clips])
        lin = np.array(lin, dtype=np.float32)
        for name, emb in (("melx", np.array(melx, dtype=np.float32)), ("lin", lin),
                          ("linmean", lin[:, :N_LIN // 2 + 1])):
            np.savez(out / f"{m}_{name}.npz", names=names, emb=emb)
        print(f"{m}: {len(clips)} clips in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
