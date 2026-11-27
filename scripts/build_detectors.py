"""Build and save one ready-to-use detector per machine type (results/detectors/<machine>.npz).

Usage:
    python scripts/build_detectors.py fan valve bearing slider gearbox ToyCar ToyTrain
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from msguard.dcase import list_clips  # noqa: E402
from msguard.detector import MachineDetector  # noqa: E402
from run_week2 import load_embeddings  # noqa: E402

if __name__ == "__main__":
    out = ROOT / "results" / "detectors"
    out.mkdir(parents=True, exist_ok=True)
    for m in sys.argv[1:]:
        clips = list_clips(ROOT / "data" / "raw", m)
        emb = load_embeddings(m, clips, "melx")           # cached melx embeddings (identical function)
        det = MachineDetector.build(ROOT / "data" / "raw", m, emb)
        det.save(out / f"{m}.npz")
        print(f"{m}: calibration clips " + ", ".join(f"{d} {len(c)}" for d, c in det.cal.items()))
