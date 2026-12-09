"""Build the cached log-mel features (data/features/<machine>_logmel.npz) without training anything.

Usage:
    python scripts/build_features.py slider gearbox ToyCar ToyTrain
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from msguard.dcase import list_clips  # noqa: E402
from run_ae_baseline import features  # noqa: E402

if __name__ == "__main__":
    for m in sys.argv[1:]:
        clips = list_clips(ROOT / "data" / "raw", m)
        v, _ = features(m, clips)
        print(f"{m}: {len(clips)} clips, {len(v)} vectors", flush=True)
