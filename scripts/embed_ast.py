"""Clip embeddings from the pretrained Audio Spectrogram Transformer (AST, AudioSet-finetuned).

Weights: MIT/ast-finetuned-audioset-10-10-0.4593 on Hugging Face (safetensors only, no pickle).
For every clip we keep the token-averaged hidden state of EVERY layer (13 x 768), because middle
layers often work better for machine sounds than the last (AudioSet-label) layer.
Writes data/embeddings/<machine>_ast.npz with names, emb (last layer) and layers [n, 13, 768].
run_week2.py --embedding ast uses the last layer; --embedding ast_L6 uses layer 6, etc.

Usage:
    python scripts/embed_ast.py fan valve bearing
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
from msguard.features import load_wav  # noqa: E402

MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("machines", nargs="+")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    from transformers import ASTFeatureExtractor, ASTModel

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fe = ASTFeatureExtractor.from_pretrained(MODEL)
    model = ASTModel.from_pretrained(MODEL, use_safetensors=True).to(dev).eval()
    if dev == "cuda":
        model = model.half()
    out_dir = ROOT / "data" / "embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in args.machines:
        clips = list_clips(ROOT / "data" / "raw", m)
        t0 = time.perf_counter()
        layers = []
        for i in range(0, len(clips), args.batch):
            wavs = [load_wav(c.path) for c in clips[i:i + args.batch]]
            x = fe(wavs, sampling_rate=16000, return_tensors="pt")["input_values"].to(dev)
            with torch.no_grad():
                hs = model(x.half() if dev == "cuda" else x, output_hidden_states=True).hidden_states
            layers.append(torch.stack([h.float().mean(1) for h in hs], 1).cpu().numpy())
        layers = np.concatenate(layers).astype(np.float32)
        names = np.array([str(c.path.relative_to(ROOT / "data" / "raw")) for c in clips])
        np.savez(out_dir / f"{m}_ast.npz", names=names, emb=layers[:, -1], layers=layers)
        print(f"{m}: {len(clips)} clips, layers {layers.shape} in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
