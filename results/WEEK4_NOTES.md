# Week 4: improving the detector (2026-11-26)

All numbers: fan, valve and bearing (DCASE 2025 dev); per-site false-alarm target alpha = 0.1.
Features are chosen leave-one-machine-out (each machine's features picked on the other two), so the test set is never used to choose them.

| Detector | Honest overall score (harmonic mean) |
|---|---|
| Week 1 autoencoder | 0.559 (fixed recipe) |
| Week 3 AST layer, leave-one-machine-out | 0.522 |
| Week 4: classifier with held-out calibration clips + density-normalised kNN | **0.670** |

What helped:
1. `melx`: a richer log-mel summary (mean, std, max, 10th and 90th percentiles). Raw score 0.591, versus 0.559 for mean+std.
2. **Density normalisation**: each memory bank's distances are divided by its median leave-one-out 1-NN distance. This makes the sparse 10-clip target bank comparable to the dense 990-clip source bank, and it helped every feature tried.
3. **Machine/attribute classifier** (small CNN on 2-second log-mel crops) used as the embedding.

Key pitfall found: training the classifier on the calibration clips breaks the guarantee. The network memorises them, so they look "too normal": valve false alarms reached 56% against a 10% target.
- Fix: keep 200 source clips per machine and all target clips out of training (`embed_classifier.py --holdout`), and calibrate only on those clips (`calib` mask).

Final per-site results (held-out classifier + density; see `week4_holdout_density.txt`):
- Fan and bearing hold the 10% target at every site (false alarms 0–10%).
- Valve/source: 40% false alarms because valve's test recordings drift from its training recordings.
  - The drift check flags it (100% of flagged batches at m = 50).
  - Recalibrating on 25 new normal clips brings false alarms to 7.3% and misses to 10%.
- Misses are still high on fan and bearing (72–100%), so the detector remains the weak part there.

Files:
- `week4_*.txt`: full outputs
- `scripts/embed_spectral.py`, `scripts/embed_classifier.py`, `src/msguard/classifier.py`
- `src/msguard/knn.py`: the `density` option
- `scripts/scratch/try_norm.py`: test-set exploration only, not used for the honest numbers
