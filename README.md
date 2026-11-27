# MachineSoundGuard

**Detect a failing machine from its sound, with an alarm threshold whose false-alarm rate is guaranteed for each machine and recording condition, and a drift monitor that notices when that guarantee stops holding.**

This is a personal side project, independent of my M.Tech thesis. It is evaluated on all 7 machine types of the DCASE 2025 Task 2 development set.

---

## 1. The problem

Machines often *sound* different before they fail. Faulty recordings are rare, so detectors are trained on **normal sounds only** and flag anything unusual. This is unsupervised anomalous sound detection.

Benchmarks score detectors with AUC, which averages over all thresholds. A real deployment needs **one alarm threshold per machine**, and a plant manager asks one question:

> "If the machine is healthy, how often will this raise a false alarm?"

This project answers that question per **site**, where a site is a (machine type, recording condition) pair. It also checks when that answer stops being true.

## 2. Headline results

### Detection (development set, 7 machines; harmonic mean of AUC-source, AUC-target and pAUC)

| System | Score |
|---|---|
| Official DCASE 2025 baseline, autoencoder + MSE (paper Table 1, arXiv 2506.10097) | 0.5625 |
| Official baseline, Selective Mahalanobis | 0.5534 |
| My autoencoder re-implementation | matches the official one (fan: 0.715 / 0.385 / 0.495 vs 0.710 / 0.388 / 0.495) |
| **This project: attribute classifier with held-out calibration + density-normalised domain kNN** | **0.604** |
| Best team in the challenge (evaluation set, so not directly comparable) | 0.616 |

The test set is never used to choose features: each machine's features are picked using only the other machines (leave-one-machine-out).

### False alarms (target 10% unless stated)

- **One threshold for the whole factory:** 65–73% false alarms at the worst site.
- **One threshold per machine:** 55–59% at the worst site.
- **Per-site conformal thresholds:** about 10% wherever the healthy sound is stable.
- **New conditions with only 10 clips:** leave-one-out calibration (valid full conformal for a 1-nearest-neighbour score) certifies 10% without splitting the data.
- **Below 1/(n+1):** scale-family pooling across sites (new, assumption-based). At a nominal 1%, the average false-alarm rate is **2.0%** over 14 sites. The cost is a high miss rate.
- **Drift:** on 4 sites the healthy test recordings differ from training, measurably even in raw spectra (ToyCar/ToyTrain p ~ 1e-25).
  - No threshold built only from training data can hold there.
  - The drift monitor flags those sites, and recalibrating on about 25 healthy clips brings false alarms to 7–8%.

### Findings worth knowing

1. **Never calibrate on clips the feature network was trained on.** Memorised clips look "too normal": valve false alarms reached 56% against a 10% target. Hold them out.
2. **Learned features raise detection but lower threshold stability.** Valve has no drift in raw log-mel features (10% false alarms) but 30–36% with classifier features.
3. **Domain-aware kNN with density normalisation** fixes most of the "10 target clips vs 990 source clips" scale problem. On ToyCar, though, it hurts the source domain.

Details are in `results/WEEK4_NOTES.md` and `results/WEEK5_NOTES.md`; raw outputs are in `results/week*.txt`.

## 3. Method

1. **Features**, all cached to disk:
   - Log-mel statistics (`melx`).
   - A small CNN trained to tell machine types and operating settings apart (33 classes, normal clips only). Calibration clips are held out from its training.
   - AST embeddings (tried; did not transfer across machines).
2. **Score:** distance to the nearest normal training clip, with one memory bank per domain. Each bank's distances are divided by its typical leave-one-out neighbour distance.
3. **Threshold per site:** split conformal, or leave-one-out full conformal. Alarm when score > the ⌈(n+1)(1−α)⌉-th calibration score. This gives P(false alarm) ≤ α if new healthy clips resemble the calibration clips.
4. **Small α with few clips:** `scaled_pooled_thresholds`. Divide each site's scores by its median, pool over sites, take one conformal quantile, then scale back.
5. **Drift monitor:** a one-sided Mann-Whitney test of recent healthy clips against the calibration clips. When it flags a site, recalibrate on fresh healthy clips.

## 4. Demo

A local web app: pick a machine and recording condition, set the false-alarm target, then play a test clip or upload a 16 kHz WAV. It shows:
- Score, p-value, the threshold, and whether that threshold is *guaranteed* or *assumption-based*.
- A histogram of normal scores.
- A drift monitor with a one-click recalibration.

```bash
python scripts/build_detectors.py fan valve bearing slider gearbox ToyCar ToyTrain
python scripts/demo_app.py         # open http://127.0.0.1:5057
```

The demo uses the `melx` features, which need no trained network. They are slightly weaker (0.585) but give more stable thresholds.

## 5. Reproduce

```bash
python -m pip install -r requirements.txt
python scripts/download_dcase.py fan valve bearing slider gearbox ToyCar ToyTrain   # ~2.2 GB, MD5-checked
python scripts/build_features.py fan valve bearing slider gearbox ToyCar ToyTrain
python scripts/run_ae_baseline.py fan valve bearing                                  # week 1, ~35 min/machine on a GTX 1650
python scripts/embed_spectral.py fan valve bearing slider gearbox ToyCar ToyTrain
python scripts/embed_classifier.py fan valve bearing slider gearbox ToyCar ToyTrain --seeds 0 1 2 --holdout
python scripts/run_week3.py fan valve bearing slider gearbox ToyCar ToyTrain --density \
    --candidates logmel melx clf_ho_s0 clf_ho_s1 clf_ho_s2 melx+clf_ho_s0 melx+clf_ho_s1 melx+clf_ho_s2
python -m pytest -q                                                                  # 15 tests
```

## 6. Layout

```
src/msguard/   conformal.py (thresholds, scale-family pooling), knn.py (domain kNN, LOO, density),
               features.py, classifier.py, detector.py, metrics.py, dcase.py, ae_baseline.py
scripts/       download, features, embeddings, week-by-week experiments, demo_app.py
tests/         pytest (conformal guarantees, LOO validity, pipeline, detector)
results/       notes, experiment outputs, saved detectors
```

## 7. Limitations

- Development set only. The DCASE evaluation set hides test domains and attributes.
- Each site has only 50 normal test clips, so one false alarm is 2% and per-site rates near 3% cannot be measured precisely.
- At low false-alarm targets most faults are missed. Detection quality, not calibration, is the bottleneck.
- The phone-recording stretch goal is not done.

## 8. Data and licence

DCASE 2025 Task 2 development dataset (Zenodo record 15097779), licence CC BY-NC-SA 4.0: non-commercial use, cite the dataset and the task paper (arXiv 2506.10097). Audio is not included in this repository.

Hardware used: GTX 1650 4 GB, Windows 11, Python 3.11.
