# Week 5: all 7 DCASE 2025 machine types, comparison with the official baseline, and low false-alarm targets (2026-11-27)

## Detection (development set; features chosen leave-one-machine-out, so the test set is not used for choices)

| System | Harmonic mean (21 values: AUC source, AUC target, pAUC for 7 machines) |
|---|---|
| Official DCASE 2025 baseline, AE-MSE (paper Table 1, arXiv 2506.10097) | 0.5625 |
| Official baseline, Selective Mahalanobis | 0.5534 |
| **Ours: held-out attribute classifier (33 classes) + density-normalised domain kNN** | **0.6039** |
| Reference: best team in the challenge (EVALUATION set, different data) | 0.616 |

Our week 1 autoencoder reproduces the official AE closely. For fan: 0.715 / 0.385 / 0.495 here, against the official 0.710 / 0.388 / 0.495.

A 95% AUC is not a realistic target for this task. No published system is close, and the top challenge entries reach about 0.62 on this metric. The weakest cases are:
- ToyCar source: AUC 0.33. Its test recordings drift strongly from its training recordings (drift check 100%).
- ToyTrain: drift on both domains.

## False alarms (see `week5_7machines_density.txt`, section E)

- **Distribution-free per site:** the false-alarm rate cannot go below 1/(n+1). That is about 9% for a 10-clip target site, and a 3% target needs at least 33 clips. This is a theorem, not a tuning problem.
- **New math: scale-family pooling** (`conformal.scaled_pooled_thresholds`). Assume each site's normal scores = site scale × a shared distribution. Divide each site's scores by its median, pool over sites, take one conformal quantile, and multiply back. Small alphas then work with 10 target clips. Exact if the assumption holds; checked by a unit test.
- **Factory-wide pooling at nominal 1%:**
  - Mean false-alarm rate over the 14 sites: **2.0%**; worst site 8%.
  - Mean miss rate: 88%.
- **Sites that break any threshold:** the four with train→test drift (valve/source, bearing/source, ToyCar/source, ToyTrain/source). The drift check flags all four. Recalibrating on 25 new normal clips brings every site to 7–8% at alpha = 0.1.
- **Measurement limit:** each site has only 50 normal test clips. One false alarm is 2%, so a per-site rate of 3% cannot be measured precisely.

## ToyCar / ToyTrain drift investigation

Results are in `week5_setting_sites.txt` and `week5_7machines_modes.txt`.

- **Training vs test recordings.** In the raw log-mel features, the source test normals of ToyCar and ToyTrain lie about 1.3–1.55× farther from the training clips than held-out training clips do (Mann-Whitney p ~ 1e-23 to 1e-29).
  - So the drift is in the recordings themselves, not something the models created.
  - A threshold calibrated on training clips therefore cannot hold. No method that uses only the training data can make it hold.
- **ToyCar's source test normals come mostly from operating settings that are rare in training.**
  - Per-setting sites (`run_attr_sites.py`, scale-family pooling over 18 settings) did not help: false alarms went from 0.88 to 0.94.
  - So the drift exists within settings too.
- **Two things I tried that also failed:**
  - Local (LOF-style) and size-matched density normalisation: worse overall.
  - Choosing the density mode per machine leave-one-machine-out: 0.5705, worse than the global choice (0.604).
- **Learned features make drift worse.** Valve shows no drift in raw log-mel (false alarms 0.10 at alpha 0.1), but 0.30–0.36 with the classifier features. Better detection costs threshold stability.
- **The fix that works** is the monitoring loop from week 3:
  1. The drift test flags the site (p < 1e-10 for ToyCar and ToyTrain).
  2. The threshold is recalibrated on about 25 verified-normal new clips.
  3. False alarms are back at 7–8% (section D).
