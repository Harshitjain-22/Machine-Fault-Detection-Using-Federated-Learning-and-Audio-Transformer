import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msguard.ae_baseline import clip_score, train_ae  # noqa: E402
from msguard.dcase import list_clips, parse_clip  # noqa: E402
from msguard.features import FRAMES, N_MELS, clip_vectors, mel_filterbank  # noqa: E402
from msguard.metrics import dcase_section_metrics, harmonic_mean  # noqa: E402


def test_parse_clip_names():
    c = parse_clip(Path("section_00_target_test_anomaly_0012_noAttributes.wav"), "fan")
    assert (c.section, c.domain, c.split, c.anomaly) == ("00", "target", "test", 1)
    assert c.site == ("fan", "00", "target")
    assert parse_clip(Path("supplemental_noise_0001.wav"), "fan") is None


def test_filterbank_and_features(tmp_path):
    fb = mel_filterbank()
    assert fb.shape == (N_MELS, 513) and (fb >= 0).all() and (fb.sum(1) > 0).all()
    t = np.arange(16000 * 2) / 16000
    wavfile.write(tmp_path / "a.wav", 16000, (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16))
    v = clip_vectors(tmp_path / "a.wav")
    assert v.shape[1] == FRAMES * N_MELS and np.isfinite(v).all()
    lm = v[:, :N_MELS].mean(0)
    hz = 440
    # the 440 Hz tone must be the loudest mel band (centre frequency closest to 440 Hz)
    from msguard.features import _hz_to_mel, _mel_to_hz
    centres = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(8000.0), N_MELS + 2))[1:-1]
    assert abs(centres[lm.argmax()] - hz) < 60


def test_list_clips_and_ae_separates_anomalies(tmp_path):
    rng = np.random.default_rng(0)
    root = tmp_path / "raw" / "toy"
    (root / "train").mkdir(parents=True)
    (root / "test").mkdir()
    t = np.arange(16000) / 16000

    def write(p, anomalous):
        x = 0.2 * np.sin(2 * np.pi * 300 * t) + 0.01 * rng.normal(size=t.size)
        if anomalous:
            x += 0.2 * np.sin(2 * np.pi * 3000 * t)            # a new tone = "fault"
        wavfile.write(p, 16000, (x * 32767).astype(np.int16))

    for i in range(20):
        write(root / "train" / f"section_00_source_train_normal_{i:04d}_a.wav", False)
    for i in range(6):
        write(root / "test" / f"section_00_source_test_normal_{i:04d}_a.wav", False)
        write(root / "test" / f"section_00_source_test_anomaly_{i:04d}_a.wav", True)
    clips = list_clips(tmp_path / "raw", "toy")
    assert len(clips) == 32
    x = np.concatenate([clip_vectors(c.path) for c in clips if c.split == "train"])
    model = train_ae(x, epochs=30, batch=64, device="cpu", log_every=0)
    test = [c for c in clips if c.split == "test"]
    s = np.array([clip_score(model, clip_vectors(c.path)) for c in test])
    met = dcase_section_metrics(s, np.array([c.anomaly for c in test]), np.array([c.domain for c in test]))
    assert met["auc_source"] > 0.9 and "auc_target" not in met
    assert 0.0 < harmonic_mean([0.5, 1.0]) < 1.0
