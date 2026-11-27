"""Log-mel features, following the DCASE Task 2 autoencoder baseline recipe.

Recipe (DCASE 2020-2025 AE baseline): 16 kHz audio, n_fft 1024, hop 512, 128 mel bands, power 2,
log scale ``10*log10(mel + eps)``, then 5 consecutive frames concatenated into one 640-dim vector.
Implemented with scipy + torch (no librosa); the mel filterbank uses the Slaney scale and area
normalisation, like librosa's default.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

SR, N_FFT, HOP, N_MELS, FRAMES = 16000, 1024, 512, 128, 5


def load_wav(path: str | Path) -> np.ndarray:
    sr, x = wavfile.read(str(path))
    if sr != SR:
        raise ValueError(f"{path}: expected {SR} Hz, got {sr}")
    if x.ndim > 1:
        x = x[:, 0]                                   # first channel, as in DCASE
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    return x.astype(np.float32)


def _hz_to_mel(f: np.ndarray) -> np.ndarray:          # Slaney: linear below 1 kHz, log above
    f = np.asarray(f, dtype=float)
    lin = f / (200.0 / 3)
    log = 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0)
    return np.where(f >= 1000.0, log, lin)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    lin = m * (200.0 / 3)
    log = 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0))
    return np.where(m >= 15.0, log, lin)


def mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    """[n_mels, n_fft//2+1] triangular filters, Slaney scale, area-normalised."""
    fft_f = np.linspace(0, sr / 2, n_fft // 2 + 1)
    hz = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2), n_mels + 2))
    fb = np.zeros((n_mels, len(fft_f)))
    for i in range(n_mels):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (fft_f - lo) / (c - lo)
        down = (hi - fft_f) / (hi - c)
        fb[i] = np.maximum(0, np.minimum(up, down)) * (2.0 / (hi - lo))
    return fb.astype(np.float32)


_FB = torch.from_numpy(mel_filterbank())


def log_mel(x: np.ndarray) -> np.ndarray:
    """[n_frames, N_MELS] log-mel spectrogram of one clip."""
    t = torch.from_numpy(x)
    spec = torch.stft(t, N_FFT, HOP, window=torch.hann_window(N_FFT), center=True,
                      return_complex=True).abs() ** 2            # [freq, frames]
    mel = _FB @ spec
    return (10.0 * torch.log10(mel + 1e-10)).T.numpy()


def stack_frames(lm: np.ndarray, frames: int = FRAMES) -> np.ndarray:
    """[n_frames - frames + 1, frames * n_mels] vectors of consecutive frames."""
    n = lm.shape[0] - frames + 1
    if n <= 0:
        raise ValueError("clip too short")
    return np.concatenate([lm[i:i + n] for i in range(frames)], axis=1)


def clip_vectors(path: str | Path) -> np.ndarray:
    return stack_frames(log_mel(load_wav(path))).astype(np.float32)


def melx_embedding(x: np.ndarray) -> np.ndarray:
    """Clip embedding: 128-band log-mel mean, std, max, 10th and 90th percentile over time (640-d)."""
    lm = log_mel(x)
    return np.concatenate([lm.mean(0), lm.std(0), lm.max(0),
                           np.percentile(lm, 10, 0), np.percentile(lm, 90, 0)]).astype(np.float32)
