"""Window -> feature vector.

Each 1 s window becomes ``n_mels + 2`` numbers:

* ``mel_00 .. mel_63``  mean log-mel energy per band, in dB
* ``rms_db``            overall loudness, in dB
* ``centroid_khz``      spectral centroid ("brightness"), in kHz

Averaging over the frames of a window keeps the vector small and stable,
which is what a per-feature Gaussian needs.
"""

from __future__ import annotations

import librosa
import numpy as np

from .config import FeatureConfig

EPS = 1e-10


class FeatureExtractor:
    def __init__(self, cfg: FeatureConfig, sample_rate: int) -> None:
        self.cfg = cfg
        self.sample_rate = sample_rate
        self.fmax = cfg.fmax if cfg.fmax is not None else sample_rate / 2
        self._mel_fb = librosa.filters.mel(
            sr=sample_rate, n_fft=cfg.n_fft, n_mels=cfg.n_mels, fmin=cfg.fmin, fmax=self.fmax
        ).astype(np.float32)  # (n_mels, n_freq)
        self._freqs_khz = (
            librosa.fft_frequencies(sr=sample_rate, n_fft=cfg.n_fft).astype(np.float32) / 1000.0
        )

    @property
    def n_features(self) -> int:
        return self.cfg.n_mels + 2

    @property
    def feature_names(self) -> list[str]:
        return [f"mel_{i:02d}" for i in range(self.cfg.n_mels)] + ["rms_db", "centroid_khz"]

    @property
    def mel_band_centers_hz(self) -> np.ndarray:
        """Centre frequency of every mel band (useful for explaining alerts)."""
        edges = librosa.mel_frequencies(
            n_mels=self.cfg.n_mels + 2, fmin=self.cfg.fmin, fmax=self.fmax
        )
        return edges[1:-1]

    def transform(self, windows: np.ndarray) -> np.ndarray:
        """Features for a batch of windows: ``(n, window_len) -> (n, n_features)``."""
        windows = np.atleast_2d(np.asarray(windows, dtype=np.float32))
        spec = librosa.stft(
            windows, n_fft=self.cfg.n_fft, hop_length=self.cfg.hop_length, center=False
        )
        power = np.abs(spec) ** 2  # (n, n_freq, n_frames)

        mel = np.einsum("mf,nft->nmt", self._mel_fb, power)
        mel_db = 10.0 * np.log10(mel + EPS).mean(axis=2)  # (n, n_mels)

        rms_db = 10.0 * np.log10(np.mean(windows.astype(np.float64) ** 2, axis=1) + EPS)

        mean_power = power.mean(axis=2)  # (n, n_freq)
        centroid = (mean_power @ self._freqs_khz) / (mean_power.sum(axis=1) + EPS)

        return np.column_stack([mel_db, rms_db, centroid]).astype(np.float32)
