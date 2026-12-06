"""End-to-end pipeline: audio -> windows -> features -> score -> alert."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .alert import AlertMonitor, State
from .audio import frame_signal, load_audio, window_times
from .config import Config
from .features import FeatureExtractor
from .model import GaussianModel, build_std_floor


@dataclass(frozen=True)
class WindowResult:
    time_s: float  # start of the window
    score: float  # raw anomaly score (RMS of z-scores)
    ratio: float  # score / threshold
    smoothed_ratio: float  # after EMA
    state: State  # after hysteresis
    changed: bool  # state flipped on this window


class Detector:
    """A trained model plus the exact config it was trained with."""

    def __init__(self, model: GaussianModel, cfg: Config) -> None:
        self.model = model
        self.cfg = cfg
        self.extractor = FeatureExtractor(cfg.features, cfg.audio.sample_rate)
        self.monitor = AlertMonitor(cfg.alert)

    # -------------------------------------------------------------- loading
    @classmethod
    def load(cls, path: str | Path) -> Detector:
        model = GaussianModel.load(path)
        cfg = Config.from_dict(model.meta.get("config"))
        return cls(model, cfg)

    def save(self, path: str | Path) -> Path:
        return self.model.save(path, extra_meta={"config": self.cfg.to_dict()})

    # ------------------------------------------------------------ inference
    def windows_from_signal(self, y: np.ndarray) -> np.ndarray:
        a = self.cfg.audio
        return frame_signal(y, a.sample_rate, a.window_s, a.hop_s)

    def load_file(self, path: str | Path) -> np.ndarray:
        a = self.cfg.audio
        return load_audio(path, a.sample_rate, a.channel)

    def score_windows(self, windows: np.ndarray) -> np.ndarray:
        """Raw scores for a batch of windows (stateless)."""
        return self.model.score(self.extractor.transform(windows))

    def score_file(self, path: str | Path) -> np.ndarray:
        return self.score_windows(self.windows_from_signal(self.load_file(path)))

    def stream(
        self, windows: Iterable[np.ndarray], reset: bool = True, start_time_s: float = 0.0
    ) -> Iterator[WindowResult]:
        """Process windows one at a time, carrying alert state between them."""
        if reset:
            self.monitor.reset()
        hop = self.cfg.audio.hop_s
        for i, w in enumerate(windows):
            t = start_time_s + i * hop
            score = float(self.score_windows(w[None, :])[0])
            ratio = score / self.model.threshold
            st = self.monitor.update(ratio, time_s=t)
            yield WindowResult(t, score, ratio, st.smoothed_ratio, st.state, st.changed)

    def run(self, y: np.ndarray) -> list[WindowResult]:
        """Batch-score a whole signal, then replay the alert logic window by window."""
        windows = self.windows_from_signal(y)
        scores = self.score_windows(windows)
        times = window_times(len(scores), self.cfg.audio.hop_s)
        self.monitor.reset()
        out = []
        for t, s in zip(times, scores, strict=True):
            ratio = float(s) / self.model.threshold
            st = self.monitor.update(ratio, time_s=float(t))
            out.append(
                WindowResult(float(t), float(s), ratio, st.smoothed_ratio, st.state, st.changed)
            )
        return out


# --------------------------------------------------------------------- train
def extract_file_features(
    paths: Sequence[str | Path], cfg: Config, extractor: FeatureExtractor | None = None
) -> list[np.ndarray]:
    """Feature matrix per file (kept separate so splits can be done by file)."""
    extractor = extractor or FeatureExtractor(cfg.features, cfg.audio.sample_rate)
    a = cfg.audio
    feats = []
    for p in paths:
        y = load_audio(p, a.sample_rate, a.channel)
        feats.append(extractor.transform(frame_signal(y, a.sample_rate, a.window_s, a.hop_s)))
    return feats


def train_detector(
    normal_files: Sequence[str | Path], cfg: Config | None = None, seed: int = 0
) -> Detector:
    """Fit a detector on healthy recordings (file paths) only."""
    cfg = cfg or Config()
    if len(normal_files) == 0:
        raise ValueError("No healthy training files given")
    return fit_detector(extract_file_features(normal_files, cfg), cfg, seed)


def train_detector_from_signals(
    signals: Sequence[np.ndarray], cfg: Config | None = None, seed: int = 0
) -> Detector:
    """Same as :func:`train_detector` for in-memory mono signals at ``cfg.audio.sample_rate``."""
    cfg = cfg or Config()
    extractor = FeatureExtractor(cfg.features, cfg.audio.sample_rate)
    a = cfg.audio
    per_file = [
        extractor.transform(
            frame_signal(np.asarray(y, np.float32), a.sample_rate, a.window_s, a.hop_s)
        )
        for y in signals
    ]
    return fit_detector(per_file, cfg, seed)


def fit_detector(per_file: Sequence[np.ndarray], cfg: Config, seed: int = 0) -> Detector:
    """Fit on per-recording feature matrices.

    A fraction of the *recordings* (not windows, to avoid leakage between
    overlapping windows) is held out to calibrate the alarm threshold.
    """
    if len(per_file) == 0:
        raise ValueError("No healthy training data given")
    extractor = FeatureExtractor(cfg.features, cfg.audio.sample_rate)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(per_file))
    n_val = int(round(cfg.model.val_fraction * len(per_file)))
    if len(per_file) >= 2 and n_val == 0 and cfg.model.val_fraction > 0:
        n_val = 1
    n_val = min(n_val, len(per_file) - 1)
    val_idx, train_idx = order[:n_val], order[n_val:]

    X_train = np.concatenate([per_file[i] for i in train_idx])
    X_val = np.concatenate([per_file[i] for i in val_idx]) if n_val else None

    model = GaussianModel.fit(
        X_train,
        std_floor=build_std_floor(cfg.features.n_mels, cfg.model),
        X_val=X_val,
        threshold_quantile=cfg.model.threshold_quantile,
        threshold_margin=cfg.model.threshold_margin,
        feature_names=extractor.feature_names,
    )
    model.meta["n_train_files"] = int(len(train_idx))
    model.meta["n_val_files"] = int(n_val)
    return Detector(model, cfg)
