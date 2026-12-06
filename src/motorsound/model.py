"""Healthy-sound model: one independent Gaussian per feature.

Training sees healthy audio only. For a new window with features ``x``:

    z_i   = (x_i - mean_i) / std_i
    score = sqrt(mean_i(z_i ** 2))          # RMS of the z-scores

A healthy window scores about 1. The alarm threshold is a high quantile of
scores on held-out healthy windows, so no fault recordings are ever needed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import ModelConfig

FORMAT_VERSION = 1


def build_std_floor(n_mels: int, cfg: ModelConfig) -> np.ndarray:
    """Per-feature minimum std, ordered like :class:`FeatureExtractor` output."""
    return np.concatenate(
        [
            np.full(n_mels, cfg.std_floor_mel_db),
            [cfg.std_floor_rms_db, cfg.std_floor_centroid_khz],
        ]
    ).astype(np.float32)


@dataclass
class GaussianModel:
    mean: np.ndarray
    std: np.ndarray
    threshold: float
    feature_names: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ fit
    @classmethod
    def fit(
        cls,
        X_train: np.ndarray,
        std_floor: np.ndarray | float,
        X_val: np.ndarray | None = None,
        threshold_quantile: float = 0.99,
        threshold_margin: float = 1.0,
        feature_names: list[str] | None = None,
    ) -> GaussianModel:
        """Fit on healthy features; set the threshold on ``X_val`` (or ``X_train``)."""
        X_train = np.asarray(X_train, dtype=np.float64)
        if X_train.ndim != 2 or len(X_train) < 2:
            raise ValueError("X_train must be 2-D with at least 2 rows")
        if not 0.5 < threshold_quantile < 1.0:
            raise ValueError("threshold_quantile must be in (0.5, 1)")

        mean = X_train.mean(axis=0)
        std = np.maximum(X_train.std(axis=0, ddof=1), np.asarray(std_floor, dtype=np.float64))
        model = cls(mean=mean.astype(np.float32), std=std.astype(np.float32), threshold=np.inf)

        calib = X_train if X_val is None or len(X_val) == 0 else np.asarray(X_val)
        calib_scores = model.score(calib)
        model.threshold = float(np.quantile(calib_scores, threshold_quantile) * threshold_margin)

        train_scores = model.score(X_train)
        model.feature_names = list(feature_names or [])
        model.meta = {
            "n_train": int(len(X_train)),
            "n_calibration": int(len(calib)),
            "calibration_set": "train" if calib is X_train else "held-out",
            "threshold_quantile": threshold_quantile,
            "threshold_margin": threshold_margin,
            "train_score_mean": float(train_scores.mean()),
            "train_score_std": float(train_scores.std()),
            "calib_score_mean": float(calib_scores.mean()),
        }
        return model

    # ---------------------------------------------------------------- score
    def zscores(self, X: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(X) - self.mean) / self.std

    def score(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score per row (RMS of z-scores). ~1 means healthy."""
        z = self.zscores(X)
        return np.sqrt(np.mean(z**2, axis=1))

    def ratio(self, X: np.ndarray) -> np.ndarray:
        """Score divided by the threshold: ``>= 1`` means anomalous."""
        return self.score(X) / self.threshold

    def top_deviations(self, x: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
        """The ``k`` features with the largest |z| for one window (for explanations)."""
        z = self.zscores(x)[0]
        order = np.argsort(-np.abs(z))[:k]
        names = self.feature_names or [f"f{i}" for i in range(len(z))]
        return [(names[i], float(z[i])) for i in order]

    # ----------------------------------------------------------------- I/O
    def save(self, path: str | Path, extra_meta: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "format_version": FORMAT_VERSION,
            "feature_names": self.feature_names,
            **self.meta,
            **(extra_meta or {}),
        }
        np.savez(
            path,
            mean=self.mean,
            std=self.std,
            threshold=np.float64(self.threshold),
            meta=np.array(json.dumps(meta)),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> GaussianModel:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta.get("format_version") != FORMAT_VERSION:
                raise ValueError(f"{path}: unsupported model format {meta.get('format_version')}")
            return cls(
                mean=data["mean"],
                std=data["std"],
                threshold=float(data["threshold"]),
                feature_names=meta.pop("feature_names", []),
                meta=meta,
            )
