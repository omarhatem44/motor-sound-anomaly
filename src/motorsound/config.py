"""Typed configuration for every stage of the pipeline.

Defaults live here, in code, so the package works with no config file at all.
A YAML file (see ``configs/default.yaml``) can override any subset of fields.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AudioConfig:
    sample_rate: int = 16_000  # Hz; everything is resampled to this rate
    window_s: float = 1.0  # length of one analysis window
    hop_s: float = 0.5  # step between consecutive windows
    channel: int | None = None  # None = average all channels, int = pick one


@dataclass
class FeatureConfig:
    n_mels: int = 64
    n_fft: int = 1024
    hop_length: int = 512
    fmin: float = 20.0
    fmax: float | None = None  # None = Nyquist


@dataclass
class ModelConfig:
    # Per-feature lower bound on the standard deviation. Without it, a feature
    # that barely moves on healthy data would produce huge z-scores on noise.
    std_floor_mel_db: float = 1.0
    std_floor_rms_db: float = 1.0
    std_floor_centroid_khz: float = 0.1
    # The alarm threshold is this quantile of healthy (validation) scores ...
    threshold_quantile: float = 0.99
    # ... multiplied by this safety margin. Windows within one recording are
    # correlated, so a bare p99 would still alarm on a few healthy recordings.
    threshold_margin: float = 1.1
    # Fraction of healthy windows held out to set the threshold.
    val_fraction: float = 0.2


@dataclass
class AlertConfig:
    ema_alpha: float = 0.3  # weight of the newest score in the moving average
    on_ratio: float = 1.0  # smoothed score / threshold needed to raise FAULT
    off_ratio: float = 0.8  # ... and to fall back to NORMAL (hysteresis gap)
    min_consecutive: int = 2  # windows beyond a level before the state flips


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Config:
        return _merge(cls(), data or {})

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False)


def _merge(obj: Any, overrides: dict[str, Any]) -> Any:
    """Return ``obj`` with ``overrides`` applied recursively; reject unknown keys."""
    known = {f.name: f for f in fields(obj)}
    for key, value in overrides.items():
        if key not in known:
            raise KeyError(f"Unknown config key '{key}' for {type(obj).__name__}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(obj, key, value)
    return obj


def load_config(path: str | Path | None = None) -> Config:
    """Load a config from YAML, or return defaults when ``path`` is None."""
    return Config() if path is None else Config.from_yaml(path)
