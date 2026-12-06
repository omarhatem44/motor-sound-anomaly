"""Turn a noisy per-window score into a calm NORMAL / FAULT state.

Two mechanisms stop the alarm from flickering:

1. **EMA smoothing**  ``s_t = a * r_t + (1 - a) * s_{t-1}``
2. **Hysteresis**     raise FAULT only when ``s >= on_ratio`` and clear it only
   when ``s < off_ratio`` (with ``off_ratio < on_ratio``), each for
   ``min_consecutive`` windows in a row.

Scores are given as ``ratio = score / threshold``, so 1.0 is the threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .config import AlertConfig


class State(str, Enum):
    NORMAL = "NORMAL"
    FAULT = "FAULT"


@dataclass(frozen=True)
class AlertEvent:
    time_s: float
    state: State
    smoothed_ratio: float


@dataclass
class AlertStatus:
    smoothed_ratio: float
    state: State
    changed: bool


@dataclass
class AlertMonitor:
    cfg: AlertConfig = field(default_factory=AlertConfig)
    state: State = State.NORMAL
    smoothed: float | None = None
    events: list[AlertEvent] = field(default_factory=list)
    _streak: int = 0

    def __post_init__(self) -> None:
        if not 0 < self.cfg.ema_alpha <= 1:
            raise ValueError("ema_alpha must be in (0, 1]")
        if self.cfg.off_ratio > self.cfg.on_ratio:
            raise ValueError("off_ratio must be <= on_ratio")
        if self.cfg.min_consecutive < 1:
            raise ValueError("min_consecutive must be >= 1")

    def reset(self) -> None:
        self.state, self.smoothed, self._streak = State.NORMAL, None, 0
        self.events.clear()

    def update(self, ratio: float, time_s: float = 0.0) -> AlertStatus:
        a = self.cfg.ema_alpha
        self.smoothed = ratio if self.smoothed is None else a * ratio + (1 - a) * self.smoothed

        if self.state is State.NORMAL:
            crossing = self.smoothed >= self.cfg.on_ratio
        else:
            crossing = self.smoothed < self.cfg.off_ratio
        self._streak = self._streak + 1 if crossing else 0

        changed = self._streak >= self.cfg.min_consecutive
        if changed:
            self.state = State.FAULT if self.state is State.NORMAL else State.NORMAL
            self._streak = 0
            self.events.append(AlertEvent(time_s, self.state, float(self.smoothed)))
        return AlertStatus(float(self.smoothed), self.state, changed)
