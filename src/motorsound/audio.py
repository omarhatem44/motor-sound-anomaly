"""Audio I/O and windowing: any file -> mono float32 at a fixed rate -> 1 s windows."""

from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import librosa
import numpy as np
import soundfile as sf


def load_audio(
    path: str | Path | BinaryIO, sample_rate: int, channel: int | None = None
) -> np.ndarray:
    """Read an audio file as mono float32 at ``sample_rate``.

    ``channel=None`` averages all channels (MIMII clips have 8); an integer
    picks a single channel instead. ``path`` may also be an open binary file.
    """
    source = str(path) if isinstance(path, (str, Path)) else path
    data, sr = sf.read(source, dtype="float32", always_2d=True)  # (n, ch)
    if channel is None:
        mono = data.mean(axis=1)
    else:
        if not 0 <= channel < data.shape[1]:
            raise ValueError(f"{path}: channel {channel} out of range ({data.shape[1]} channels)")
        mono = data[:, channel]
    if sr != sample_rate:
        mono = librosa.resample(mono, orig_sr=sr, target_sr=sample_rate)
    return np.ascontiguousarray(mono, dtype=np.float32)


def frame_signal(y: np.ndarray, sample_rate: int, window_s: float, hop_s: float) -> np.ndarray:
    """Split a 1-D signal into overlapping windows, shape ``(n_windows, window_len)``.

    The trailing partial window is dropped. A signal shorter than one window
    is zero-padded to exactly one window so callers always get >= 1 row.
    """
    if y.ndim != 1:
        raise ValueError("frame_signal expects a 1-D signal")
    win = int(round(window_s * sample_rate))
    hop = int(round(hop_s * sample_rate))
    if win <= 0 or hop <= 0:
        raise ValueError("window_s and hop_s must be positive")
    if len(y) < win:
        y = np.pad(y, (0, win - len(y)))
    n = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return y[idx]


def window_times(n_windows: int, hop_s: float) -> np.ndarray:
    """Start time in seconds of each window produced by :func:`frame_signal`."""
    return np.arange(n_windows) * hop_s
