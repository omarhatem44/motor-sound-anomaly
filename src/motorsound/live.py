"""Real-time monitoring from a microphone (needs the ``live`` extra: sounddevice)."""

from __future__ import annotations

import queue
import sys
import time

import numpy as np

from .alert import State
from .pipeline import Detector

GREEN, RED, RESET = "\033[92m", "\033[91m", "\033[0m"


def _bar(ratio: float, width: int = 30) -> str:
    filled = int(min(ratio / 2.0, 1.0) * width)  # full bar = 2x threshold
    mark = width // 2  # threshold sits in the middle
    cells = ["#" if i < filled else "-" for i in range(width)]
    cells[mark] = "|"
    return "".join(cells)


def run_live(
    detector: Detector, device: int | str | None = None, duration_s: float | None = None
) -> None:
    try:
        import sounddevice as sd
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit("Live mode needs sounddevice: pip install 'motorsound[live]'") from exc

    a = detector.cfg.audio
    win, hop = int(a.window_s * a.sample_rate), int(a.hop_s * a.sample_rate)
    blocks: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):  # noqa: ARG001 - sounddevice signature
        if status:
            print(status, file=sys.stderr)
        blocks.put(indata.mean(axis=1).copy())

    buf = np.zeros(0, dtype=np.float32)
    detector.monitor.reset()
    t0, i = time.monotonic(), 0
    print(
        f"Listening at {a.sample_rate} Hz (Ctrl+C to stop). "
        f"Threshold = {detector.model.threshold:.2f}"
    )
    with sd.InputStream(
        samplerate=a.sample_rate,
        channels=1,
        dtype="float32",
        device=device,
        blocksize=hop,
        callback=callback,
    ):
        try:
            while duration_s is None or time.monotonic() - t0 < duration_s:
                buf = np.concatenate([buf, blocks.get()])
                while len(buf) >= win:
                    result = next(
                        detector.stream([buf[:win]], reset=False, start_time_s=i * a.hop_s)
                    )
                    buf = buf[hop:]
                    color = RED if result.state is State.FAULT else GREEN
                    print(
                        f"\r{i * a.hop_s:7.1f}s  {_bar(result.smoothed_ratio)}  "
                        f"{result.smoothed_ratio:5.2f}x thr  {color}{result.state.value:6s}{RESET}",
                        end="",
                        flush=True,
                    )
                    i += 1
        except KeyboardInterrupt:
            pass
    print()
