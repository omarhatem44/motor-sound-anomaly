"""Physically-motivated synthetic motor sounds, for tests and offline demos.

This is *not* a substitute for real recordings; it exists so the whole
pipeline can be exercised (and demonstrated) without downloading 8 GB.

Healthy motor = sum of
    * mains hum at 2x line frequency and its harmonics (magnetostriction)
    * rotor harmonics k * f_rot
    * rotor slot passing tone with line-frequency sidebands
    * cooling-fan broadband noise, amplitude-modulated at blade-pass rate
    * background noise

Faults (each scaled by a severity in [0, 1], which may vary over time):
    * ``bearing``   outer-race defect: impulses at BPFO ringing a 3-4 kHz resonance
    * ``imbalance`` strong 1x component and 1x amplitude modulation
    * ``rubbing``   once-per-revolution broadband bursts and a 0.5x sub-harmonic
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

FAULTS = ("bearing", "imbalance", "rubbing")


@dataclass(frozen=True)
class MotorProfile:
    """Machine-level constants. Different ``id_*`` folders use different profiles."""

    line_hz: float = 50.0
    rpm_range: tuple[float, float] = (1440.0, 1500.0)
    n_slots: int = 28
    n_blades: int = 8
    bpfo_factor: float = 3.57  # outer-race defect frequency / shaft frequency
    noise_level: tuple[float, float] = (0.004, 0.010)


PROFILES = {
    "id_00": MotorProfile(),
    "id_02": MotorProfile(rpm_range=(2850.0, 2950.0), n_slots=36, n_blades=6, bpfo_factor=3.05),
}


def _tone(freq: np.ndarray | float, n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Sine with random start phase; ``freq`` may be a per-sample array (speed drift)."""
    inst = np.broadcast_to(np.asarray(freq, dtype=np.float64), (n,))
    phase = 2 * np.pi * np.cumsum(inst) / sr + rng.uniform(0, 2 * np.pi)
    return np.sin(phase)


def _band_noise(n: int, sr: int, lo: float, hi: float, rng: np.random.Generator) -> np.ndarray:
    sos = butter(4, [lo, min(hi, sr / 2 * 0.99)], btype="band", fs=sr, output="sos")
    x = sosfilt(sos, rng.standard_normal(n))
    return x / (np.std(x) + 1e-12)


def _as_envelope(severity: float | np.ndarray, n: int) -> np.ndarray:
    env = np.broadcast_to(np.asarray(severity, dtype=np.float64), (n,)).copy()
    return np.clip(env, 0.0, 1.0)


def generate_clip(
    duration_s: float,
    sample_rate: int = 16_000,
    fault: str | None = None,
    severity: float | np.ndarray = 1.0,
    profile: MotorProfile | None = None,
    seed: int | None = None,
) -> np.ndarray:
    """One mono clip in [-1, 1]. ``severity`` may be a per-sample envelope."""
    if fault is not None and fault not in FAULTS:
        raise ValueError(f"Unknown fault '{fault}', expected one of {FAULTS}")
    p = profile or MotorProfile()
    rng = np.random.default_rng(seed)
    sr, n = sample_rate, int(round(duration_s * sample_rate))
    t = np.arange(n) / sr

    # Shaft speed with slow random drift (a real motor never holds rpm exactly).
    f_rot0 = rng.uniform(*p.rpm_range) / 60.0
    drift = np.cumsum(rng.standard_normal(n)) / np.sqrt(sr) * 0.02
    f_rot = f_rot0 * (1.0 + drift - drift.mean())
    gain = lambda: rng.uniform(0.8, 1.2)  # noqa: E731 - per-component variation

    y = np.zeros(n)
    for k, amp in ((1, 0.050), (2, 0.020), (3, 0.010), (4, 0.005)):
        y += amp * gain() * _tone(2 * k * p.line_hz, n, sr, rng)
    for k in range(1, 7):
        y += 0.03 / k * gain() * _tone(k * f_rot, n, sr, rng)
    f_slot = p.n_slots * f_rot
    y += 0.020 * gain() * _tone(f_slot, n, sr, rng)
    y += 0.008 * gain() * _tone(f_slot - 2 * p.line_hz, n, sr, rng)
    y += 0.008 * gain() * _tone(f_slot + 2 * p.line_hz, n, sr, rng)
    fan_am = 1.0 + 0.2 * _tone(p.n_blades * f_rot, n, sr, rng)
    y += 0.020 * gain() * fan_am * _band_noise(n, sr, 150.0, 2500.0, rng)

    if fault is not None:
        env = _as_envelope(severity, n)
        y = _add_fault(y, fault, env, f_rot, p, sr, t, rng)

    y += rng.uniform(*p.noise_level) * rng.standard_normal(n)
    peak = np.max(np.abs(y))
    if peak > 0.99:
        y *= 0.99 / peak
    return y.astype(np.float32)


def _add_fault(
    y: np.ndarray,
    fault: str,
    env: np.ndarray,
    f_rot: np.ndarray,
    p: MotorProfile,
    sr: int,
    t: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(y)
    if fault == "bearing":
        # Impulse times at BPFO (with slip jitter), each ringing a resonance.
        rev = np.cumsum(f_rot * p.bpfo_factor) / sr
        hits = np.flatnonzero(np.diff(np.floor(rev)) > 0)
        hits = np.clip(hits + rng.integers(-8, 9, size=len(hits)), 0, n - 1)
        impulses = np.zeros(n)
        impulses[hits] = 1.0
        f_res, decay = rng.uniform(3000.0, 4000.0), rng.uniform(300.0, 600.0)
        tk = np.arange(int(0.02 * sr)) / sr
        kernel = np.exp(-decay * tk) * np.sin(2 * np.pi * f_res * tk)
        ringing = np.convolve(impulses, kernel)[:n]
        load_zone = 0.6 + 0.4 * _tone(f_rot, n, sr, rng)  # defect passes through load zone
        return y + 0.25 * env * load_zone * ringing

    if fault == "imbalance":
        one_x = _tone(f_rot, n, sr, rng)
        am = 1.0 + 0.35 * env * one_x
        return y * am + 0.25 * env * one_x

    # rubbing: a burst on a random subset of revolutions + 0.5x sub-harmonic
    rev = np.cumsum(f_rot) / sr
    starts = np.flatnonzero(np.diff(np.floor(rev)) > 0)
    starts = starts[rng.random(len(starts)) < 0.6]
    gate = np.zeros(n)
    burst = int(0.004 * sr)
    for s in starts:
        gate[s : s + burst] = 1.0
    rub = gate * _band_noise(n, sr, 1000.0, 6000.0, rng)
    sub = _tone(0.5 * f_rot, n, sr, rng)
    return y + env * (0.12 * rub + 0.04 * sub)


def generate_transition_clip(
    duration_s: float = 30.0,
    fault: str = "bearing",
    onset_s: float = 12.0,
    ramp_s: float = 6.0,
    sample_rate: int = 16_000,
    profile: MotorProfile | None = None,
    seed: int | None = 0,
) -> np.ndarray:
    """Healthy motor that develops ``fault`` at ``onset_s``.

    Severity ramps linearly from 0 to 1 over ``ramp_s`` seconds.
    """
    n = int(round(duration_s * sample_rate))
    t = np.arange(n) / sample_rate
    env = np.clip((t - onset_s) / max(ramp_s, 1e-6), 0.0, 1.0)
    return generate_clip(duration_s, sample_rate, fault, env, profile, seed)


def write_dataset(
    root: str | Path,
    machine: str = "motor",
    machine_ids: tuple[str, ...] = ("id_00", "id_02"),
    n_normal: int = 120,
    n_abnormal: int = 30,
    duration_s: float = 10.0,
    sample_rate: int = 16_000,
    severity_range: tuple[float, float] = (0.15, 1.0),
    seed: int = 0,
) -> Path:
    """Write a dataset in the MIMII folder layout so the same tools work on both.

    ``root/<machine>/<id>/normal/*.wav`` and ``root/<machine>/<id>/abnormal/<fault>_*.wav``
    """
    root = Path(root)
    rng = np.random.default_rng(seed)
    for mid in machine_ids:
        profile = PROFILES.get(mid, MotorProfile())
        base = root / machine / mid
        (base / "normal").mkdir(parents=True, exist_ok=True)
        (base / "abnormal").mkdir(parents=True, exist_ok=True)
        for i in range(n_normal):
            y = generate_clip(duration_s, sample_rate, None, 0.0, profile, int(rng.integers(2**31)))
            sf.write(base / "normal" / f"{i:05d}.wav", y, sample_rate, subtype="PCM_16")
        for i in range(n_abnormal):
            fault = FAULTS[i % len(FAULTS)]
            sev = float(rng.uniform(*severity_range))
            y = generate_clip(
                duration_s, sample_rate, fault, sev, profile, int(rng.integers(2**31))
            )
            sf.write(base / "abnormal" / f"{fault}_{i:05d}.wav", y, sample_rate, subtype="PCM_16")
    return root / machine
