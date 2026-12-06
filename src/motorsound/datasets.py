"""Dataset discovery and train/test splits for MIMII-style folders.

Expected layout (MIMII after unzipping, and our synthetic generator):

    <root>/.../<machine>/<id_XX>/normal/*.wav
    <root>/.../<machine>/<id_XX>/abnormal/*.wav

The split follows the usual unsupervised protocol: the test set holds every
abnormal clip plus the same number of normal clips; all remaining normal
clips are for training. Abnormal clips are never used for training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MachineSplit:
    machine: str  # e.g. "fan"
    machine_id: str  # e.g. "id_00"
    train_normal: list[Path]
    test_normal: list[Path]
    test_abnormal: list[Path]

    @property
    def name(self) -> str:
        return f"{self.machine}/{self.machine_id}"

    @property
    def test_files(self) -> list[Path]:
        return self.test_normal + self.test_abnormal

    @property
    def test_labels(self) -> np.ndarray:
        """0 = normal, 1 = abnormal, aligned with :attr:`test_files`."""
        return np.r_[np.zeros(len(self.test_normal)), np.ones(len(self.test_abnormal))].astype(int)


def find_machine_dirs(root: str | Path) -> list[Path]:
    """Every directory under ``root`` that has both ``normal/`` and ``abnormal/``."""
    root = Path(root)
    found = {
        p.parent for p in root.rglob("normal") if p.is_dir() and (p.parent / "abnormal").is_dir()
    }
    return sorted(found)


def _wavs(d: Path) -> list[Path]:
    return sorted(d.glob("*.wav"))


def split_machine(machine_dir: str | Path, seed: int = 0) -> MachineSplit:
    machine_dir = Path(machine_dir)
    normal, abnormal = _wavs(machine_dir / "normal"), _wavs(machine_dir / "abnormal")
    if not normal or not abnormal:
        raise ValueError(f"{machine_dir}: needs .wav files in both normal/ and abnormal/")
    if len(normal) <= len(abnormal):
        raise ValueError(f"{machine_dir}: need more normal than abnormal clips to train")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(normal))
    test_idx, train_idx = order[: len(abnormal)], order[len(abnormal) :]
    return MachineSplit(
        machine=machine_dir.parent.name,
        machine_id=machine_dir.name,
        train_normal=[normal[i] for i in sorted(train_idx)],
        test_normal=[normal[i] for i in sorted(test_idx)],
        test_abnormal=abnormal,
    )
