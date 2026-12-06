"""Benchmark the detector on every machine in a MIMII-style dataset.

For each ``<machine>/<id>``:
  1. train on healthy clips only,
  2. score each test clip (clip score = mean window score),
  3. report ROC-AUC and partial AUC (FPR <= 0.1), threshold-free metrics,
  4. replay the real alert logic on every test clip and report how many
     faulty clips raised an alarm (TPR) and how many healthy ones did (FPR).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .alert import State
from .config import Config
from .datasets import MachineSplit, find_machine_dirs, split_machine
from .pipeline import train_detector


@dataclass
class MachineResult:
    name: str
    n_train: int
    n_test_normal: int
    n_test_abnormal: int
    auc: float
    pauc: float
    alarm_tpr: float
    alarm_fpr: float
    threshold: float


def evaluate_split(split: MachineSplit, cfg: Config, seed: int = 0) -> tuple[MachineResult, dict]:
    from sklearn.metrics import roc_auc_score, roc_curve

    det = train_detector(split.train_normal, cfg, seed=seed)
    clip_scores, alarms = [], []
    for path in split.test_files:
        results = det.run(det.load_file(path))
        clip_scores.append(float(np.mean([r.score for r in results])))
        alarms.append(any(r.state is State.FAULT for r in results))
    y_true = split.test_labels
    scores, alarms = np.asarray(clip_scores), np.asarray(alarms)

    fpr, tpr, _ = roc_curve(y_true, scores)
    res = MachineResult(
        name=split.name,
        n_train=len(split.train_normal),
        n_test_normal=len(split.test_normal),
        n_test_abnormal=len(split.test_abnormal),
        auc=float(roc_auc_score(y_true, scores)),
        pauc=float(roc_auc_score(y_true, scores, max_fpr=0.1)),
        alarm_tpr=float(alarms[y_true == 1].mean()),
        alarm_fpr=float(alarms[y_true == 0].mean()),
        threshold=float(det.model.threshold),
    )
    curves = {
        "fpr": fpr,
        "tpr": tpr,
        "scores": scores,
        "labels": y_true,
        "threshold": res.threshold,
    }
    return res, curves


def evaluate_dataset(
    root: str | Path, cfg: Config | None = None, out_dir: str | Path | None = None, seed: int = 0
) -> list[MachineResult]:
    cfg = cfg or Config()
    machine_dirs = find_machine_dirs(root)
    if not machine_dirs:
        raise FileNotFoundError(f"No <id>/normal + <id>/abnormal folders found under {root}")

    results, curves = [], {}
    for d in machine_dirs:
        split = split_machine(d, seed=seed)
        print(f"[eval] {split.name}: {len(split.train_normal)} train, {len(split.test_files)} test")
        res, cur = evaluate_split(split, cfg, seed=seed)
        print(
            f"[eval] {split.name}: AUC={res.auc:.3f} pAUC={res.pauc:.3f} "
            f"alarm TPR={res.alarm_tpr:.2f} FPR={res.alarm_fpr:.2f}"
        )
        results.append(res)
        curves[res.name] = cur

    if out_dir is not None:
        write_report(results, curves, cfg, Path(out_dir), dataset=str(root))
    return results


def results_table(results: list[MachineResult]) -> str:
    lines = [
        "| Machine | Train clips | Test (normal / abnormal) | ROC-AUC | pAUC (FPR≤0.1) "
        "| Alarm TPR | Alarm FPR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.n_train} | {r.n_test_normal} / {r.n_test_abnormal} | {r.auc:.3f} "
            f"| {r.pauc:.3f} | {r.alarm_tpr:.2f} | {r.alarm_fpr:.2f} |"
        )
    mean = lambda k: np.mean([getattr(r, k) for r in results])  # noqa: E731
    lines.append(
        f"| **mean** | | | **{mean('auc'):.3f}** | **{mean('pauc'):.3f}** "
        f"| **{mean('alarm_tpr'):.2f}** | **{mean('alarm_fpr'):.2f}** |"
    )
    return "\n".join(lines)


def write_report(
    results: list[MachineResult], curves: dict, cfg: Config, out_dir: Path, dataset: str
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"dataset": dataset, "config": cfg.to_dict(), "results": [asdict(r) for r in results]}
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "metrics.md").write_text(results_table(results) + "\n", encoding="utf-8")
    _plot(curves, out_dir)
    print(f"[eval] report written to {out_dir}")


def _plot(curves: dict, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_roc, ax_hist) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, c in curves.items():
        ax_roc.plot(c["fpr"], c["tpr"], label=name, linewidth=1.8)
    ax_roc.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC per machine")
    ax_roc.legend(fontsize=8, loc="lower right")

    # Pool all machines on a common scale by dividing each by its own threshold.
    normal = np.concatenate(
        [c["scores"][c["labels"] == 0] / c["threshold"] for c in curves.values()]
    )
    abnormal = np.concatenate(
        [c["scores"][c["labels"] == 1] / c["threshold"] for c in curves.values()]
    )
    bins = np.linspace(0, max(normal.max(), abnormal.max()) * 1.05, 40)
    ax_hist.hist(normal, bins=bins, alpha=0.6, label="normal clips", color="#2a9d8f")
    ax_hist.hist(abnormal, bins=bins, alpha=0.6, label="abnormal clips", color="#e76f51")
    ax_hist.axvline(1.0, color="k", linestyle="--", linewidth=1, label="threshold")
    ax_hist.set(xlabel="Clip score / threshold", ylabel="Clips", title="Score distribution")
    ax_hist.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "roc.png", dpi=130)
    plt.close(fig)
