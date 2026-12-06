"""Command-line interface: ``motorsound <command> --help``."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from . import __version__
from .config import load_config


def _wavs(paths: list[str]) -> list[Path]:
    """Expand a mix of files and directories into a sorted list of .wav files."""
    files: list[Path] = []
    for p in map(Path, paths):
        files.extend(sorted(p.rglob("*.wav")) if p.is_dir() else [p])
    if not files:
        raise SystemExit(f"No .wav files found in {paths}")
    return files


# ------------------------------------------------------------------ commands
def cmd_synth(args: argparse.Namespace) -> None:
    import soundfile as sf

    from .synth import generate_transition_clip, write_dataset

    root = write_dataset(
        args.out,
        n_normal=args.n_normal,
        n_abnormal=args.n_abnormal,
        duration_s=args.duration,
        seed=args.seed,
    )
    print(f"Synthetic dataset written to {root}")
    demo_dir = Path(args.out) / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    for fault in ("bearing", "imbalance", "rubbing"):
        y = generate_transition_clip(30.0, fault, onset_s=12.0, ramp_s=6.0, seed=args.seed + 1)
        sf.write(demo_dir / f"motor_{fault}_onset12s.wav", y, 16_000, subtype="PCM_16")
    print(f"Demo clips (healthy -> fault at 12 s) written to {demo_dir}")


def cmd_train(args: argparse.Namespace) -> None:
    from .pipeline import train_detector

    files = _wavs(args.normal)
    det = train_detector(files, load_config(args.config), seed=args.seed)
    det.save(args.out)
    m = det.model.meta
    print(
        f"Trained on {m['n_train_files']} files ({m['n_train']} windows); "
        f"threshold = {det.model.threshold:.3f} from {m['n_val_files']} held-out files. "
        f"Saved to {args.out}"
    )


def cmd_score(args: argparse.Namespace) -> None:
    from .pipeline import Detector

    det = Detector.load(args.model)
    writer = None
    if args.csv:
        fh = open(args.csv, "w", newline="", encoding="utf-8")  # noqa: SIM115 - closed below
        writer = csv.writer(fh)
        writer.writerow(["file", "time_s", "score", "ratio", "smoothed_ratio", "state"])
    for path in _wavs(args.files):
        results = det.run(det.load_file(path))
        peak = max(r.smoothed_ratio for r in results)
        verdict = "FAULT" if any(r.state.value == "FAULT" for r in results) else "NORMAL"
        print(f"{verdict:6s}  peak {peak:5.2f}x thr  {path}")
        if args.verbose:
            for r in results:
                print(
                    f"   {r.time_s:7.1f}s  {r.ratio:5.2f}x  "
                    f"ema {r.smoothed_ratio:5.2f}x  {r.state.value}"
                )
        if writer:
            for r in results:
                writer.writerow(
                    [
                        path,
                        f"{r.time_s:.2f}",
                        f"{r.score:.4f}",
                        f"{r.ratio:.4f}",
                        f"{r.smoothed_ratio:.4f}",
                        r.state.value,
                    ]
                )
    if writer:
        fh.close()


def cmd_evaluate(args: argparse.Namespace) -> None:
    from .evaluate import evaluate_dataset, results_table

    results = evaluate_dataset(
        args.root, load_config(args.config), out_dir=args.out, seed=args.seed
    )
    print()
    print(results_table(results))


def cmd_download(args: argparse.Namespace) -> None:
    from .download import download_mimii

    download_mimii(args.machine, args.snr, args.out, keep_zip=args.keep_zip)


def cmd_live(args: argparse.Namespace) -> None:
    from .live import run_live
    from .pipeline import Detector

    run_live(Detector.load(args.model), device=args.device, duration_s=args.seconds)


def cmd_dashboard(args: argparse.Namespace) -> None:
    app = Path(__file__).with_name("dashboard.py")
    sys.exit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(app),
                "--client.toolbarMode",
                "minimal",
                *args.extra,
            ]
        )
    )


# -------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="motorsound", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("synth", help="generate a synthetic dataset and demo clips")
    s.add_argument("--out", default="data/synthetic")
    s.add_argument("--n-normal", type=int, default=120)
    s.add_argument("--n-abnormal", type=int, default=30)
    s.add_argument("--duration", type=float, default=10.0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_synth)

    s = sub.add_parser("train", help="fit a model on healthy recordings")
    s.add_argument("normal", nargs="+", help="healthy .wav files or folders")
    s.add_argument("--out", default="models/model.npz")
    s.add_argument("--config", default=None, help="YAML overrides (see configs/default.yaml)")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("score", help="score recordings with a trained model")
    s.add_argument("files", nargs="+", help=".wav files or folders")
    s.add_argument("--model", default="models/model.npz")
    s.add_argument("--csv", default=None, help="write per-window results to this CSV")
    s.add_argument("-v", "--verbose", action="store_true", help="print every window")
    s.set_defaults(func=cmd_score)

    s = sub.add_parser("evaluate", help="benchmark on a MIMII-style dataset")
    s.add_argument("root", help="folder containing <machine>/<id>/{normal,abnormal}")
    s.add_argument("--out", default="results")
    s.add_argument("--config", default=None)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("download-mimii", help="download one MIMII archive from Zenodo")
    s.add_argument("--machine", default="pump", choices=["fan", "pump", "slider", "valve"])
    s.add_argument("--snr", default="6", choices=["-6", "0", "6"])
    s.add_argument("--out", default="data/mimii")
    s.add_argument("--keep-zip", action="store_true")
    s.set_defaults(func=cmd_download)

    s = sub.add_parser("live", help="monitor a microphone in real time")
    s.add_argument("--model", default="models/model.npz")
    s.add_argument("--device", default=None, help="input device index or name")
    s.add_argument("--seconds", type=float, default=None, help="stop after N seconds")
    s.set_defaults(func=cmd_live)

    s = sub.add_parser("dashboard", help="open the interactive dashboard (Streamlit)")
    s.add_argument("extra", nargs=argparse.REMAINDER, help="arguments passed to streamlit")
    s.set_defaults(func=cmd_dashboard)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
