# Motor Sound Anomaly Detector

[![CI](https://github.com/omarhatem44/motor-sound-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/omarhatem44/motor-sound-anomaly/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Detect electric-motor faults by listening, using only recordings of a healthy motor.**

Labelled fault recordings are rare and expensive: you cannot break a production
motor to collect them. This project learns what a *healthy* motor sounds like and
raises an alarm when the sound drifts too far from it. It runs on any microphone,
needs no GPU, and every decision can be explained in terms of frequency bands.

![Dashboard demo: a healthy motor develops a bearing fault at 12 s](docs/demo.gif)

## How it works

```mermaid
flowchart LR
    A["🎤 Audio<br/>16 kHz mono<br/>1 s windows, 0.5 s hop"] --> B["📊 Features<br/>64 log-mel bands<br/>+ RMS + centroid"]
    B --> C["🧠 Healthy-sound model<br/>Gaussian per feature<br/>score = RMS of z-scores"]
    C --> D["🚨 Alert<br/>EMA smoothing<br/>+ hysteresis"]
    D --> E["NORMAL / FAULT<br/>dashboard · CLI · log"]
```

| Stage | What happens | Why |
|---|---|---|
| **Audio** | Resample to 16 kHz mono, cut into 1 s windows every 0.5 s. | Long enough to cover many shaft revolutions; short enough to react in about a second. |
| **Features** | Mean log-mel energy in 64 bands, plus RMS loudness (dB) and spectral centroid (kHz): 66 numbers per window. | Faults show up as energy in specific bands (bearing ringing at 3-4 kHz, imbalance at shaft speed, rubbing as broadband bursts). |
| **Model** | Fit a mean and standard deviation per feature on healthy audio. Score = √(mean(z²)). A per-feature *std floor* stops near-constant features from producing huge z-scores. | Transparent, trains in seconds, needs no fault labels, and the largest z-scores tell you *which band* changed. |
| **Threshold** | 99th percentile of scores on healthy recordings that were **held out** from fitting, × 1.1 safety margin. | Calibrated on unseen data, so the false alarm rate on healthy audio is known. Held out by recording, not by window, to avoid leakage between overlapping windows. |
| **Alert** | EMA of score/threshold (α = 0.3); FAULT when it stays ≥ 1.0, NORMAL again only when it stays < 0.8, each for 2 windows in a row. | One loud bang does not trigger an alarm, and the state does not flicker around the threshold. |

Every number above is a setting in [`configs/default.yaml`](configs/default.yaml).

## Results

Protocol (the standard one for unsupervised machine-sound anomaly detection): for each
machine, the test set is every abnormal clip plus the same number of normal clips; the
model trains on the remaining normal clips only. **ROC-AUC / pAUC** rank clips by mean
window score (threshold-free). **Alarm TPR / FPR** replay the real alert logic on every
test clip: a clip counts as "alarmed" if the detector ever reaches FAULT.

### Synthetic motor (included, reproducible in about 30 s)

Two motor profiles (1,500 and 2,900 rpm), three fault types at random severity
(15 to 100 %), 10 s clips. See [`src/motorsound/synth.py`](src/motorsound/synth.py)
for the physics behind each sound.

| Machine | Train clips | Test (normal / abnormal) | ROC-AUC | pAUC (FPR≤0.1) | Alarm TPR | Alarm FPR |
|---|---:|---:|---:|---:|---:|---:|
| motor/id_00 | 90 | 30 / 30 | 0.916 | 0.895 | 0.73 | 0.00 |
| motor/id_02 | 90 | 30 / 30 | 0.979 | 0.965 | 0.90 | 0.00 |
| **mean** | | | **0.947** | **0.930** | **0.82** | **0.00** |

![ROC curves and score distribution on the synthetic dataset](docs/results/synthetic/roc.png)

Most missed faults are *mild imbalance*: imbalance mainly adds energy at shaft speed
(25-50 Hz), which falls into the lowest one or two mel bands, so a slight imbalance
barely moves a 66-feature average. See [Limitations](#limitations).

### MIMII (real industrial machines)

[MIMII](https://zenodo.org/records/3384388) (Purohit et al., 2019) has real recordings
of fans, pumps, slide rails and valves, with real faults such as clogging, leakage and
damaged blades. Reproduce on any part of it:

```bash
motorsound download-mimii --machine pump --snr 6      # ~7.7 GB, resumable, MD5-checked
motorsound evaluate data/mimii/6_dB --out results/mimii_pump_6dB
```

## Quick start

```bash
git clone https://github.com/omarhatem44/motor-sound-anomaly.git
cd motor-sound-anomaly
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[eval,dashboard]"

motorsound dashboard        # interactive demo, no data needed
```

### Use it on your own motor

```bash
# 1. Record a few minutes of the motor running normally (any .wav, any sample rate).
# 2. Train on those recordings only:
motorsound train recordings/healthy/ --out models/my_motor.npz

# 3. Check new recordings:
motorsound score recordings/today/ --model models/my_motor.npz --csv scores.csv

# 4. Or listen live from a microphone (pip install -e ".[live]"):
motorsound live --model models/my_motor.npz
```

Upload `models/my_motor.npz` and a recording in the dashboard sidebar to see it visually.

### All commands

| Command | Purpose |
|---|---|
| `motorsound synth` | Generate the synthetic dataset and three healthy → fault demo clips |
| `motorsound train` | Fit a model on healthy `.wav` files or folders |
| `motorsound score` | Score recordings, print a verdict per file, optional per-window CSV |
| `motorsound evaluate` | Benchmark on any `<machine>/<id>/{normal,abnormal}` folder tree |
| `motorsound download-mimii` | Download, verify and unpack one MIMII archive |
| `motorsound live` | Real-time monitoring from a microphone |
| `motorsound dashboard` | Interactive Streamlit dashboard |

## Project structure

```
motor-sound-anomaly/
├── src/motorsound/
│   ├── config.py       typed settings, YAML overrides
│   ├── audio.py        loading, resampling, windowing
│   ├── features.py     log-mel + RMS + spectral centroid
│   ├── model.py        per-feature Gaussian, threshold, save/load
│   ├── alert.py        EMA + hysteresis state machine
│   ├── pipeline.py     Detector: ties it all together, training
│   ├── datasets.py     MIMII-style discovery and splits
│   ├── evaluate.py     ROC-AUC, pAUC, alarm rates, plots
│   ├── synth.py        synthetic healthy and faulty motor sounds
│   ├── download.py     MIMII downloader
│   ├── live.py         microphone monitoring
│   ├── dashboard.py    Streamlit app
│   └── cli.py          `motorsound` command
├── tests/              pytest suite, one file per module
├── configs/default.yaml
├── scripts/record_demo.py   regenerates docs/demo.gif
└── docs/               demo GIF, screenshot, result plots
```

## Development

```bash
pip install -e ".[dev]"
pytest              # 48 tests, about 10 s
ruff check . && ruff format --check .
```

CI runs lint and tests on Python 3.10, 3.11 and 3.12 for every push and pull request.

## Limitations

- **One model per machine.** Healthy sound differs between motors, speeds and rooms;
  train on the motor (and position) you want to monitor.
- **Operating point changes look like faults.** A new speed or load is "different
  from healthy". Train on every normal operating condition, or train one model per condition.
- **Low-frequency faults are hard.** Shaft-speed components sit in the lowest mel bands.
  A larger `n_fft` or a dedicated low-frequency feature would help with imbalance.
- **Independent Gaussians ignore correlations between bands.** That keeps the model
  simple and explainable; a full-covariance (Mahalanobis) model or an autoencoder are
  natural next steps.

## Acknowledgements

- MIMII dataset: H. Purohit, R. Tanabe, K. Ichige, T. Endo, Y. Nikaido, K. Suefusa,
  Y. Kawaguchi, "MIMII Dataset: Sound Dataset for Malfunctioning Industrial Machine
  Investigation and Inspection", DCASE Workshop 2019. Licensed CC BY-SA 4.0; not
  redistributed here.
- Built with [librosa](https://librosa.org), [NumPy](https://numpy.org),
  [Streamlit](https://streamlit.io) and [scikit-learn](https://scikit-learn.org).

## License

[MIT](LICENSE)
