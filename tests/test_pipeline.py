import numpy as np

from motorsound.alert import State
from motorsound.datasets import find_machine_dirs, split_machine
from motorsound.evaluate import evaluate_dataset
from motorsound.pipeline import Detector, train_detector, train_detector_from_signals
from motorsound.synth import generate_clip, generate_transition_clip


def test_end_to_end_auc_on_synthetic(synth_root, tmp_path):
    results = evaluate_dataset(synth_root, out_dir=tmp_path)
    assert results[0].auc > 0.85
    assert (tmp_path / "metrics.json").exists() and (tmp_path / "roc.png").exists()


def test_train_save_load_consistent(synth_root, tmp_path):
    split = split_machine(find_machine_dirs(synth_root)[0])
    det = train_detector(split.train_normal)
    det.save(tmp_path / "m.npz")
    det2 = Detector.load(tmp_path / "m.npz")
    f = split.test_abnormal[0]
    np.testing.assert_allclose(det.score_file(f), det2.score_file(f), rtol=1e-5)
    assert det2.cfg == det.cfg


def test_alarm_fires_after_fault_onset():
    det = train_detector_from_signals([generate_clip(6.0, seed=s) for s in range(20)])
    y = generate_transition_clip(30.0, "bearing", onset_s=12.0, ramp_s=4.0, seed=99)
    res = det.run(y)
    first = next(r.time_s for r in res if r.state is State.FAULT)
    assert 10.0 <= first <= 20.0
    assert res[-1].state is State.FAULT


def test_stream_matches_batch():
    det = train_detector_from_signals([generate_clip(4.0, seed=s) for s in range(10)])
    y = generate_clip(5.0, fault="rubbing", seed=42)
    batch = det.run(y)
    streamed = list(det.stream(det.windows_from_signal(y)))
    np.testing.assert_allclose([r.ratio for r in batch], [r.ratio for r in streamed], rtol=1e-5)
    assert [r.state for r in batch] == [r.state for r in streamed]
