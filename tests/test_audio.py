import numpy as np
import pytest
import soundfile as sf

from motorsound.audio import frame_signal, load_audio, window_times


def test_frame_shapes_and_overlap():
    y = np.arange(16_000 * 3, dtype=np.float32)
    w = frame_signal(y, 16_000, 1.0, 0.5)
    assert w.shape == (5, 16_000)
    np.testing.assert_array_equal(w[1, :8000], w[0, 8000:])


def test_short_signal_is_padded_to_one_window():
    w = frame_signal(np.ones(100, dtype=np.float32), 16_000, 1.0, 0.5)
    assert w.shape == (1, 16_000)
    assert w[0, :100].sum() == 100 and w[0, 100:].sum() == 0


def test_window_times():
    np.testing.assert_allclose(window_times(3, 0.5), [0.0, 0.5, 1.0])


def test_load_downmix_and_resample(tmp_path):
    sr = 48_000
    t = np.arange(sr) / sr
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.zeros_like(t)], axis=1) * 0.5
    sf.write(tmp_path / "s.wav", stereo, sr)

    mono = load_audio(tmp_path / "s.wav", 16_000)
    assert mono.dtype == np.float32 and mono.ndim == 1
    assert abs(len(mono) - 16_000) <= 1
    assert np.max(np.abs(mono)) == pytest.approx(0.25, abs=0.02)  # averaged with silence

    left = load_audio(tmp_path / "s.wav", 16_000, channel=0)
    assert np.max(np.abs(left)) == pytest.approx(0.5, abs=0.03)

    with pytest.raises(ValueError):
        load_audio(tmp_path / "s.wav", 16_000, channel=5)
