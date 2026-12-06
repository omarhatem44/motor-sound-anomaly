import numpy as np
import pytest

from motorsound.config import FeatureConfig
from motorsound.features import FeatureExtractor

SR = 16_000


@pytest.fixture(scope="module")
def fx():
    return FeatureExtractor(FeatureConfig(), SR)


def tone(freq, amp=0.5):
    t = np.arange(SR) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_shape_and_names(fx):
    X = fx.transform(np.stack([tone(440), tone(880)]))
    assert X.shape == (2, 66) == (2, fx.n_features)
    assert fx.feature_names[-2:] == ["rms_db", "centroid_khz"]
    assert np.isfinite(X).all()


def test_rms_db_of_sine(fx):
    x = fx.transform(tone(1000, amp=1.0))[0]
    assert x[-2] == pytest.approx(10 * np.log10(0.5), abs=0.05)  # sine power = A^2 / 2


def test_centroid_tracks_tone_frequency(fx):
    x = fx.transform(tone(2000))[0]
    assert x[-1] == pytest.approx(2.0, abs=0.05)


def test_loudest_mel_band_matches_tone(fx):
    x = fx.transform(tone(1000))[0]
    peak = fx.mel_band_centers_hz[np.argmax(x[:64])]
    assert 800 < peak < 1200


def test_silence_is_finite(fx):
    assert np.isfinite(fx.transform(np.zeros(SR, dtype=np.float32))).all()
