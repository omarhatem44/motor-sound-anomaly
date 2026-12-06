import numpy as np
import pytest

from motorsound.config import ModelConfig
from motorsound.model import GaussianModel, build_std_floor


@pytest.fixture()
def healthy():
    rng = np.random.default_rng(0)
    return rng.normal(loc=5.0, scale=2.0, size=(2000, 6))


def test_healthy_scores_near_one(healthy):
    m = GaussianModel.fit(healthy, std_floor=0.0)
    assert m.score(healthy).mean() == pytest.approx(0.95, abs=0.1)


def test_shifted_data_scores_high(healthy):
    m = GaussianModel.fit(healthy, std_floor=0.0)
    assert (m.ratio(healthy + 10.0) > 1).all()


def test_threshold_is_quantile_of_calibration(healthy):
    m = GaussianModel.fit(
        healthy[:1500], std_floor=0.0, X_val=healthy[1500:], threshold_quantile=0.95
    )
    assert np.mean(m.score(healthy[1500:]) <= m.threshold) == pytest.approx(0.95, abs=0.01)
    assert m.meta["calibration_set"] == "held-out"


def test_margin_scales_threshold(healthy):
    a = GaussianModel.fit(healthy, std_floor=0.0, threshold_margin=1.0)
    b = GaussianModel.fit(healthy, std_floor=0.0, threshold_margin=1.5)
    assert b.threshold == pytest.approx(1.5 * a.threshold)


def test_std_floor_applied():
    X = np.ones((10, 3))
    X[:, 0] += np.linspace(0, 1e-6, 10)
    m = GaussianModel.fit(X, std_floor=np.array([0.5, 0.5, 0.5]))
    np.testing.assert_allclose(m.std, 0.5)


def test_build_std_floor_layout():
    f = build_std_floor(
        4, ModelConfig(std_floor_mel_db=1, std_floor_rms_db=2, std_floor_centroid_khz=0.1)
    )
    np.testing.assert_allclose(f, [1, 1, 1, 1, 2, 0.1])


def test_save_load_roundtrip(tmp_path, healthy):
    m = GaussianModel.fit(healthy, std_floor=0.0, feature_names=list("abcdef"))
    path = m.save(tmp_path / "m.npz", extra_meta={"note": "x"})
    m2 = GaussianModel.load(path)
    np.testing.assert_allclose(m2.mean, m.mean)
    np.testing.assert_allclose(m2.std, m.std)
    assert m2.threshold == pytest.approx(m.threshold)
    assert m2.feature_names == list("abcdef") and m2.meta["note"] == "x"


def test_top_deviations(healthy):
    m = GaussianModel.fit(healthy, std_floor=0.0, feature_names=list("abcdef"))
    x = m.mean.copy()
    x[3] += 20
    assert m.top_deviations(x, k=1)[0][0] == "d"


@pytest.mark.parametrize("q", [0.5, 1.0])
def test_invalid_quantile(healthy, q):
    with pytest.raises(ValueError):
        GaussianModel.fit(healthy, std_floor=0.0, threshold_quantile=q)
