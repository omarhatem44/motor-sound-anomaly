import pytest

from motorsound.config import Config, load_config


def test_defaults_without_file():
    cfg = load_config(None)
    assert cfg.audio.sample_rate == 16_000
    assert cfg.features.n_mels == 64


def test_yaml_partial_override(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("features:\n  n_mels: 32\nalert:\n  ema_alpha: 0.5\n")
    cfg = load_config(path)
    assert cfg.features.n_mels == 32
    assert cfg.alert.ema_alpha == 0.5
    assert cfg.audio.window_s == 1.0  # untouched


def test_unknown_key_rejected():
    with pytest.raises(KeyError):
        Config.from_dict({"features": {"n_mel": 32}})


def test_roundtrip(tmp_path):
    cfg = Config.from_dict({"model": {"threshold_quantile": 0.95}})
    cfg.to_yaml(tmp_path / "c.yaml")
    assert load_config(tmp_path / "c.yaml") == cfg


def test_shipped_default_yaml_matches_code():
    from pathlib import Path

    shipped = Path(__file__).parents[1] / "configs" / "default.yaml"
    assert load_config(shipped) == Config()
