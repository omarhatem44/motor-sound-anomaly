import numpy as np
import pytest

from motorsound.synth import FAULTS, generate_clip, generate_transition_clip


def test_deterministic_with_seed():
    a = generate_clip(1.0, seed=3)
    b = generate_clip(1.0, seed=3)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("fault", FAULTS)
def test_fault_changes_signal_and_stays_in_range(fault):
    y = generate_clip(2.0, fault=fault, severity=1.0, seed=3)
    assert y.dtype == np.float32 and len(y) == 32_000
    assert np.max(np.abs(y)) <= 1.0
    assert not np.allclose(y, generate_clip(2.0, seed=3))


def test_unknown_fault():
    with pytest.raises(ValueError):
        generate_clip(1.0, fault="melted")


def test_transition_is_healthy_before_onset():
    healthy = generate_clip(4.0, seed=5)
    trans = generate_transition_clip(4.0, "bearing", onset_s=2.0, ramp_s=1.0, seed=5)
    # Before onset the fault envelope is zero, so the signals agree up to the
    # extra random draws the fault consumes (noise differs, structure does not).
    assert np.std(trans[:16_000]) == pytest.approx(np.std(healthy[:16_000]), rel=0.15)
    assert np.std(trans[-16_000:]) > np.std(healthy[-16_000:])
