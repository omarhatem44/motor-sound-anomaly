import pytest

from motorsound.alert import AlertMonitor, State
from motorsound.config import AlertConfig


def run(ratios, **kw):
    mon = AlertMonitor(AlertConfig(**kw))
    return mon, [mon.update(r, time_s=i).state for i, r in enumerate(ratios)]


def test_stays_normal_on_healthy():
    _, states = run([0.5, 0.7, 0.9, 0.6] * 10)
    assert set(states) == {State.NORMAL}


def test_single_spike_is_ignored():
    _, states = run([0.5] * 5 + [2.5] + [0.5] * 5, ema_alpha=0.3, min_consecutive=2)
    assert State.FAULT not in states


def test_sustained_fault_raises_then_clears():
    mon, states = run([0.5] * 5 + [3.0] * 10 + [0.3] * 15, ema_alpha=0.5, min_consecutive=2)
    assert states[-1] is State.NORMAL and State.FAULT in states
    assert [e.state for e in mon.events] == [State.FAULT, State.NORMAL]


def test_hysteresis_prevents_flicker():
    # Hovering between off_ratio and on_ratio after a fault must keep FAULT.
    _, states = run(
        [3.0] * 6 + [0.9] * 20, ema_alpha=1.0, on_ratio=1.0, off_ratio=0.8, min_consecutive=1
    )
    assert states[-1] is State.FAULT


def test_min_consecutive_delays_alarm():
    _, s1 = run([2.0] * 3, ema_alpha=1.0, min_consecutive=1)
    _, s3 = run([2.0] * 3, ema_alpha=1.0, min_consecutive=3)
    assert s1 == [State.FAULT] * 3
    assert s3 == [State.NORMAL, State.NORMAL, State.FAULT]


def test_ema_value():
    mon = AlertMonitor(AlertConfig(ema_alpha=0.5))
    mon.update(1.0)
    assert mon.update(3.0).smoothed_ratio == pytest.approx(2.0)


def test_reset():
    mon, _ = run([3.0] * 5, ema_alpha=1.0, min_consecutive=1)
    mon.reset()
    assert mon.state is State.NORMAL and mon.smoothed is None and not mon.events


@pytest.mark.parametrize(
    "kw", [{"ema_alpha": 0.0}, {"off_ratio": 1.2, "on_ratio": 1.0}, {"min_consecutive": 0}]
)
def test_invalid_config(kw):
    with pytest.raises(ValueError):
        AlertMonitor(AlertConfig(**kw))
