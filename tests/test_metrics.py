import pytest
from pid_aquarium.metrics import Metrics


class TestMetrics:
    def test_initial_values(self):
        m = Metrics()
        assert m.overshoot == 0.0
        assert m.settling_time is None
        assert m.steady_error == 0.0

    def test_reset(self):
        m = Metrics()
        m.reset(0.5, 10.0)
        assert m.setpoint == 0.5

    def test_overshoot_detected(self):
        m = Metrics()
        m.reset(0.4, 0.0)
        for t in range(100):
            m.update(0.5, t * 0.01, 0.01)  # h > setpoint
        assert m.overshoot > 0.0

    def test_no_overshoot_when_below(self):
        m = Metrics()
        m.reset(0.4, 0.0)
        m.update(0.3, 1.0, 0.01)
        assert m.overshoot == 0.0

    def test_settling_time(self):
        m = Metrics()
        m.reset(0.4, 0.0)
        for t in range(500):
            m.update(0.4, t * 0.01, 0.01)
        assert m.settling_time is not None

    def test_steady_error_after_delay(self):
        m = Metrics()
        m.reset(0.4, 0.0)
        for t in range(2000):
            m.update(0.4, t * 0.01, 0.01)
        assert m.steady_error == 0.0
