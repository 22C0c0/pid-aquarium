import pytest
from pid_aquarium.tuner import ZieglerNicholsTuner, run_auto_tune_sim
from pid_aquarium.tank import TankSystem


class TestZieglerNicholsTuner:
    def test_initial_state(self):
        tuner = ZieglerNicholsTuner()
        assert not tuner.is_tuning
        assert not tuner.is_done
        assert tuner.phase == "pre_relay"

    def test_start(self):
        tuner = ZieglerNicholsTuner()
        tuner.start()
        assert tuner.phase == "pre_relay"

    def test_relay_output_pre_relay(self):
        tuner = ZieglerNicholsTuner()
        tuner.start()
        u = tuner.relay_output(0.3, 0.01)
        assert 0 <= u <= 1

    def test_relay_output_after_done(self):
        tuner = ZieglerNicholsTuner()
        tuner._phase = "done"
        u = tuner.relay_output(0.3, 0.01)
        assert u == 0.0

    def test_get_parameters_empty_when_not_done(self):
        tuner = ZieglerNicholsTuner()
        params = tuner.get_parameters(0.01)
        assert params == {}

    def test_progress_pre_relay(self):
        tuner = ZieglerNicholsTuner()
        assert tuner.progress == 0.0

    def test_progress_done(self):
        tuner = ZieglerNicholsTuner()
        tuner._phase = "done"
        assert tuner.progress == 1.0

    def test_reset(self):
        tuner = ZieglerNicholsTuner()
        tuner.start()
        tuner.relay_output(0.3, 0.01)
        tuner.reset()
        assert tuner._step == 0
        assert tuner._phase == "pre_relay"


class TestRunAutoTuneSim:
    def test_runs_without_error(self):
        tank = TankSystem()
        tuner = ZieglerNicholsTuner(max_steps=1000)
        params = run_auto_tune_sim(tuner, tank, 0.4, 0.01)
        assert params is None or isinstance(params, dict)
