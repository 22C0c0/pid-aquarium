import pytest
import numpy as np
from pid_aquarium.pid import (
    PIDController, PIController, PDController,
    FeedforwardPIDController, create_controller,
)
from pid_aquarium.tank import TankSystem


class TestPIDController:
    def test_initial_state(self):
        pid = PIDController()
        assert pid.setpoint == 0.4

    def test_reset(self):
        pid = PIDController()
        pid._integral = 5.0
        pid.reset()
        assert pid._integral == 0.0

    def test_update_returns_output(self):
        pid = PIDController()
        u = pid.update(0.3, 0.01)
        assert pid.output_min <= u <= pid.output_max

    def test_integral_windup_prevented(self):
        pid = PIDController(Kp=0.0, Ki=100.0)
        for _ in range(1000):
            pid.update(0.0, 0.01)
        assert pid._integral < 1.0

    def test_tracking_setpoint(self):
        pid = PIDController(Kp=10.0, Ki=1.0, Kd=0.0)
        tank = TankSystem()
        for _ in range(3000):
            u = pid.update(tank.h, 0.01)
            tank.step(u, 0.0, 0.01)
        assert 0.25 < tank.h < 0.45

    def test_to_dict(self):
        pid = PIDController(Kp=1.0, Ki=2.0, Kd=3.0, setpoint=0.5)
        d = pid.to_dict()
        assert d['Kp'] == 1.0
        assert d['Ki'] == 2.0
        assert d['Kd'] == 3.0
        assert d['setpoint'] == 0.5

    def test_from_dict(self):
        pid = PIDController()
        pid.from_dict({'Kp': 5.0, 'Ki': 1.0, 'Kd': 0.5, 'setpoint': 0.6})
        assert pid.Kp == 5.0
        assert pid.Ki == 1.0
        assert pid.Kd == 0.5
        assert pid.setpoint == 0.6


class TestPIController:
    def test_update(self):
        pi = PIController(Kp=5.0, Ki=1.0)
        u = pi.update(0.3, 0.01)
        assert pi.output_min <= u <= pi.output_max

    def test_no_derivative(self):
        pi = PIController()
        assert not hasattr(pi, 'Kd')

    def test_to_dict(self):
        pi = PIController(Kp=2.0, Ki=1.0)
        d = pi.to_dict()
        assert d['Kd'] == 0.0


class TestPDController:
    def test_update(self):
        pd = PDController(Kp=5.0, Kd=1.0)
        u = pd.update(0.3, 0.01)
        assert pd.output_min <= u <= pd.output_max

    def test_no_integral(self):
        pd = PDController()
        assert not hasattr(pd, '_integral')


class TestFeedforwardPIDController:
    def test_update_with_tank(self):
        tank = TankSystem()
        ff = FeedforwardPIDController(tank=tank)
        ff.pid = PIDController(Kp=5.0, Ki=0.0, Kd=0.0)
        u = ff.update(0.3, 0.01)
        assert 0 <= u <= 1

    def test_delegates_reset(self):
        pid = PIDController()
        pid._integral = 5.0
        ff = FeedforwardPIDController(pid=pid)
        ff.reset()
        assert pid._integral == 0.0


class TestCreateController:
    def test_create_pid(self):
        ctrl = create_controller('PID')
        from pid_aquarium.pid import PIDController
        assert isinstance(ctrl, PIDController)

    def test_create_pi(self):
        ctrl = create_controller('PI')
        assert isinstance(ctrl, PIController)

    def test_create_pd(self):
        ctrl = create_controller('PD')
        assert isinstance(ctrl, PDController)

    def test_create_feedforward(self):
        tank = TankSystem()
        ctrl = create_controller('PID+FF', tank=tank)
        assert isinstance(ctrl, FeedforwardPIDController)
