import pytest
import numpy as np
from pid_aquarium.tank import TankSystem, CascadeTankSystem


class TestTankSystem:
    def test_initial_state(self):
        tank = TankSystem()
        assert tank.h == 0.0

    def test_step_fills_tank(self):
        tank = TankSystem()
        h = tank.step(1.0, 0.0, 0.01)
        assert h > 0.0
        assert h <= tank.h_max

    def test_step_with_disturbance(self):
        tank = TankSystem()
        h_no_dist = tank.step(1.0, 0.0, 0.01)
        tank.h = 0.0
        h_dist = tank.step(1.0, 0.005, 0.01)
        assert h_dist < h_no_dist

    def test_clamp_max_height(self):
        tank = TankSystem()
        for _ in range(10000):
            tank.step(1.0, 0.0, 0.01)
        assert tank.h <= tank.h_max + 1e-9

    def test_clamp_min_height(self):
        tank = TankSystem(h=0.05)
        for _ in range(1000):
            tank.step(0.0, 0.0, 0.01)
        assert tank.h >= 0.0

    def test_clone(self):
        tank = TankSystem(h=0.3)
        clone = tank.clone()
        assert clone.h == 0.3
        assert clone.A == tank.A
        clone.step(1.0, 0.0, 0.01)
        assert clone.h != tank.h

    def test_steady_state_pump(self):
        tank = TankSystem()
        u = tank.steady_state_pump(0.3)
        assert 0 < u < 1

    def test_linearized_dh_dh(self):
        tank = TankSystem()
        dh = tank.linearized_dh_dh(0.3)
        assert dh < 0


class TestCascadeTankSystem:
    def test_initial_state(self):
        cascade = CascadeTankSystem()
        assert cascade.h == 0.0
        assert cascade.h1 == 0.0

    def test_step_fills_both_tanks(self):
        cascade = CascadeTankSystem()
        h1, h2 = cascade.step(1.0, 0.0, 0.01)
        assert h1 > 0.0
        assert h2 >= 0.0

    def test_reset(self):
        cascade = CascadeTankSystem()
        cascade.step(1.0, 0.0, 0.01)
        cascade.reset()
        assert cascade.h == 0.0
        assert cascade.h1 == 0.0
