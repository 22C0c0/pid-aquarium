from dataclasses import dataclass, field
import numpy as np

from .config import Config


@dataclass
class TankSystem:
    A: float = Config.TANK_AREA
    h_max: float = Config.TANK_MAX_HEIGHT
    C_out: float = Config.TANK_OUTLET_COEFF
    Q_pump_max: float = Config.TANK_PUMP_MAX_FLOW
    h: float = 0.0

    def step(self, Q_in_norm: float, Q_disturb: float, dt: float) -> float:
        pump_flow = np.clip(Q_in_norm, 0.0, 1.0) * self.Q_pump_max
        Q_out = self.C_out * np.sqrt(max(self.h, 0.0))
        dh = (pump_flow - Q_out - Q_disturb) / self.A
        self.h = np.clip(self.h + dh * dt, 0.0, self.h_max)
        return self.h

    def clone(self) -> 'TankSystem':
        return TankSystem(
            A=self.A, h_max=self.h_max,
            C_out=self.C_out, Q_pump_max=self.Q_pump_max,
            h=self.h
        )

    def linearized_dh_dh(self, h0: float) -> float:
        if h0 <= 0:
            return 0.0
        return -self.C_out / (2.0 * np.sqrt(h0) * self.A)

    def steady_state_pump(self, h_target: float, Q_disturb: float = 0.0) -> float:
        Q_out_target = self.C_out * np.sqrt(max(h_target, 0.0))
        return (Q_out_target + Q_disturb) / self.Q_pump_max


@dataclass
class CascadeTankSystem:
    tank1: TankSystem = field(default_factory=TankSystem)
    tank2: TankSystem = field(
        default_factory=lambda: TankSystem(
            A=Config.CASCADE_AREA,
            h_max=Config.CASCADE_MAX_HEIGHT,
            C_out=Config.CASCADE_OUTLET_COEFF,
        )
    )

    def step(self, Q_in_norm: float, Q_disturb: float, dt: float) -> tuple[float, float]:
        h1 = self.tank1.step(Q_in_norm, Q_disturb, dt)
        Q_out1 = self.tank1.C_out * np.sqrt(max(self.tank1.h, 0.0))
        h2 = self.tank2.step(Q_out1 / self.tank2.Q_pump_max, 0.0, dt)
        return h1, h2

    @property
    def h(self) -> float:
        return self.tank2.h

    @property
    def h1(self) -> float:
        return self.tank1.h

    def reset(self):
        self.tank1.h = 0.0
        self.tank2.h = 0.0
