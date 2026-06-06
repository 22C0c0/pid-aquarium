from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np

from .config import Config


class Controller(ABC):
    setpoint: float

    @abstractmethod
    def update(self, measurement: float, dt: float) -> float:
        pass

    @abstractmethod
    def reset(self) -> None:
        pass


@dataclass
class PIDController(Controller):
    Kp: float = Config.PID_KP_DEFAULT
    Ki: float = Config.PID_KI_DEFAULT
    Kd: float = Config.PID_KD_DEFAULT
    setpoint: float = Config.PID_SETPOINT_DEFAULT
    output_min: float = Config.PID_OUTPUT_MIN
    output_max: float = Config.PID_OUTPUT_MAX
    tau_filter: float = Config.PID_TAU_FILTER

    _integral: float = 0.0
    _prev_error: float = 0.0
    _prev_deriv: float = 0.0

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_deriv = 0.0

    def update(self, measurement: float, dt: float) -> float:
        error = self.setpoint - measurement

        d_error = (error - self._prev_error) / dt if dt > 0 else 0.0
        deriv = self.tau_filter / (self.tau_filter + dt) * self._prev_deriv + \
                dt / (self.tau_filter + dt) * d_error
        self._prev_deriv = deriv
        self._prev_error = error

        self._integral += error * dt
        output_unsat = self.Kp * error + self.Ki * self._integral + self.Kd * deriv
        output = np.clip(output_unsat, self.output_min, self.output_max)

        if self.Ki > 0 and abs(output_unsat - output) > 1e-8:
            self._integral -= error * dt

        return output

    def to_dict(self) -> dict:
        return {'Kp': self.Kp, 'Ki': self.Ki, 'Kd': self.Kd, 'setpoint': self.setpoint}

    def from_dict(self, d: dict) -> None:
        self.Kp = d.get('Kp', self.Kp)
        self.Ki = d.get('Ki', self.Ki)
        self.Kd = d.get('Kd', self.Kd)
        self.setpoint = d.get('setpoint', self.setpoint)


@dataclass
class PIController(Controller):
    Kp: float = Config.PID_KP_DEFAULT
    Ki: float = Config.PID_KI_DEFAULT
    setpoint: float = Config.PID_SETPOINT_DEFAULT
    output_min: float = Config.PID_OUTPUT_MIN
    output_max: float = Config.PID_OUTPUT_MAX

    _integral: float = 0.0
    _prev_error: float = 0.0

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = 0.0

    def update(self, measurement: float, dt: float) -> float:
        error = self.setpoint - measurement
        self._prev_error = error

        self._integral += error * dt
        output_unsat = self.Kp * error + self.Ki * self._integral
        output = np.clip(output_unsat, self.output_min, self.output_max)

        if self.Ki > 0 and abs(output_unsat - output) > 1e-8:
            self._integral -= error * dt

        return output

    def to_dict(self) -> dict:
        return {'Kp': self.Kp, 'Ki': self.Ki, 'Kd': 0.0, 'setpoint': self.setpoint}

    def from_dict(self, d: dict) -> None:
        self.Kp = d.get('Kp', self.Kp)
        self.Ki = d.get('Ki', self.Ki)
        self.setpoint = d.get('setpoint', self.setpoint)


@dataclass
class PDController(Controller):
    Kp: float = Config.PID_KP_DEFAULT
    Kd: float = Config.PID_KD_DEFAULT
    setpoint: float = Config.PID_SETPOINT_DEFAULT
    output_min: float = Config.PID_OUTPUT_MIN
    output_max: float = Config.PID_OUTPUT_MAX
    tau_filter: float = Config.PID_TAU_FILTER

    _prev_error: float = 0.0
    _prev_deriv: float = 0.0

    def reset(self) -> None:
        self._prev_error = 0.0
        self._prev_deriv = 0.0

    def update(self, measurement: float, dt: float) -> float:
        error = self.setpoint - measurement

        d_error = (error - self._prev_error) / dt if dt > 0 else 0.0
        deriv = self.tau_filter / (self.tau_filter + dt) * self._prev_deriv + \
                dt / (self.tau_filter + dt) * d_error
        self._prev_deriv = deriv
        self._prev_error = error

        output = np.clip(self.Kp * error + self.Kd * deriv,
                         self.output_min, self.output_max)
        return output

    def to_dict(self) -> dict:
        return {'Kp': self.Kp, 'Ki': 0.0, 'Kd': self.Kd, 'setpoint': self.setpoint}

    def from_dict(self, d: dict) -> None:
        self.Kp = d.get('Kp', self.Kp)
        self.Kd = d.get('Kd', self.Kd)
        self.setpoint = d.get('setpoint', self.setpoint)


@dataclass
class FeedforwardPIDController(Controller):
    pid: PIDController = None
    tank: object = None
    ff_gain: float = 1.0

    def __post_init__(self):
        if self.pid is None:
            self.pid = PIDController()

    @property
    def setpoint(self) -> float:
        return self.pid.setpoint

    @setpoint.setter
    def setpoint(self, value: float) -> None:
        self.pid.setpoint = value

    @property
    def Kp(self) -> float:
        return self.pid.Kp

    @Kp.setter
    def Kp(self, value: float) -> None:
        self.pid.Kp = value

    @property
    def Ki(self) -> float:
        return self.pid.Ki

    @Ki.setter
    def Ki(self, value: float) -> None:
        self.pid.Ki = value

    @property
    def Kd(self) -> float:
        return self.pid.Kd

    @Kd.setter
    def Kd(self, value: float) -> None:
        self.pid.Kd = value

    def reset(self) -> None:
        self.pid.reset()

    def set_tank(self, tank: object) -> None:
        self.tank = tank

    def update(self, measurement: float, dt: float) -> float:
        fb = self.pid.update(measurement, dt)
        if self.tank is None:
            return fb
        ff = self.tank.steady_state_pump(self.setpoint)
        return np.clip(fb + self.ff_gain * ff, self.pid.output_min, self.pid.output_max)

    def to_dict(self) -> dict:
        return self.pid.to_dict()

    def from_dict(self, d: dict) -> None:
        self.pid.from_dict(d)


def create_controller(mode: str, tank: object = None) -> Controller:
    if mode == 'PI':
        return PIController()
    elif mode == 'PD':
        return PDController()
    elif mode == 'PID+FF':
        ff = FeedforwardPIDController()
        if tank is not None:
            ff.set_tank(tank)
        return ff
    else:
        return PIDController()
