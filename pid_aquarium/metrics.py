from collections import deque
from typing import Optional
import numpy as np

from .config import Config


class Metrics:
    def __init__(self) -> None:
        self.setpoint = Config.PID_SETPOINT_DEFAULT
        self._peak = 0.0
        self._overshoot = 0.0
        self._settling_time: Optional[float] = None
        self._settled = False
        self._t_onset = 0.0
        self._prev_h = 0.0
        self._steady_error_buffer: deque = deque(maxlen=Config.STEADY_STATE_BUFFER)

    def reset(self, setpoint: float, t_current: float) -> None:
        self.setpoint = setpoint
        self._peak = 0.0
        self._overshoot = 0.0
        self._settling_time = None
        self._settled = False
        self._t_onset = t_current
        self._prev_h = 0.0
        self._steady_error_buffer.clear()

    def update(self, h: float, t: float, dt: float) -> None:
        if h > self._peak:
            self._peak = h

        error = abs(h - self.setpoint)

        if self._peak > self.setpoint:
            overshoot_pct = (self._peak - self.setpoint) / self.setpoint * 100.0
            if overshoot_pct > self._overshoot:
                self._overshoot = overshoot_pct

        band = Config.SETTLING_BAND_FRACTION * self.setpoint
        if error < band and not self._settled and t > self._t_onset + Config.SETTLING_DELAY:
            self._settling_time = t - self._t_onset
            self._settled = True
        elif error >= band:
            self._settled = False
            self._settling_time = None

        if t > self._t_onset + Config.STEADY_STATE_DELAY:
            self._steady_error_buffer.append(error)

    @property
    def overshoot(self) -> float:
        return self._overshoot

    @property
    def settling_time(self) -> Optional[float]:
        return self._settling_time

    @property
    def steady_error(self) -> float:
        if len(self._steady_error_buffer) == 0:
            return 0.0
        return float(np.mean(self._steady_error_buffer))
