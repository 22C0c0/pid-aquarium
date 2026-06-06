import numpy as np
from typing import Optional

from .config import Config
from .tank import TankSystem


class ZieglerNicholsTuner:
    def __init__(
        self,
        relay_amp: float = Config.RELAY_AMP,
        hysteresis: float = Config.RELAY_HYSTERESIS,
        min_cycles: int = Config.RELAY_MIN_CYCLES,
        max_steps: int = Config.RELAY_MAX_STEPS,
    ) -> None:
        self.relay_amp = relay_amp
        self.hysteresis = hysteresis
        self.min_cycles = min_cycles
        self.max_steps = max_steps
        self._dt = 0.01
        self.reset()

    def reset(self) -> None:
        self._step = 0
        self._relay_on = True
        self._prev_error = 0.0
        self._crossings: list[int] = []
        self._max_err = 0.0
        self._min_err = 0.0
        self._peaks_pos: list[float] = []
        self._peaks_neg: list[float] = []
        self._last_cross_step = 0
        self._periods: list[int] = []
        self._phase = "pre_relay"
        self._integral = 0.0

    def start(self) -> None:
        self.reset()
        self._phase = "pre_relay"

    @property
    def is_tuning(self) -> bool:
        return self._phase == "relay"

    @property
    def is_done(self) -> bool:
        return self._phase == "done"

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def progress(self) -> float:
        if self._phase == "pre_relay":
            return 0.0
        if self._phase == "relay":
            return min(0.99, self._step / self.max_steps)
        return 1.0

    def relay_output(self, error: float, dt: float = 0.01) -> float:
        self._dt = dt
        if self._phase == "pre_relay":
            self._integral += error * dt
            u = np.clip(
                error * Config.RELAY_PRE_GAIN_P + self._integral * Config.RELAY_PRE_GAIN_I,
                0.0, 1.0,
            )
            if abs(error) < self.hysteresis * Config.RELAY_PRE_HYST_FACTOR \
                    and self._step > Config.RELAY_PRE_MIN_STEPS:
                self._phase = "relay"
                self._step = 0
                self._prev_error = error
                self._relay_on = True
                self._integral = 0.0
                self._max_err = 0.0
                self._min_err = 0.0
            self._step += 1
            return u

        if self._phase != "relay":
            return 0.0

        self._step += 1
        if self._step > self.max_steps:
            self._phase = "done"
            return 0.0

        if self._prev_error * error < 0:
            crossing_from_plus = self._prev_error > 0
            if self._crossings:
                if crossing_from_plus:
                    self._peaks_pos.append(self._max_err)
                else:
                    self._peaks_neg.append(abs(self._min_err))
                p = self._step - self._last_cross_step
                if p > 3:
                    self._periods.append(p)
            self._crossings.append(self._step)
            self._last_cross_step = self._step
            self._max_err = 0.0
            self._min_err = 0.0

        if error > self._max_err:
            self._max_err = error
        if error < self._min_err:
            self._min_err = error

        if error > self.hysteresis:
            self._relay_on = True
        elif error < -self.hysteresis:
            self._relay_on = False

        self._prev_error = error
        return self.relay_amp if self._relay_on else 0.0

    def check_completion(self) -> bool:
        if self._phase != "relay":
            return False
        n = min(len(self._peaks_pos), len(self._peaks_neg))
        if n < self.min_cycles:
            return False
        recent_pos = self._peaks_pos[-self.min_cycles:]
        recent_neg = self._peaks_neg[-self.min_cycles:]
        mean_pos = np.mean(recent_pos) + 1e-8
        mean_neg = np.mean(recent_neg) + 1e-8
        stable_pos = (max(recent_pos) - min(recent_pos)) / mean_pos < \
            Config.RELAY_STABILITY_THRESHOLD
        stable_neg = (max(recent_neg) - min(recent_neg)) / mean_neg < \
            Config.RELAY_STABILITY_THRESHOLD
        if not (stable_pos and stable_neg):
            return False
        self._phase = "done"
        return True

    def get_parameters(self, dt_per_step: float) -> dict:
        n = min(len(self._peaks_pos), len(self._peaks_neg))
        if n < self.min_cycles:
            return {}

        recent_pos = self._peaks_pos[-self.min_cycles:]
        recent_neg = self._peaks_neg[-self.min_cycles:]
        a_pos = np.mean(recent_pos)
        a_neg = np.mean(recent_neg)
        a = (a_pos + a_neg) / 2.0

        if a < 1e-6:
            return {}

        recent_periods = self._periods[-self.min_cycles:]
        Tu = np.mean(recent_periods) * dt_per_step

        d = self.relay_amp
        Ku = 4.0 * d / (np.pi * a)

        Kp = 0.6 * Ku
        Ki = 1.2 * Ku / Tu if Tu > 0 else 0.0
        Kd = 3.0 * Ku * Tu / 40.0

        Kp_c = 0.2 * Ku
        Ki_c = 0.4 * Ku / Tu if Tu > 0 else 0.0
        Kd_c = Ku * Tu / 30.0

        return {
            "Kp": Kp, "Ki": Ki, "Kd": Kd, "Ku": Ku, "Tu": Tu,
            "Kp_conservative": Kp_c, "Ki_conservative": Ki_c, "Kd_conservative": Kd_c,
            "amplitude_pos": a_pos, "amplitude_neg": a_neg, "amplitude_avg": a,
        }


def run_auto_tune_sim(
    tuner: ZieglerNicholsTuner,
    tank: TankSystem,
    setpoint: float,
    dt: float,
    progress_callback=None,
) -> Optional[dict]:
    tuner_tank = tank.clone()
    tuner_tank.h = tank.h

    for _ in range(tuner.max_steps):
        error = setpoint - tuner_tank.h
        u = tuner.relay_output(error, dt)
        tuner_tank.step(u, 0.0, dt)
        if tuner.check_completion():
            break
        if progress_callback is not None and _ % 100 == 0:
            progress_callback(_ / tuner.max_steps)

    if tuner.is_done:
        params = tuner.get_parameters(dt)
        if params:
            params['_tank_h'] = tuner_tank.h
            return params

    return None
