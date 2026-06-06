#!/usr/bin/env python3
"""
PID Aquarium - Water Level Controller Optimizer
Simulates a water tank with PID-controlled inlet flow and real-time visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
import matplotlib.gridspec as gridspec
from collections import deque
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Tank model
# ---------------------------------------------------------------------------
@dataclass
class TankSystem:
    A: float = 0.5           # cross-sectional area [m²]
    h_max: float = 0.8       # max water level [m]
    C_out: float = 0.010     # outlet discharge coefficient [m^2.5/s]
    Q_pump_max: float = 0.008  # max pump flow [m³/s]
    h: float = 0.0           # current water level [m]

    def step(self, Q_in_norm: float, Q_disturb: float, dt: float) -> float:
        pump_flow = np.clip(Q_in_norm, 0.0, 1.0) * self.Q_pump_max
        # Torricelli outflow
        Q_out = self.C_out * np.sqrt(max(self.h, 0.0))
        dh = (pump_flow - Q_out - Q_disturb) / self.A
        self.h = np.clip(self.h + dh * dt, 0.0, self.h_max)
        return self.h


# ---------------------------------------------------------------------------
# PID controller
# ---------------------------------------------------------------------------
@dataclass
class PIDController:
    Kp: float = 4.0
    Ki: float = 0.8
    Kd: float = 0.15
    setpoint: float = 0.4
    _integral: float = 0.0
    _prev_error: float = 0.0
    _prev_deriv: float = 0.0
    output_min: float = 0.0
    output_max: float = 1.0
    tau_filter: float = 0.05  # derivative filter time constant

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_deriv = 0.0

    def update(self, measurement: float, dt: float) -> float:
        error = self.setpoint - measurement

        # filtered derivative
        d_error = (error - self._prev_error) / dt if dt > 0 else 0.0
        deriv = self.tau_filter / (self.tau_filter + dt) * self._prev_deriv + \
                dt / (self.tau_filter + dt) * d_error
        self._prev_deriv = deriv
        self._prev_error = error

        # integral with clamping anti-windup
        self._integral += error * dt
        output_unsat = self.Kp * error + self.Ki * self._integral + self.Kd * deriv
        output = np.clip(output_unsat, self.output_min, self.output_max)

        # integral clamping: if saturated, prevent integral from winding up
        if self.Ki > 0 and abs(output_unsat - output) > 1e-8:
            self._integral -= error * dt  # back off the latest addition

        return output


# ---------------------------------------------------------------------------
# Ziegler-Nichols auto-tuner (relay feedback method)
# ---------------------------------------------------------------------------
class ZieglerNicholsTuner:
    def __init__(self, relay_amp=1.0, hysteresis=0.025, min_cycles=4, max_steps=30000):
        self.relay_amp = relay_amp
        self.hysteresis = hysteresis
        self.min_cycles = min_cycles
        self.max_steps = max_steps
        self._dt = 0.01
        self.reset()

    def reset(self):
        self._step = 0
        self._relay_on = True
        self._prev_error = 0.0
        self._crossings = []
        self._max_err = 0.0
        self._min_err = 0.0
        self._peaks_pos = []
        self._peaks_neg = []
        self._last_cross_step = 0
        self._periods = []
        self._phase = "pre_relay"
        self._integral = 0.0

    def start(self):
        self.reset()
        self._phase = "pre_relay"

    @property
    def is_tuning(self):
        return self._phase == "relay"

    @property
    def is_done(self):
        return self._phase == "done"

    def relay_output(self, error: float, dt: float = 0.01) -> float:
        self._dt = dt
        if self._phase == "pre_relay":
            self._integral += error * dt
            u = np.clip(error * 6.0 + self._integral * 0.8, 0.0, 1.0)
            if abs(error) < self.hysteresis * 4 and self._step > 100:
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

        # detect sign change (zero crossing)
        if self._prev_error * error < 0:
            crossing_from_plus = self._prev_error > 0
            if self._crossings:  # not the first crossing
                if crossing_from_plus:
                    # just finished positive half-cycle → record positive peak
                    self._peaks_pos.append(self._max_err)
                else:
                    # just finished negative half-cycle → record negative peak
                    self._peaks_neg.append(abs(self._min_err))
                p = self._step - self._last_cross_step
                if p > 3:
                    self._periods.append(p)
            self._crossings.append(self._step)
            self._last_cross_step = self._step
            self._max_err = 0.0
            self._min_err = 0.0

        # track extrema between crossings
        if error > self._max_err:
            self._max_err = error
        if error < self._min_err:
            self._min_err = error

        # relay logic with hysteresis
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
        stable_pos = (max(recent_pos) - min(recent_pos)) / mean_pos < 0.4
        stable_neg = (max(recent_neg) - min(recent_neg)) / mean_neg < 0.4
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

        # Ziegler-Nichols PID (standard)
        Kp = 0.6 * Ku
        Ki = 1.2 * Ku / Tu if Tu > 0 else 0.0
        Kd = 3.0 * Ku * Tu / 40.0

        # conservative tuning (reduces overshoot)
        Kp_c = 0.2 * Ku
        Ki_c = 0.4 * Ku / Tu if Tu > 0 else 0.0
        Kd_c = Ku * Tu / 30.0

        return {"Kp": Kp, "Ki": Ki, "Kd": Kd, "Ku": Ku, "Tu": Tu,
                "Kp_conservative": Kp_c, "Ki_conservative": Ki_c, "Kd_conservative": Kd_c,
                "amplitude_pos": a_pos, "amplitude_neg": a_neg, "amplitude_avg": a}


# ---------------------------------------------------------------------------
# Metrics calculator
# ---------------------------------------------------------------------------
class Metrics:
    def __init__(self):
        self.setpoint = 0.4
        self._peak = 0.0
        self._overshoot = 0.0
        self._settling_time = None
        self._settled = False
        self._t_onset = 0.0
        self._prev_h = 0.0
        self._steady_error_buffer = deque(maxlen=200)

    def reset(self, setpoint: float, t_current: float):
        self.setpoint = setpoint
        self._peak = 0.0
        self._overshoot = 0.0
        self._settling_time = None
        self._settled = False
        self._t_onset = t_current
        self._prev_h = 0.0
        self._steady_error_buffer.clear()

    def update(self, h: float, t: float, dt: float):
        if h > self._peak:
            self._peak = h

        error = abs(h - self.setpoint)

        # Overshoot: only meaningful after first crossing of setpoint
        if self._peak > self.setpoint:
            overshoot_pct = (self._peak - self.setpoint) / self.setpoint * 100.0
            if overshoot_pct > self._overshoot:
                self._overshoot = overshoot_pct

        # Settling time: when error stays within 2% of setpoint
        band = 0.02 * self.setpoint
        if error < band and not self._settled and t > self._t_onset + 2.0:
            self._settling_time = t - self._t_onset
            self._settled = True
        elif error >= band:
            self._settled = False
            self._settling_time = None

        # steady-state error buffer (recent samples)
        if t > self._t_onset + 15.0:
            self._steady_error_buffer.append(error)

    @property
    def overshoot(self) -> float:
        return self._overshoot

    @property
    def settling_time(self):
        return self._settling_time

    @property
    def steady_error(self) -> float:
        if len(self._steady_error_buffer) == 0:
            return 0.0
        return np.mean(self._steady_error_buffer)


# ===================================================================
# Main application
# ===================================================================
class PIDAquariumApp:
    DT = 0.01
    FRAME_STEPS = 10
    DISPLAY_SECONDS = 60.0
    MAX_SAMPLES = int(DISPLAY_SECONDS / DT)

    def __init__(self):
        self.tank = TankSystem()
        self.pid = PIDController()
        self.tuner = ZieglerNicholsTuner()
        self.metrics = Metrics()

        self.sim_time = 0.0
        self.running = True
        self.disturbance = 0.0
        self.disturbance_active = False
        self._dist_start_time = None
        self.paused = False
        self._auto_tune_result = None

        # data buffers
        self.t_data = deque(maxlen=self.MAX_SAMPLES)
        self.h_data = deque(maxlen=self.MAX_SAMPLES)
        self.sp_data = deque(maxlen=self.MAX_SAMPLES)
        self.u_data = deque(maxlen=self.MAX_SAMPLES)
        self.error_data = deque(maxlen=self.MAX_SAMPLES)

        self._init_plot()
        self.metrics.reset(self.pid.setpoint, 0.0)

    def _init_plot(self):
        self.fig = plt.figure(figsize=(12, 8), facecolor='#1e1e2e')
        gs = gridspec.GridSpec(4, 3, height_ratios=[3, 1.5, 1.5, 0.8],
                               hspace=0.4, wspace=0.3,
                               left=0.07, right=0.97, top=0.95, bottom=0.20)

        self.ax_main = self.fig.add_subplot(gs[0, :])
        self.ax_control = self.fig.add_subplot(gs[1, :])
        self.ax_error = self.fig.add_subplot(gs[2, :])
        self.ax_metrics = self.fig.add_subplot(gs[3, :])

        # style axes
        for ax in [self.ax_main, self.ax_control, self.ax_error]:
            ax.set_facecolor('#2a2a3e')
            ax.tick_params(colors='#cdd6f4', labelsize=9)
            ax.spines['bottom'].set_color('#585b70')
            ax.spines['top'].set_color('#585b70')
            ax.spines['left'].set_color('#585b70')
            ax.spines['right'].set_color('#585b70')
            ax.grid(True, alpha=0.15, color='#cdd6f4')

        # Main plot
        self.ax_main.set_ylabel('Water Level [m]', color='#cdd6f4', fontsize=10)
        self.line_h, = self.ax_main.plot([], [], color='#89b4fa', lw=1.8, label='Water Level')
        self.line_sp, = self.ax_main.plot([], [], '--', color='#f9e2af', lw=1.2, label='Setpoint')
        self.ax_main.legend(loc='upper right', fontsize=8, facecolor='#1e1e2e', labelcolor='#cdd6f4')
        self.ax_main.set_ylim(0, 0.85)
        self._dist_span = self.ax_main.axvspan(0, 0, color='#fab387', alpha=0.1, zorder=0, visible=False)

        # Control plot
        self.ax_control.set_ylabel('Pump Command [%]', color='#cdd6f4', fontsize=10)
        self.line_u, = self.ax_control.plot([], [], color='#a6e3a1', lw=1.5, label='Pump')
        self.ax_control.set_ylim(-0.05, 1.05)
        self.ax_control.legend(loc='upper right', fontsize=8, facecolor='#1e1e2e', labelcolor='#cdd6f4')

        # Error plot
        self.ax_error.set_ylabel('Error [m]', color='#cdd6f4', fontsize=10)
        self.ax_error.set_xlabel('Time [s]', color='#cdd6f4', fontsize=10)
        self.line_err, = self.ax_error.plot([], [], color='#f38ba8', lw=1.5, label='Error')
        self.ax_error.axhline(y=0, color='#585b70', lw=0.5, ls='--')
        self.ax_error.legend(loc='upper right', fontsize=8, facecolor='#1e1e2e', labelcolor='#cdd6f4')

        # Metrics panel
        self.ax_metrics.set_facecolor('#2a2a3e')
        self.ax_metrics.axis('off')
        self._metrics_text = self.ax_metrics.text(
            0.5, 0.5, '', ha='center', va='center',
            fontsize=11, color='#cdd6f4', family='monospace',
            transform=self.ax_metrics.transAxes
        )

        # ---- Controls ----
        cbar_color = '#45475a'
        slider_color = '#89b4fa'
        label_color = '#cdd6f4'
        ax_color = '#1e1e2e'
        btn_color = '#a6e3a1'

        # Sliders: Kp, Ki, Kd, Setpoint
        ax_kp = self.fig.add_axes([0.07, 0.04, 0.15, 0.025], facecolor=ax_color)
        ax_ki = self.fig.add_axes([0.07, 0.01, 0.15, 0.025], facecolor=ax_color)
        ax_kd = self.fig.add_axes([0.28, 0.04, 0.15, 0.025], facecolor=ax_color)
        ax_sp = self.fig.add_axes([0.28, 0.01, 0.15, 0.025], facecolor=ax_color)

        self.sl_kp = Slider(ax=ax_kp, label='Kp', valmin=0.0, valmax=50.0,
                            valinit=self.pid.Kp, color=slider_color, track_color=cbar_color)
        self.sl_ki = Slider(ax=ax_ki, label='Ki', valmin=0.0, valmax=20.0,
                            valinit=self.pid.Ki, color=slider_color, track_color=cbar_color)
        self.sl_kd = Slider(ax=ax_kd, label='Kd', valmin=0.0, valmax=20.0,
                            valinit=self.pid.Kd, color=slider_color, track_color=cbar_color)
        self.sl_sp = Slider(ax=ax_sp, label='Setpoint', valmin=0.05, valmax=0.7,
                            valinit=self.pid.setpoint, color=slider_color, track_color=cbar_color)

        for s, l in zip([self.sl_kp, self.sl_ki, self.sl_kd, self.sl_sp],
                        ['Kp', 'Ki', 'Kd', 'Setpoint']):
            s.label.set_color(label_color)
            s.valtext.set_color(label_color)

        # Disturbance
        ax_dist = self.fig.add_axes([0.50, 0.04, 0.12, 0.025], facecolor=ax_color)
        self.sl_dist = Slider(ax=ax_dist, label='Disturb', valmin=0.0, valmax=0.004,
                              valinit=0.0, color='#fab387', track_color=cbar_color)
        self.sl_dist.label.set_color(label_color)
        self.sl_dist.valtext.set_color(label_color)

        # Buttons
        ax_reset = self.fig.add_axes([0.50, 0.01, 0.07, 0.025])
        ax_tune = self.fig.add_axes([0.59, 0.01, 0.09, 0.025])
        ax_pause = self.fig.add_axes([0.70, 0.01, 0.07, 0.025])
        ax_pulse = self.fig.add_axes([0.79, 0.01, 0.09, 0.025])

        self.btn_reset = Button(ax_reset, 'Reset', color=btn_color, hovercolor='#cba6f7')
        self.btn_tune = Button(ax_tune, 'Auto-Tune', color='#f9e2af', hovercolor='#cba6f7')
        self.btn_pause = Button(ax_pause, 'Pause', color=btn_color, hovercolor='#cba6f7')
        self.btn_pulse = Button(ax_pulse, 'Pulse Dist', color='#fab387', hovercolor='#cba6f7')

        for btn in [self.btn_reset, self.btn_tune, self.btn_pause, self.btn_pulse]:
            btn.label.set_fontsize(9)

        self.btn_reset.on_clicked(self._on_reset)
        self.btn_tune.on_clicked(self._on_tune)
        self.btn_pause.on_clicked(self._on_pause)
        self.btn_pulse.on_clicked(self._on_pulse)

    # ---- button callbacks ----
    def _on_reset(self, event):
        self.tank.h = 0.0
        self.pid.reset()
        self.sim_time = 0.0
        self.t_data.clear()
        self.h_data.clear()
        self.sp_data.clear()
        self.u_data.clear()
        self.error_data.clear()
        self.disturbance = 0.0
        self.disturbance_active = False
        self._dist_start_time = None
        self._dist_span.set_visible(False)
        self.sl_dist.set_val(0.0)
        self.metrics.reset(self.pid.setpoint, 0.0)

    def _on_tune(self, event):
        self._run_auto_tune()

    def _on_pause(self, event):
        self.paused = not self.paused
        self.btn_pause.label.set_text('Resume' if self.paused else 'Pause')

    def _on_pulse(self, event):
        self.disturbance = 0.004
        self.disturbance_active = True
        self._dist_start_time = self.sim_time
        self._dist_span.set_visible(False)

    def _read_sliders(self):
        self.pid.Kp = self.sl_kp.val
        self.pid.Ki = self.sl_ki.val
        self.pid.Kd = self.sl_kd.val
        new_sp = self.sl_sp.val
        if abs(new_sp - self.pid.setpoint) > 1e-6:
            self.pid.setpoint = new_sp
            if not self.tuner.is_tuning:
                self.metrics.reset(new_sp, self.sim_time)

    def _run_auto_tune(self):
        self.tuner.start()
        self.paused = False
        self.btn_pause.label.set_text('Pause')

        tuner_tank = TankSystem(
            A=self.tank.A, h_max=self.tank.h_max,
            C_out=self.tank.C_out, Q_pump_max=self.tank.Q_pump_max,
            h=self.tank.h
        )

        for _ in range(self.tuner.max_steps):
            error = self.pid.setpoint - tuner_tank.h
            u = self.tuner.relay_output(error, self.DT)
            tuner_tank.step(u, 0.0, self.DT)
            if self.tuner.check_completion():
                break

        if self.tuner.is_done:
            params = self.tuner.get_parameters(self.DT)
            if params:
                # use conservative tuning for practical stability
                self.pid.Kp = params['Kp_conservative']
                self.pid.Ki = params['Ki_conservative']
                self.pid.Kd = params['Kd_conservative']
                self.tank.h = tuner_tank.h
                self.pid.reset()
                self.sl_kp.set_val(params['Kp_conservative'])
                self.sl_ki.set_val(params['Ki_conservative'])
                self.sl_kd.set_val(params['Kd_conservative'])
                self._auto_tune_result = params
                print(f"Auto-tune: Kp={params['Kp_conservative']:.2f} "
                      f"Ki={params['Ki_conservative']:.2f} Kd={params['Kd_conservative']:.2f} "
                      f"(ZN: Kp={params['Kp']:.1f} Ki={params['Ki']:.1f} Kd={params['Kd']:.1f})")
            else:
                print("Auto-tune failed: could not determine parameters")
                self._auto_tune_result = None
        else:
            print("Auto-tune did not converge")
            self._auto_tune_result = None

    def _update_metrics_display(self):
        st = self.metrics.settling_time
        st_str = f"{st:5.1f}s" if st is not None else "  N/A "
        text = (
            f"Overshoot: {self.metrics.overshoot:6.1f}%  |  "
            f"Settling: {st_str}  |  "
            f"Steady Err: {self.metrics.steady_error:.4f}m  |  "
            f"Time: {self.sim_time:5.1f}s"
        )
        if self.disturbance_active:
            text += f"  |  DISTURBANCE: {self.disturbance:.4f} m³/s"
        self._metrics_text.set_text(text)

    def _animate(self, frame):
        if self.paused:
            return

        self._read_sliders()
        dt = self.DT

        for _ in range(self.FRAME_STEPS):
            h = self.tank.h
            u = self.pid.update(h, dt)
            self.tank.step(u, self.disturbance, dt)
            self.metrics.update(self.tank.h, self.sim_time, dt)

            self.t_data.append(self.sim_time)
            self.h_data.append(self.tank.h)
            self.sp_data.append(self.pid.setpoint)
            self.u_data.append(u)
            self.error_data.append(self.pid.setpoint - self.tank.h)

            self.sim_time += dt

        # decay disturbance
        if self.disturbance_active and self.disturbance > 0.0:
            self.disturbance *= 0.993
            if self.disturbance < 1e-6:
                self.disturbance = 0.0
                self.disturbance_active = False

        # update plots
        t_arr = list(self.t_data)
        if len(t_arr) < 2:
            return

        t_min = max(0, t_arr[-1] - self.DISPLAY_SECONDS)

        self.line_h.set_data(t_arr, list(self.h_data))
        self.line_sp.set_data(t_arr, list(self.sp_data))
        self.line_u.set_data(t_arr, [u * 100 for u in self.u_data])
        self.ax_control.set_ylim(-5, 105)
        self.line_err.set_data(t_arr, list(self.error_data))

        # update disturbance span
        if self.disturbance_active and self._dist_start_time is not None:
            x1 = self._dist_start_time
            self._dist_span.set_x(x1)
            self._dist_span.set_width(t_arr[-1] - x1)
            self._dist_span.set_visible(True)
        else:
            self._dist_span.set_visible(False)

        for ax in [self.ax_main, self.ax_control, self.ax_error]:
            ax.set_xlim(t_min, t_arr[-1] + 1)

        if self.error_data:
            e_max = max(abs(e) for e in self.error_data) * 1.2 or 0.1
            self.ax_error.set_ylim(-e_max, e_max)

        self._update_metrics_display()

    def run(self):
        self.ani = FuncAnimation(self.fig, self._animate, interval=50, blit=False,
                                 cache_frame_data=False)
        plt.show()


if __name__ == '__main__':
    app = PIDAquariumApp()
    app.run()
