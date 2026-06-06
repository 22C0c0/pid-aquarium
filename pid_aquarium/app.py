import threading
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button, RadioButtons
import matplotlib.gridspec as gridspec
from collections import deque
from typing import Optional

from .config import Config
from .tank import TankSystem, CascadeTankSystem
from .pid import Controller, create_controller
from .tuner import ZieglerNicholsTuner, run_auto_tune_sim
from .metrics import Metrics
from .preset import save_preset, load_preset, list_presets
from .export import export_csv

CFG = Config()


class PIDAquariumApp:
    def __init__(self) -> None:
        self.tank = TankSystem()
        self.cascade = CascadeTankSystem()
        self.controller_mode = "PID"
        self.controller: Controller = create_controller(self.controller_mode, self.tank)
        self.use_cascade = False
        self.tuner = ZieglerNicholsTuner()
        self.metrics = Metrics()

        self.sim_time = 0.0
        self.running = True
        self.disturbance = 0.0
        self.disturbance_active = False
        self._dist_start_time: Optional[float] = None
        self.paused = False
        self._auto_tune_pending = False
        self._auto_tune_result: Optional[dict] = None

        self.t_data: deque = deque(maxlen=CFG.MAX_SAMPLES)
        self.h_data: deque = deque(maxlen=CFG.MAX_SAMPLES)
        self.sp_data: deque = deque(maxlen=CFG.MAX_SAMPLES)
        self.u_data: deque = deque(maxlen=CFG.MAX_SAMPLES)
        self.error_data: deque = deque(maxlen=CFG.MAX_SAMPLES)

        self._init_plot()
        self.metrics.reset(self.get_setpoint(), 0.0)

    def get_setpoint(self) -> float:
        return self.controller.setpoint

    def set_setpoint(self, value: float) -> None:
        self.controller.setpoint = value

    @property
    def current_h(self) -> float:
        if self.use_cascade:
            return self.cascade.h
        return self.tank.h

    def _init_plot(self) -> None:
        self.fig = plt.figure(figsize=(12, 8), facecolor=CFG.BG_COLOR)

        # ---- Layout ----
        bottom_h = 0.31
        gs = gridspec.GridSpec(
            4, 3, height_ratios=[3, 1.5, 1.5, 0.8],
            hspace=0.4, wspace=0.3,
            left=0.07, right=0.97, top=0.95, bottom=bottom_h,
        )

        self.ax_main = self.fig.add_subplot(gs[0, :])
        self.ax_control = self.fig.add_subplot(gs[1, :])
        self.ax_error = self.fig.add_subplot(gs[2, :])
        self.ax_metrics = self.fig.add_subplot(gs[3, :])

        for ax in [self.ax_main, self.ax_control, self.ax_error]:
            ax.set_facecolor(CFG.AX_COLOR)
            ax.tick_params(colors=CFG.TEXT_COLOR, labelsize=9)
            for sp in ['bottom', 'top', 'left', 'right']:
                ax.spines[sp].set_color(CFG.SPINE_COLOR)
            ax.grid(True, alpha=CFG.GRID_ALPHA, color=CFG.TEXT_COLOR)

        self.ax_main.set_ylabel('Water Level [m]', color=CFG.TEXT_COLOR, fontsize=10)
        self.line_h, = self.ax_main.plot([], [], color=CFG.LINE_COLOR, lw=1.8, label='Water Level')
        self.line_sp, = self.ax_main.plot([], [], '--', color=CFG.SP_COLOR, lw=1.2, label='Setpoint')
        self.ax_main.legend(loc='upper right', fontsize=8, facecolor=CFG.BG_COLOR, labelcolor=CFG.TEXT_COLOR)
        self.ax_main.set_ylim(0, 0.85)
        self._dist_span = self.ax_main.axvspan(
            0, 0, color=CFG.DIST_COLOR, alpha=0.1, zorder=0, visible=False,
        )

        self.ax_control.set_ylabel('Pump Command [%]', color=CFG.TEXT_COLOR, fontsize=10)
        self.line_u, = self.ax_control.plot([], [], color=CFG.PUMP_COLOR, lw=1.5, label='Pump')
        self.ax_control.set_ylim(-5, 105)
        self.ax_control.legend(loc='upper right', fontsize=8, facecolor=CFG.BG_COLOR, labelcolor=CFG.TEXT_COLOR)

        self.ax_error.set_ylabel('Error [m]', color=CFG.TEXT_COLOR, fontsize=10)
        self.ax_error.set_xlabel('Time [s]', color=CFG.TEXT_COLOR, fontsize=10)
        self.line_err, = self.ax_error.plot([], [], color=CFG.ERROR_COLOR, lw=1.5, label='Error')
        self.ax_error.axhline(y=0, color=CFG.SPINE_COLOR, lw=0.5, ls='--')
        self.ax_error.legend(loc='upper right', fontsize=8, facecolor=CFG.BG_COLOR, labelcolor=CFG.TEXT_COLOR)

        self.ax_metrics.set_facecolor(CFG.AX_COLOR)
        self.ax_metrics.axis('off')
        self._metrics_text = self.ax_metrics.text(
            0.5, 0.5, '', ha='center', va='center',
            fontsize=11, color=CFG.TEXT_COLOR, family='monospace',
            transform=self.ax_metrics.transAxes,
        )

        # ---- Controls ----
        self._init_controls(bottom_h)

    def _init_controls(self, bottom_h: float) -> None:
        sw = 0.14  # slider width
        sh = 0.025  # slider/button height
        bw = 0.08
        gap = 0.005
        left_start = 0.07

        # --- Row 1: Controller type radio buttons ---
        row1_y = bottom_h + 0.010
        ax_ctrl_type = self.fig.add_axes(
            [left_start, row1_y, 0.35, 0.035], facecolor=CFG.AX_COLOR,
        )
        ax_ctrl_type.set_facecolor(CFG.BG_COLOR)
        self.radio_controller = RadioButtons(
            ax_ctrl_type, ('PID', 'PI', 'PD', 'PID+FF'),
            active=0,
        )
        self.radio_controller.set_radio_props({
            'facecolor': CFG.SLIDER_COLOR,
            'edgecolor': CFG.TEXT_COLOR,
            's': 30,
        })
        self.radio_controller.set_label_props({
            'color': CFG.TEXT_COLOR,
            'fontsize': 8,
        })
        self.radio_controller.on_clicked(self._on_controller_mode)

        # --- Row 2: Tool buttons ---
        row2_y = bottom_h - 0.030
        tool_ax = {}
        tool_buttons = [
            ('btn_save', 'Save', left_start, bw),
            ('btn_load', 'Load', left_start + bw + gap, bw),
            ('btn_export', 'Export', left_start + 2 * (bw + gap), bw + 0.02),
            ('btn_bode', 'Bode', left_start + 3 * (bw + gap) + 0.02, bw),
            ('btn_cascade', 'Cascade: Off', left_start + 4 * (bw + gap) + 0.02, bw + 0.05),
        ]
        for name, label, x, w in tool_buttons:
            ax = self.fig.add_axes([x, row2_y, w, sh])
            tool_ax[name] = Button(ax, label, color=CFG.BUTTON_COLOR, hovercolor=CFG.HOVER_COLOR)
            tool_ax[name].label.set_fontsize(7)

        self.btn_save = tool_ax['btn_save']
        self.btn_load = tool_ax['btn_load']
        self.btn_export = tool_ax['btn_export']
        self.btn_bode = tool_ax['btn_bode']
        self.btn_cascade = tool_ax['btn_cascade']

        self.btn_save.on_clicked(self._on_save_preset)
        self.btn_load.on_clicked(self._on_load_preset)
        self.btn_export.on_clicked(self._on_export_csv)
        self.btn_bode.on_clicked(self._on_bode_plot)
        self.btn_cascade.on_clicked(self._on_toggle_cascade)

        # --- Row 3: Sliders Kp, Ki, Kd ---
        row3_y = bottom_h - 0.070
        s3_x = [left_start, left_start + 0.16, left_start + 0.32]
        ax_kp = self.fig.add_axes([s3_x[0], row3_y, sw, sh], facecolor=CFG.BG_COLOR)
        ax_ki = self.fig.add_axes([s3_x[1], row3_y, sw, sh], facecolor=CFG.BG_COLOR)
        ax_kd = self.fig.add_axes([s3_x[2], row3_y, sw, sh], facecolor=CFG.BG_COLOR)

        self.sl_kp = Slider(ax=ax_kp, label='Kp', valmin=CFG.KP_MIN, valmax=CFG.KP_MAX,
                            valinit=CFG.PID_KP_DEFAULT, color=CFG.SLIDER_COLOR, track_color=CFG.TRACK_COLOR)
        self.sl_ki = Slider(ax=ax_ki, label='Ki', valmin=CFG.KI_MIN, valmax=CFG.KI_MAX,
                            valinit=CFG.PID_KI_DEFAULT, color=CFG.SLIDER_COLOR, track_color=CFG.TRACK_COLOR)
        self.sl_kd = Slider(ax=ax_kd, label='Kd', valmin=CFG.KD_MIN, valmax=CFG.KD_MAX,
                            valinit=CFG.PID_KD_DEFAULT, color=CFG.SLIDER_COLOR, track_color=CFG.TRACK_COLOR)

        for s in [self.sl_kp, self.sl_ki, self.sl_kd]:
            s.label.set_color(CFG.LABEL_COLOR)
            s.label.set_fontsize(9)
            s.valtext.set_color(CFG.LABEL_COLOR)
            s.valtext.set_fontsize(8)

        # --- Row 4: Sliders SP, Disturb + reset/tune/pause/pulse buttons ---
        row4_y = bottom_h - 0.105
        ax_sp = self.fig.add_axes([s3_x[0], row4_y, sw, sh], facecolor=CFG.BG_COLOR)
        ax_dist = self.fig.add_axes([s3_x[1], row4_y, sw, sh], facecolor=CFG.BG_COLOR)

        self.sl_sp = Slider(ax=ax_sp, label='Setpoint', valmin=CFG.SP_MIN, valmax=CFG.SP_MAX,
                            valinit=CFG.PID_SETPOINT_DEFAULT, color=CFG.SLIDER_COLOR, track_color=CFG.TRACK_COLOR)
        self.sl_dist = Slider(ax=ax_dist, label='Disturb', valmin=CFG.DIST_MIN, valmax=CFG.DIST_MAX,
                              valinit=0.0, color=CFG.DIST_COLOR, track_color=CFG.TRACK_COLOR)

        self.sl_sp.label.set_color(CFG.LABEL_COLOR)
        self.sl_sp.label.set_fontsize(9)
        self.sl_sp.valtext.set_color(CFG.LABEL_COLOR)
        self.sl_sp.valtext.set_fontsize(8)
        self.sl_dist.label.set_color(CFG.LABEL_COLOR)
        self.sl_dist.label.set_fontsize(9)
        self.sl_dist.valtext.set_color(CFG.LABEL_COLOR)
        self.sl_dist.valtext.set_fontsize(8)

        # --- Row 5: Action buttons ---
        row5_y = bottom_h - 0.140
        bx_start = left_start
        btn_w = 0.07
        btn_gap = 0.005
        ax_reset = self.fig.add_axes([bx_start, row5_y, btn_w, sh])
        ax_tune = self.fig.add_axes([bx_start + btn_w + btn_gap, row5_y, btn_w + 0.01, sh])
        ax_pause = self.fig.add_axes([bx_start + 2 * (btn_w + btn_gap) + 0.01, row5_y, btn_w, sh])
        ax_pulse = self.fig.add_axes([bx_start + 3 * (btn_w + btn_gap) + 0.01, row5_y, btn_w + 0.01, sh])

        def _btn(ax, label, color):
            b = Button(ax, label, color=color, hovercolor=CFG.HOVER_COLOR)
            b.label.set_fontsize(8)
            return b

        self.btn_reset = _btn(ax_reset, 'Reset', CFG.BUTTON_COLOR)
        self.btn_tune = _btn(ax_tune, 'Auto-Tune', CFG.TUNE_COLOR)
        self.btn_pause = _btn(ax_pause, 'Pause', CFG.BUTTON_COLOR)
        self.btn_pulse = _btn(ax_pulse, 'Pulse Dist', CFG.PULSE_COLOR)

        self.btn_reset.on_clicked(self._on_reset)
        self.btn_tune.on_clicked(self._on_tune)
        self.btn_pause.on_clicked(self._on_pause)
        self.btn_pulse.on_clicked(self._on_pulse)

    # ---- button callbacks ----
    def _on_reset(self, event) -> None:
        self.tank.h = 0.0
        self.cascade.reset()
        self.controller.reset()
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
        self.metrics.reset(self.get_setpoint(), 0.0)

    def _on_tune(self, event) -> None:
        self._auto_tune_pending = True
        self.btn_tune.label.set_text('Tuning...')
        thread = threading.Thread(target=self._run_auto_tune_bg, daemon=True)
        thread.start()

    def _run_auto_tune_bg(self) -> None:
        self.tuner.start()
        tank = TankSystem(
            A=self.tank.A, h_max=self.tank.h_max,
            C_out=self.tank.C_out, Q_pump_max=self.tank.Q_pump_max,
            h=self.tank.h,
        )
        params = run_auto_tune_sim(self.tuner, tank, self.get_setpoint(), CFG.DT)
        self._auto_tune_result = params

    def _on_pause(self, event) -> None:
        self.paused = not self.paused
        self.btn_pause.label.set_text('Resume' if self.paused else 'Pause')

    def _on_pulse(self, event) -> None:
        self.disturbance = CFG.PULSE_DIST_INITIAL
        self.disturbance_active = True
        self._dist_start_time = self.sim_time
        self._dist_span.set_visible(True)

    def _on_controller_mode(self, label: str) -> None:
        self.controller_mode = label
        old_sp = self.get_setpoint()
        self.controller = create_controller(label, self.tank)
        self.controller.setpoint = old_sp
        self._sync_sliders_from_controller()
        self.controller.reset()
        if not self.tuner.is_tuning:
            self.metrics.reset(self.get_setpoint(), self.sim_time)

    def _on_toggle_cascade(self, event) -> None:
        self.use_cascade = not self.use_cascade
        self.btn_cascade.label.set_text('Cascade: On' if self.use_cascade else 'Cascade: Off')
        self.cascade.reset()
        self.controller.reset()
        self.metrics.reset(self.get_setpoint(), self.sim_time)

    def _on_save_preset(self, event) -> None:
        path = save_preset(f"preset_{self.controller_mode}", self.controller)
        print(f"Preset saved: {path}")

    def _on_load_preset(self, event) -> None:
        presets = list_presets()
        if not presets:
            print("No presets found")
            return
        data = load_preset(presets[-1])
        if data:
            self.controller.from_dict(data)
            self._sync_sliders_from_controller()
            self.controller.reset()
            self.metrics.reset(self.get_setpoint(), self.sim_time)
            print(f"Loaded preset: {presets[-1]}")

    def _on_export_csv(self, event) -> None:
        if len(self.t_data) < 2:
            print("No data to export")
            return
        path = export_csv(
            list(self.t_data), list(self.h_data), list(self.sp_data),
            list(self.u_data), list(self.error_data),
        )
        print(f"Data exported: {path}")

    def _on_bode_plot(self, event) -> None:
        self._show_bode_plot()

    def _show_bode_plot(self) -> None:
        h0 = self.current_h if self.current_h > 0.01 else 0.3
        a = self.tank.A
        tau_tank = 2.0 * a * np.sqrt(h0) / self.tank.C_out if self.tank.C_out > 0 else 1.0
        K_tank = 1.0 / (self.tank.C_out / (2.0 * np.sqrt(h0))) if h0 > 0 else 1.0

        omega = np.logspace(-2, 2, 500)
        s = 1j * omega

        G_tank = K_tank / (tau_tank * s + 1.0)

        Kp = self.sl_kp.val
        Ki = self.sl_ki.val
        Kd = self.sl_kd.val
        tau_f = CFG.PID_TAU_FILTER

        C_pid = Kp + Ki / s + Kd * s / (tau_f * s + 1.0)

        L = C_pid * G_tank
        mag = 20 * np.log10(np.abs(L) + 1e-12)
        phase = np.angle(L, deg=True)

        fig_bode, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(8, 6),
                                                      facecolor=CFG.BG_COLOR)
        fig_bode.suptitle('Open-Loop Bode Plot (Linearized)',
                          color=CFG.TEXT_COLOR, fontsize=12)

        for ax in [ax_mag, ax_phase]:
            ax.set_facecolor(CFG.AX_COLOR)
            ax.tick_params(colors=CFG.TEXT_COLOR, labelsize=9)
            for sp in ['bottom', 'top', 'left', 'right']:
                ax.spines[sp].set_color(CFG.SPINE_COLOR)
            ax.grid(True, alpha=CFG.GRID_ALPHA, color=CFG.TEXT_COLOR)

        ax_mag.set_ylabel('Magnitude [dB]', color=CFG.TEXT_COLOR)
        ax_mag.semilogx(omega, mag, color=CFG.LINE_COLOR, lw=1.8)
        ax_mag.axhline(y=0, color=CFG.SPINE_COLOR, lw=0.5, ls='--')

        ax_phase.set_ylabel('Phase [deg]', color=CFG.TEXT_COLOR)
        ax_phase.set_xlabel('Frequency [rad/s]', color=CFG.TEXT_COLOR)
        ax_phase.semilogx(omega, phase, color=CFG.ERROR_COLOR, lw=1.8)
        ax_phase.axhline(y=-180, color=CFG.SPINE_COLOR, lw=0.5, ls='--')

        plt.show()

    def _sync_sliders_from_controller(self) -> None:
        try:
            self.sl_kp.set_val(getattr(self.controller, 'Kp', CFG.PID_KP_DEFAULT))
        except (ValueError, AttributeError):
            pass
        try:
            self.sl_ki.set_val(getattr(self.controller, 'Ki', 0.0))
        except (ValueError, AttributeError):
            pass
        try:
            self.sl_kd.set_val(getattr(self.controller, 'Kd', 0.0))
        except (ValueError, AttributeError):
            pass
        try:
            self.sl_sp.set_val(self.get_setpoint())
        except (ValueError, AttributeError):
            pass

    def _read_sliders(self) -> None:
        try:
            self.controller.Kp = self.sl_kp.val
        except AttributeError:
            pass
        try:
            self.controller.Ki = self.sl_ki.val
        except AttributeError:
            pass
        try:
            self.controller.Kd = self.sl_kd.val
        except AttributeError:
            pass

        new_sp = self.sl_sp.val
        if abs(new_sp - self.get_setpoint()) > 1e-6:
            self.set_setpoint(new_sp)
            if not self.tuner.is_tuning:
                self.metrics.reset(new_sp, self.sim_time)

    def _check_auto_tune_result(self) -> None:
        if not self._auto_tune_pending:
            return
        if self._auto_tune_result is None:
            self.btn_tune.label.set_text('Auto-Tune')
            self._auto_tune_pending = False
            return

        params = self._auto_tune_result
        if params:
            Kp_c = params['Kp_conservative']
            Ki_c = params['Ki_conservative']
            Kd_c = params['Kd_conservative']
            self.controller.Kp = Kp_c
            self.controller.Ki = Ki_c
            self.controller.Kd = Kd_c
            self.tank.h = params.get('_tank_h', self.tank.h)
            self.controller.reset()
            self.sl_kp.set_val(Kp_c)
            self.sl_ki.set_val(Ki_c)
            self.sl_kd.set_val(Kd_c)
            kp_std, ki_std, kd_std = params['Kp'], params['Ki'], params['Kd']
            print(
                f"Auto-tune: Kp={Kp_c:.2f} Ki={Ki_c:.2f} Kd={Kd_c:.2f} "
                f"(ZN: Kp={kp_std:.1f} Ki={ki_std:.1f} Kd={kd_std:.1f})"
            )
        else:
            print("Auto-tune failed: could not determine parameters")

        self._auto_tune_result = None
        self._auto_tune_pending = False
        self.btn_tune.label.set_text('Auto-Tune')

    def _update_metrics_display(self) -> None:
        st = self.metrics.settling_time
        st_str = f"{st:5.1f}s" if st is not None else "  N/A "
        mode_str = self.controller_mode
        if self.use_cascade:
            mode_str += " | Cascade"
        text = (
            f"[{mode_str}]  "
            f"Overshoot: {self.metrics.overshoot:6.1f}%  |  "
            f"Settling: {st_str}  |  "
            f"Steady Err: {self.metrics.steady_error:.4f}m  |  "
            f"Time: {self.sim_time:5.1f}s"
        )
        if self.disturbance_active:
            text += f"  |  DIST: {self.disturbance:.4f}"
        self._metrics_text.set_text(text)

    def _animate(self, frame) -> None:
        self._check_auto_tune_result()

        if self.paused:
            return

        self._read_sliders()
        dt = CFG.DT

        for _ in range(CFG.FRAME_STEPS):
            dist = self.sl_dist.val + self.disturbance

            if self.use_cascade:
                h = self.cascade.h
                u = self.controller.update(h, dt)
                self.cascade.step(u, dist, dt)
                measured_h = self.cascade.h
            else:
                h = self.tank.h
                u = self.controller.update(h, dt)
                self.tank.step(u, dist, dt)
                measured_h = self.tank.h

            self.metrics.update(measured_h, self.sim_time, dt)

            self.t_data.append(self.sim_time)
            self.h_data.append(measured_h)
            self.sp_data.append(self.get_setpoint())
            self.u_data.append(u)
            self.error_data.append(self.get_setpoint() - measured_h)

            self.sim_time += dt

        if self.disturbance_active and self.disturbance > 0.0:
            self.disturbance *= CFG.PULSE_DECAY
            if self.disturbance < CFG.PULSE_MIN_THRESHOLD:
                self.disturbance = 0.0
                self.disturbance_active = False

        t_arr = list(self.t_data)
        if len(t_arr) < 2:
            return

        t_min = max(0, t_arr[-1] - CFG.DISPLAY_SECONDS)

        self.line_h.set_data(t_arr, list(self.h_data))
        self.line_sp.set_data(t_arr, list(self.sp_data))
        self.line_u.set_data(t_arr, [u * 100 for u in self.u_data])
        self.line_err.set_data(t_arr, list(self.error_data))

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

    def run(self) -> None:
        self.ani = FuncAnimation(
            self.fig, self._animate, interval=50,
            blit=False, cache_frame_data=False,
        )
        plt.show()
