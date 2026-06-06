from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    # Tank
    TANK_AREA: float = 0.5
    TANK_MAX_HEIGHT: float = 0.8
    TANK_OUTLET_COEFF: float = 0.010
    TANK_PUMP_MAX_FLOW: float = 0.008

    # Simulation
    DT: float = 0.01
    FRAME_STEPS: int = 10
    DISPLAY_SECONDS: float = 60.0

    # PID defaults
    PID_KP_DEFAULT: float = 4.0
    PID_KI_DEFAULT: float = 0.8
    PID_KD_DEFAULT: float = 0.15
    PID_SETPOINT_DEFAULT: float = 0.4
    PID_OUTPUT_MIN: float = 0.0
    PID_OUTPUT_MAX: float = 1.0
    PID_TAU_FILTER: float = 0.05

    # Slider limits
    KP_MIN: float = 0.0
    KP_MAX: float = 50.0
    KI_MIN: float = 0.0
    KI_MAX: float = 20.0
    KD_MIN: float = 0.0
    KD_MAX: float = 20.0
    SP_MIN: float = 0.05
    SP_MAX: float = 0.7
    DIST_MIN: float = 0.0
    DIST_MAX: float = 0.004

    # Tuner
    RELAY_AMP: float = 1.0
    RELAY_HYSTERESIS: float = 0.025
    RELAY_MIN_CYCLES: int = 4
    RELAY_MAX_STEPS: int = 30000
    RELAY_PRE_GAIN_P: float = 6.0
    RELAY_PRE_GAIN_I: float = 0.8
    RELAY_PRE_HYST_FACTOR: float = 4.0
    RELAY_PRE_MIN_STEPS: int = 100
    RELAY_STABILITY_THRESHOLD: float = 0.4

    # Metrics
    SETTLING_BAND_FRACTION: float = 0.02
    SETTLING_DELAY: float = 2.0
    STEADY_STATE_DELAY: float = 15.0
    STEADY_STATE_BUFFER: int = 200

    # Disturbance
    PULSE_DIST_INITIAL: float = 0.004
    PULSE_DECAY: float = 0.993
    PULSE_MIN_THRESHOLD: float = 1e-6

    # Plot colors (Catppuccin Mocha)
    BG_COLOR: str = '#1e1e2e'
    AX_COLOR: str = '#2a2a3e'
    TEXT_COLOR: str = '#cdd6f4'
    LINE_COLOR: str = '#89b4fa'
    SP_COLOR: str = '#f9e2af'
    PUMP_COLOR: str = '#a6e3a1'
    ERROR_COLOR: str = '#f38ba8'
    DIST_COLOR: str = '#fab387'
    BORDER_COLOR: str = '#585b70'
    GRID_ALPHA: float = 0.15
    SPINE_COLOR: str = '#585b70'
    BUTTON_COLOR: str = '#a6e3a1'
    HOVER_COLOR: str = '#cba6f7'
    TUNE_COLOR: str = '#f9e2af'
    PULSE_COLOR: str = '#fab387'
    SLIDER_COLOR: str = '#89b4fa'
    TRACK_COLOR: str = '#45475a'
    LABEL_COLOR: str = '#cdd6f4'

    # CSV export
    EXPORT_DIR: str = "."

    # Cascade tank
    CASCADE_AREA: float = 0.3
    CASCADE_MAX_HEIGHT: float = 0.6
    CASCADE_OUTLET_COEFF: float = 0.008

    # Feedforward
    ENABLE_FEEDFORWARD: bool = True

    @property
    def MAX_SAMPLES(self) -> int:
        return int(self.DISPLAY_SECONDS / self.DT)
