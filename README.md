# PID Aquarium

Interactive simulator of a PID-controlled water tank system.

## Features

- Real-time simulation of a water tank with PID control
- Adjustable Kp, Ki, Kd gains and setpoint via sliders
- Constant and pulse disturbance injection
- Ziegler-Nichols relay-based auto-tuning (non-blocking)
- Multiple controller modes: PID, PI, PD, PID+Feedforward
- Two-tank cascade control
- Performance metrics: overshoot, settling time, steady-state error
- Save/load PID presets (JSON)
- Export simulation data to CSV
- Bode plot analysis (linearized model)
- Dark Catppuccin-themed UI

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

## Controls

| Control | Description |
|---|---|
| Kp, Ki, Kd sliders | PID gains |
| Setpoint slider | Target water level |
| Disturb slider | Constant outflow disturbance |
| Reset | Clear data and restart |
| Auto-Tune | Ziegler-Nichols relay tuning |
| Pause/Resume | Freeze simulation |
| Pulse Dist | Apply decaying disturbance spike |
| PID/PI/PD/PID+FF | Select controller type |
| Save/Load Preset | Persist PID parameters |
| Export CSV | Save data to file |
| Bode Plot | Open frequency-domain analysis |
| Cascade | Enable two-tank cascade mode |
