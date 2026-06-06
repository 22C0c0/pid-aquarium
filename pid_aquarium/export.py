import csv
import os
from collections import deque
from typing import Sequence
from datetime import datetime

from .config import Config


def export_csv(
    t_data: Sequence[float],
    h_data: Sequence[float],
    sp_data: Sequence[float],
    u_data: Sequence[float],
    error_data: Sequence[float],
    filepath: str = "",
) -> str:
    if not filepath:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"pid_aquarium_data_{timestamp}.csv"
        filepath = os.path.join(Config.EXPORT_DIR, filename)

    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Time [s]", "Water Level [m]", "Setpoint [m]",
                         "Pump Command [-]", "Error [m]"])
        for t, h, sp, u, err in zip(t_data, h_data, sp_data, u_data, error_data):
            writer.writerow([f"{t:.4f}", f"{h:.6f}", f"{sp:.4f}",
                             f"{u:.6f}", f"{err:.6f}"])

    return filepath
