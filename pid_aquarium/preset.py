import json
import os
from typing import Optional

from .pid import Controller

PRESET_DIR = os.path.join(os.path.expanduser("~"), ".pid_aquarium_presets")


def _ensure_dir() -> None:
    os.makedirs(PRESET_DIR, exist_ok=True)


def list_presets() -> list[str]:
    _ensure_dir()
    files = [f for f in os.listdir(PRESET_DIR) if f.endswith(".json")]
    return sorted(files)


def save_preset(name: str, controller: Controller) -> str:
    _ensure_dir()
    filename = f"{name}.json" if not name.endswith(".json") else name
    path = os.path.join(PRESET_DIR, filename)
    with open(path, "w") as f:
        json.dump(controller.to_dict(), f, indent=2)
    return path


def load_preset(name: str) -> Optional[dict]:
    _ensure_dir()
    filename = f"{name}.json" if not name.endswith(".json") else name
    path = os.path.join(PRESET_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def delete_preset(name: str) -> bool:
    filename = f"{name}.json" if not name.endswith(".json") else name
    path = os.path.join(PRESET_DIR, filename)
    if os.path.exists(path):
        os.remove(path)
        return True
    return False
