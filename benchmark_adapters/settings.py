"""Load only the documented nonempty variables. Never execute a shell file."""
import os
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parents[1] / ".env.example"


def load_settings(path):
    if path is None:
        return
    from dotenv import dotenv_values

    if not path.is_file():
        raise ValueError(f"{path} does not exist. Copy .env.example or use shell variables.")
    allowed = dotenv_values(TEMPLATE, interpolate=False)
    for name, value in dotenv_values(path, interpolate=False).items():
        if name in allowed and value:
            os.environ.setdefault(name, value)
