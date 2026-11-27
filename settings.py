import os
from configparser import ConfigParser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(os.environ.get("APP_CONFIG", PROJECT_ROOT / "app.config"))

_parser = ConfigParser()
if not _parser.read(CONFIG_PATH):
    raise FileNotFoundError(f"Config file not found: {CONFIG_PATH}")


def section(name: str):
    return _parser[name]
