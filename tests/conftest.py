import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEST_CONFIG = Path(__file__).with_name("test.config")

# protocol.py and settings.py sit in src/ and are imported by plain name, like the other services do.
sys.path.insert(0, str(ROOT / "src"))

# Must be set before any src module is imported, so every test uses the test config.
os.environ["APP_CONFIG"] = str(TEST_CONFIG)

from src import settings  # noqa: E402

_cfg = settings.section("classifier")
ADDRESS = (_cfg.get("host"), _cfg.getint("port"))


@pytest.fixture(scope="session")
def server(tmp_path_factory):
    """Start the real TCP server in a subprocess and wait until it accepts connections."""
    log_path = tmp_path_factory.mktemp("server") / "server.log"
    with open(log_path, "w") as log_file:
        proc = subprocess.Popen(
            [sys.executable, "-m", "src.classifier.server"],
            cwd=ROOT,
            env={**os.environ, "APP_CONFIG": str(TEST_CONFIG)},
            stdout=log_file,
            stderr=log_file,
        )
        try:
            deadline = time.time() + 120
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"server exited early:\n{log_path.read_text()}")
                if time.time() > deadline:
                    raise RuntimeError(f"server did not start in time:\n{log_path.read_text()}")
                try:
                    socket.create_connection(ADDRESS, timeout=0.5).close()
                    break
                except OSError:
                    time.sleep(0.5)
            yield ADDRESS
        finally:
            proc.terminate()
            proc.wait(timeout=10)