#!/usr/bin/env python3
"""Start the whole application: classifier, output generator, duplication checker, scheduler and website.

    python start.py                 (from the project root, in the environment with requirements.txt installed)

Checks what each part needs first, starts the parts in order, waits until each one answers, then prints the address
to open. Ctrl+C stops everything. If one part stops, the rest are stopped too. Each part writes to logs/<name>.log.

Hosts, ports and model folders come from app.config. A part whose host there is another computer is not started
here; start.py only checks that it answers.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import settings  # noqa: E402

OLLAMA = "http://localhost:11434/api/tags"
EMBEDDING_MODEL = "nomic-embed-text"
LOCAL = {"127.0.0.1", "localhost", "0.0.0.0", "::1"}
PARTS = [  # name in app.config, command, folder it runs in
    ("classifier", ["-m", "src.classifier.server"], ROOT),
    ("output_generator", ["-m", "src.output_generator.server"], ROOT),
    ("duplication_checker", ["-m", "duplication_checker"], ROOT / "src"),
    ("scheduler", ["src/scheduler/scheduler.py"], ROOT),
]


def answers(host, port):
    try:
        socket.create_connection((host, port), timeout=1).close()
        return True
    except OSError:
        return False


def address(name):
    section = settings.section(name)
    host = section["host"]
    return ("127.0.0.1" if host == "0.0.0.0" else host), section.getint("port")


def problems(website_port):
    """Everything that would stop the application from working, so it can be fixed in one go."""
    found = []
    try:
        with urllib.request.urlopen(OLLAMA, timeout=5) as reply:
            names = {m["name"].split(":")[0] for m in json.load(reply)["models"]}
        if EMBEDDING_MODEL not in names:
            found.append(f"The embedding model is missing. Run: ollama pull {EMBEDDING_MODEL}")
    except (OSError, ValueError, KeyError):
        found.append("Ollama is not running. Open the Ollama app, or run: ollama serve")
    for name, readme in (("classifier", "Classifier checkpoint"), ("output_generator", "Generator checkpoint")):
        section = settings.section(name)
        if section["host"] not in LOCAL or not section.getboolean("use_model", fallback=True):
            continue
        folder = ROOT / section["model_dir"]
        if not (folder / "config.json").exists():
            found.append(f'No trained {name.replace("_", " ")} in {folder}. See "{readme}" in README.md.')
    for name, port in [(n, address(n)[1]) for n, _, _ in PARTS if settings.section(n)["host"] in LOCAL] + [
            ("website", website_port)]:
        if answers("127.0.0.1", port):
            found.append(f"Port {port} ({name}) is already in use. Is the application already running?")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8000, help="website port")
    parser.add_argument("--wait", type=float, default=600,
                        help="seconds to wait for each part (the first duplicate index takes a few minutes)")
    args = parser.parse_args()
    if found := problems(args.port):
        sys.exit("Cannot start:\n" + "\n".join(f"- {p}" for p in found))

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    running = []
    try:
        for name, command, folder in PARTS + [("website", ["src/website/server.py", "--port", str(args.port)], ROOT)]:
            host, port = ("127.0.0.1", args.port) if name == "website" else address(name)
            if name != "website" and settings.section(name)["host"] not in LOCAL:
                if not answers(host, port):
                    raise SystemExit(f"{name} is set to {host}:{port} in app.config, but nothing answers there")
                print(f"{name}: using {host}:{port}", flush=True)
                continue
            log = open(logs / f"{name}.log", "w")
            process = subprocess.Popen([sys.executable, "-u", *command], cwd=folder, stdout=log, stderr=log,
                                       env={**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1"})
            running.append((name, process))
            started = time.time()
            while not answers(host, port):
                if process.poll() is not None or time.time() - started > args.wait:
                    tail = "\n".join((logs / f"{name}.log").read_text().splitlines()[-15:])
                    raise SystemExit(f"{name} did not start. End of logs/{name}.log:\n{tail}")
                time.sleep(0.3)
            print(f"{name}: ready on port {port} ({time.time() - started:.0f}s)", flush=True)
        print(f"\nOpen http://localhost:{args.port}   (Ctrl+C stops everything)", flush=True)
        while True:
            for name, process in running:
                if process.poll() is not None:
                    raise SystemExit(f"{name} stopped (exit code {process.returncode}). See logs/{name}.log")
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        for _, process in reversed(running):
            process.terminate()
        for _, process in running:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    main()
