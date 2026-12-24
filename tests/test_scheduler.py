"""Tests for src/scheduler/scheduler.py (drop into tests/).

Starts mock programs for the classifier (A), the duplication checker (B) and the output generator (C)
with the real protocol.server on free ports,
writes a throwaway config for them, runs the real scheduler and talks to it the way the
website backend does, with protocol.call. No pytest plugins needed.
"""
import asyncio
import configparser
import contextlib
import hashlib
import importlib.util
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # protocol.py and settings.py are imported by plain name

import protocol  # noqa: E402
from protocol import ServiceError, WireError, call  # noqa: E402


def _load_scheduler():
    path = ROOT / "src" / "scheduler" / "scheduler.py"
    spec = importlib.util.spec_from_file_location("scheduler_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses needs the module registered
    spec.loader.exec_module(mod)
    return mod


sched = _load_scheduler()


# ───────────────────────────── helpers ──────────────────────────────

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def draft_id(name) -> str:
    """A valid 64-hex draft id for a readable test name."""
    return hashlib.sha256(str(name).encode()).hexdigest()


def job(name, title="t1", summary="t2", details="t3"):
    return {"id": draft_id(name), "title": title, "summary": summary, "details": details}


def mock_handler(name, delay, log, silent, errors):
    """Mock program on protocol.server. Logs (name, 'recv'/'send', id); echoes what it received.

    The mocks are keyed A = classifier, B = duplication_checker, C = output_generator.
    """

    def handle(message):
        mid = message["id"]
        log.append((name, "recv", mid))
        if (name, mid) in silent:
            time.sleep(5)  # longer than the scheduler's 1 s timeout
        time.sleep(delay)
        if (name, mid) in errors:
            raise ServiceError("boom")
        log.append((name, "send", mid))
        if name == "C":
            return {"final": "C", "classifier_got": message["classifier"]["got"],
                    "checker_got": message["duplication_checker"]["got"], "draft": message["draft"]}
        return {"got": message}

    return handle


@contextlib.asynccontextmanager
async def pipeline(tmp_path, delays=(0.05, 0.05, 0.05), silent=(), errors=(), down=()):
    log, tcps, ports = [], [], {}
    for name, delay in zip("ABC", delays):
        if name in down:
            ports[name] = free_port()  # nothing listens there
            continue
        tcp = protocol.server(mock_handler(name, delay, log, silent, errors), "127.0.0.1", 0, f"mock {name}")
        threading.Thread(target=tcp.serve_forever, args=(0.05,), daemon=True).start()
        tcps.append(tcp)
        ports[name] = tcp.server_address[1]
    ports["sched"] = free_port()

    cfg = tmp_path / "t.config"
    cfg.write_text(
        f"[scheduler]\nport = {ports['sched']}\n"
        f"[classifier]\nport = {ports['A']}\n"
        f"[duplication_checker]\nport = {ports['B']}\n"
        f"[output_generator]\nport = {ports['C']}\n"
        "[timeouts]\nab = 1\nc = 1\n"
    )
    args = sched.parse_args(["--config", str(cfg)])
    stop, ready = asyncio.Event(), asyncio.Event()
    task = asyncio.create_task(sched.run(args, stop, ready))
    await asyncio.wait_for(ready.wait(), 5)
    try:
        yield ("127.0.0.1", ports["sched"]), log
    finally:
        stop.set()
        await task
        for tcp in tcps:
            tcp.shutdown()
            tcp.server_close()


async def ask(address, message):
    """What the website does: one protocol.call. Returns the result, or the WireError it raised."""
    try:
        return await asyncio.to_thread(call, address, message, 10)
    except WireError as e:
        return e


def start(address, message):
    """Start a request in the background (the next one can follow right away, in order)."""
    return asyncio.create_task(ask(address, message))


# ───────────────────────────── config ───────────────────────────────

def test_reads_shared_app_config():
    path = ROOT / "app.config"
    if not path.exists():
        pytest.skip("no app.config in the project root")
    cp = configparser.ConfigParser(inline_comment_prefixes=("#", ";"), interpolation=None)
    cp.read(path, encoding="utf-8")

    def addr(section):
        return f"{cp.get(section, 'host', fallback='127.0.0.1')}:{cp.getint(section, 'port')}"

    args = sched.parse_args(["--config", str(path)])
    assert args.listen == addr("scheduler")
    assert args.classifier == addr("classifier")
    assert args.duplication_checker == addr("duplication_checker")
    assert args.output_generator == addr("output_generator")
    assert args.timeout_ab == cp.getfloat("timeouts", "ab")
    assert args.timeout_c == cp.getfloat("timeouts", "c")
    assert args.max_queue == cp.getint("scheduler", "max_queue")


def test_config_partial_override_and_errors(tmp_path):
    good = tmp_path / "good.config"
    good.write_text(
        "[scheduler]\nport = 8000\n[classifier]\nhost = 10.0.0.5\nport = 8001\nmodel_dir = model  ; ignored\n"
        "[output_generator]\nport = 8003  # inline comment\n[timeouts]\nc = 5\n"
    )
    a = sched.parse_args(["--config", str(good)])
    assert a.listen == "127.0.0.1:8000"
    assert a.classifier == "10.0.0.5:8001"
    assert a.duplication_checker == "127.0.0.1:9002"  # not in file -> built-in default
    assert a.output_generator == "127.0.0.1:8003"
    assert a.timeout_c == 5.0 and a.timeout_ab == 60.0
    assert sched.parse_args(["--config", str(good), "--classifier", "127.0.0.1:7001"]).classifier == "127.0.0.1:7001"

    bad = tmp_path / "bad.config"
    bad.write_text("[classifier]\nport = 99999\n")
    with pytest.raises(SystemExit, match="out of range"):
        sched.parse_args(["--config", str(bad)])
    with pytest.raises(SystemExit, match="not found"):
        sched.parse_args(["--config", str(tmp_path / "missing.config")])


def test_without_a_flag_the_shared_config_is_used(tmp_path, monkeypatch):
    shared = tmp_path / "app.config"
    shared.write_text("[scheduler]\nport = 8123\n[timeouts]\nab = 7\n")
    monkeypatch.setattr(sched, "default_config", lambda: shared)
    args = sched.parse_args([])
    assert args.listen == "127.0.0.1:8123" and args.timeout_ab == 7.0

    monkeypatch.setattr(sched, "default_config", lambda: None)  # no app.config at all
    assert sched.parse_args([]).listen == "127.0.0.1:9000"


# ──────────────────────────── pipeline ──────────────────────────────

def test_each_program_gets_its_own_request(tmp_path):
    async def scenario():
        async with pipeline(tmp_path) as (address, _):
            return await ask(address, job(1, "a", "b", "c"))

    r = asyncio.run(scenario())
    assert r["final"] == "C"
    assert r["classifier_got"] == {"id": draft_id(1), "text": "a\nb\nc"}  # classifier format: id + text
    assert r["checker_got"] == {"id": draft_id(1), "title": "a", "summary": "b", "details": "c"}
    assert r["draft"] == {"title": "a", "summary": "b", "details": "c"}  # the generator gets the draft too
    assert r["duplicates"] == {"got": r["checker_got"]}  # the checker's result, passed on for the website


def test_blank_details_are_left_out_of_the_classifier_text(tmp_path):
    async def scenario():
        async with pipeline(tmp_path) as (address, _):
            return await ask(address, job(1, "a", "b", ""))

    r = asyncio.run(scenario())
    assert r["final"] == "C"
    assert r["classifier_got"] == {"id": draft_id(1), "text": "a\nb"}
    assert r["checker_got"] == {"id": draft_id(1), "title": "a", "summary": "b", "details": ""}


def test_next_item_starts_while_c_is_busy(tmp_path):
    async def scenario():
        async with pipeline(tmp_path, delays=(0.1, 0.05, 0.4)) as (address, log):
            tasks = []
            for i in range(1, 5):
                tasks.append(start(address, job(i)))
                await asyncio.sleep(0.05)  # arrive in order
            return await asyncio.gather(*tasks), log

    replies, log = asyncio.run(scenario())
    assert all(r["final"] == "C" for r in replies)
    assert [r["classifier_got"]["id"] for r in replies] == [draft_id(i) for i in range(1, 5)]
    assert [m[2] for m in log if m[:2] == ("C", "send")] == [draft_id(i) for i in range(1, 5)]  # FIFO
    one, two = draft_id(1), draft_id(2)
    # A got item 2 before C finished item 1 -> A/B and C overlap
    assert log.index(("A", "recv", two)) < log.index(("C", "send", one))
    # but A/B never start item 2 before both finished item 1
    assert log.index(("A", "send", one)) < log.index(("A", "recv", two))
    assert log.index(("B", "send", one)) < log.index(("A", "recv", two))


def test_duplicate_id_is_refused_while_in_progress(tmp_path):
    async def scenario():
        async with pipeline(tmp_path, delays=(0.2, 0.2, 0.2)) as (address, _):
            first = start(address, job("dup"))
            await asyncio.sleep(0.05)
            second = await ask(address, job("dup"))
            return await first, second, await ask(address, job("dup"))  # the id is free again afterwards

    first, second, third = asyncio.run(scenario())
    assert first["final"] == "C"
    assert isinstance(second, WireError) and "duplicate" in str(second)
    assert third["final"] == "C"


def test_bad_requests_get_an_error_and_the_scheduler_keeps_going(tmp_path):
    async def scenario():
        async with pipeline(tmp_path) as (address, _):
            missing = await ask(address, {"id": draft_id("m"), "title": "only a title"})
            non_str = await ask(address, job("n", summary=5))
            too_long = await ask(address, job("l", title="x" * 81))
            bad_id = await ask(address, {**job("b"), "id": "not-a-hash"})
            not_object = await asyncio.to_thread(raw_exchange, address, [1, 2])
            for frame in (struct.pack(">I", 16) + b"this is not json",  # valid length, body is not JSON
                          struct.pack(">I", protocol.MAX_MESSAGE + 1),   # announces an over-large message
                          b"\x00\x00"):                                  # hangs up inside the header
                await asyncio.to_thread(raw_frame, address, frame)
            return missing, non_str, too_long, bad_id, not_object, await ask(address, job("fine"))

    missing, non_str, too_long, bad_id, not_object, fine = asyncio.run(scenario())
    assert "title and summary are required" in str(missing)
    assert "summary must be text" in str(non_str)
    assert "title must be text of at most 80" in str(too_long)
    assert "64 lowercase hexadecimal" in str(bad_id)
    assert not_object["ok"] is False and not_object["id"] is None
    assert fine["final"] == "C"


def raw_exchange(address, message):
    with socket.create_connection(address, timeout=10) as sock:
        protocol.send(sock, message)
        return protocol.receive(sock)


def raw_frame(address, frame):
    """Send a broken frame and check the scheduler just closes the connection."""
    with socket.create_connection(address, timeout=10) as sock:
        sock.sendall(frame)
        sock.shutdown(socket.SHUT_WR)
        with pytest.raises(WireError):
            protocol.receive(sock)


def test_timeout_and_program_errors_do_not_block_queue(tmp_path):
    async def scenario():
        bad = {("B", draft_id("slow"))}, {("A", draft_id("bad-a")), ("C", draft_id("bad-c"))}
        async with pipeline(tmp_path, silent=bad[0], errors=bad[1]) as (address, _):
            tasks = []
            for name in ("slow", "bad-a", "bad-c", "ok"):
                tasks.append(start(address, job(name)))
                await asyncio.sleep(0.05)
            return await asyncio.gather(*tasks)

    slow, bad_a, bad_c, ok = asyncio.run(scenario())
    assert isinstance(slow, WireError) and "duplication_checker: no reply within 1s" in str(slow)
    assert isinstance(bad_a, WireError) and "classifier: " in str(bad_a) and str(bad_a).endswith("boom")
    assert isinstance(bad_c, WireError) and "output_generator: " in str(bad_c) and str(bad_c).endswith("boom")
    assert ok["final"] == "C"


def test_program_down_gives_error_not_hang(tmp_path):
    async def scenario():
        async with pipeline(tmp_path, down={"A"}) as (address, _):
            return await ask(address, job(1)), await ask(address, job(1))

    first, retry = asyncio.run(scenario())
    assert isinstance(first, WireError) and "classifier: " in str(first)
    # a failed item frees its id, so the same draft can be sent again
    assert isinstance(retry, WireError) and "classifier: " in str(retry) and "duplicate" not in str(retry)


def test_a_request_the_backend_gave_up_on_is_skipped(tmp_path):
    async def scenario():
        async with pipeline(tmp_path, delays=(0.4, 0.05, 0.05)) as (address, log):
            first = start(address, job("first"))
            await asyncio.sleep(0.1)  # A is busy with "first"
            quitter = socket.create_connection(address, timeout=10)
            protocol.send(quitter, job("gave-up"))
            await asyncio.sleep(0.1)  # queued behind "first"
            quitter.close()  # the website timed out and hung up
            await asyncio.sleep(0.1)
            third = await ask(address, job("third"))
            seen = any(m[2] == draft_id("gave-up") for m in log)
            again = await ask(address, job("gave-up"))  # its id is free again
            return await first, third, seen, again

    first, third, seen, again = asyncio.run(scenario())
    assert first["final"] == "C" and third["final"] == "C"
    assert not seen  # no program ever saw the abandoned request
    assert again["final"] == "C"

def test_classifier_and_duplication_checker_run_at_the_same_time(tmp_path):
    async def scenario():
        async with pipeline(tmp_path, delays=(0.3, 0.3, 0.01)) as (address, log):
            await ask(address, job(1))
            return [entry[:2] for entry in log]

    log = asyncio.run(scenario())
    assert set(log[:2]) == {("A", "recv"), ("B", "recv")}  # both started before either finished
