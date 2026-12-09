#!/usr/bin/env python3
"""
Pipeline scheduler.

    website backend ──> [queue] ──> classifier ──────────┐
                                    duplication_checker ─┴─> combine (by id) ──> output_generator ──> back to backend

Everything speaks the wire format in protocol.py: one request and one reply per connection,
a 4-byte big-endian length followed by UTF-8 JSON, replies shaped
{"id", "ok": true, "result": {...}} or {"id", "ok": false, "error": "..."}.

  backend   -> scheduler           : {"id", "title", "summary", "details"}    (checked with protocol.read_draft)
  scheduler -> classifier          : {"id", "text": "<title>\\n<summary>\\n<details>"}   (blank parts left out)
  scheduler -> duplication_checker : {"id", "title", "summary", "details"}
  scheduler -> output_generator    : {"id", "classifier": <result>, "duplication_checker": <result>}   (see combine())
  scheduler -> backend             : the output generator's result plus "duplicates" (the duplication
                                     checker's result, so the website can show the top 5), or an error
                                     reply if any of the three failed or timed out

Scheduling:
  * Items wait in a FIFO queue.
  * The classifier and the duplication checker work on one item at a time. As soon as both
    results for an item are back, the combined item goes to the output generator and the next
    queued item is sent to the other two right away (so all three work in parallel).
  * A request whose backend connection is closed before the item starts is skipped.
    Keep the connection open until the reply arrives (protocol.call does).

Addresses and timeouts come from the shared app.config ([scheduler], [classifier],
[duplication_checker], [output_generator], [timeouts]); command-line flags override it.
"""
from __future__ import annotations

import argparse
import asyncio
import configparser
import json
import logging
import signal
import sys
from dataclasses import dataclass
from pathlib import Path

# protocol.py and settings.py sit in src/, the import root shared by all services.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import HEADER, MAX_MESSAGE, ServiceError, WireError, call, read_draft  # noqa: E402

log = logging.getLogger("scheduler")

TEXT_FIELDS = ("title", "summary", "details")
READ_TIMEOUT = 30.0  # seconds a backend has to deliver its request (same as protocol.server)


# ───────────────────────────── helpers ──────────────────────────────

async def read_message(reader: asyncio.StreamReader) -> object:
    """Read one framed message (the asyncio twin of protocol.receive)."""
    (size,) = HEADER.unpack(await reader.readexactly(HEADER.size))
    if size > MAX_MESSAGE:
        raise WireError("message too large")
    try:
        return json.loads(await reader.readexactly(size))
    except (ValueError, UnicodeError) as exc:
        raise WireError("message is not UTF-8 JSON") from exc


async def write_message(writer: asyncio.StreamWriter, value: object) -> None:
    """Write one framed message (the asyncio twin of protocol.send)."""
    body = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    if len(body) > MAX_MESSAGE:
        raise WireError("message too large")
    writer.write(HEADER.pack(len(body)) + body)
    await writer.drain()


async def wait_for_hangup(reader: asyncio.StreamReader) -> None:
    """Return when the peer closes its end. A client sends nothing after its request."""
    while await reader.read(1024):
        pass


def parse_addr(value: str) -> tuple[str, int]:
    host, _, port = value.rpartition(":")
    return host or "127.0.0.1", int(port)


class ProgramError(Exception):
    pass


def combine(job: "Job", classifier_result: dict, checker_result: dict) -> dict:
    """Build the output generator's message from the classifier's and the duplication checker's results.

    EDIT THIS to whatever format the output generator expects.
    """
    return {"id": job.id, "classifier": classifier_result, "duplication_checker": checker_result}


@dataclass
class Job:
    id: str            # the 64-hex draft id, also the matching key
    fields: dict       # title, summary, details (validated and stripped by read_draft)
    reply: asyncio.Future  # resolved with {"ok": True, "result": ...} or {"ok": False, "error": ...}
    abandoned: bool = False  # the backend hung up while the job was waiting


# ─────────── client for the classifier, checker and generator ───────────

class ProgramClient:
    """Calls one downstream program with protocol.call (a new connection per request).

    protocol.call checks that the reply carries the request's id and turns a service error,
    an unreachable program or a malformed reply into WireError. It blocks, so it runs in a
    worker thread; the timeout covers connecting, sending and waiting for the reply.
    """

    def __init__(self, name: str, host: str, port: int):
        self.name = name
        self.address = (host, port)

    async def request(self, payload: dict, timeout: float) -> dict:
        # call() gets a little longer than we wait, so our own timeout is the one that fires.
        work = asyncio.to_thread(call, self.address, payload, timeout + 1)
        try:
            return await asyncio.wait_for(work, timeout)
        except WireError as e:
            raise ProgramError(f"{self.name}: {e}") from None
        except TimeoutError:
            raise ProgramError(f"{self.name}: no reply within {timeout:g}s") from None


# ───────────────────────────── scheduler ────────────────────────────

class Scheduler:
    def __init__(self, args: argparse.Namespace):
        self.classifier = ProgramClient("classifier", *parse_addr(args.classifier))
        self.checker = ProgramClient("duplication_checker", *parse_addr(args.duplication_checker))
        self.generator = ProgramClient("output_generator", *parse_addr(args.output_generator))
        self.timeout_ab = args.timeout_ab
        self.timeout_c = args.timeout_c
        self.queue: asyncio.Queue[Job] = asyncio.Queue(maxsize=args.max_queue)
        # Combined items waiting for the output generator. Small bound = backpressure: the classifier and
        # the duplication checker won't run far ahead of a slow output generator.
        self.to_c: asyncio.Queue[tuple[Job, dict]] = asyncio.Queue(maxsize=args.c_buffer)
        self.inflight: set[str] = set()  # ids queued or being processed

    # ── backend side ──

    def submit(self, job: Job) -> None:
        if job.id in self.inflight:
            raise ServiceError("duplicate id: already in progress")
        try:
            self.queue.put_nowait(job)
        except asyncio.QueueFull:
            raise ServiceError("scheduler queue full") from None
        self.inflight.add(job.id)
        log.info("[%s] queued (queue size %d)", job.id[:8], self.queue.qsize())

    async def handle_backend(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """One connection = one request and one reply, like protocol.server."""
        try:
            try:
                message = await asyncio.wait_for(read_message(reader), READ_TIMEOUT)
            except (WireError, EOFError, OSError) as e:  # EOFError: connection closed mid-message
                log.info("dropped an unreadable request: %s", e)
                return

            reply = {"id": message.get("id") if isinstance(message, dict) else None}
            try:
                draft_id, fields = read_draft(message)
                job = Job(draft_id, fields, asyncio.get_running_loop().create_future())
                self.submit(job)
            except ServiceError as e:
                reply.update(ok=False, error=str(e))
            else:
                hung_up = asyncio.create_task(wait_for_hangup(reader))
                try:
                    await asyncio.wait({job.reply, hung_up}, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    hung_up.cancel()
                if not job.reply.done():
                    job.abandoned = True
                    log.info("[%s] backend hung up before the reply", job.id[:8])
                    return
                reply.update(job.reply.result())

            try:
                await write_message(writer, reply)
            except (WireError, OSError) as e:
                log.warning("could not send the reply to the backend: %s", e)
        finally:
            writer.close()

    def _finish(self, job: Job, result: dict) -> None:
        self.inflight.discard(job.id)  # free the id *before* replying
        if not job.reply.done():
            job.reply.set_result({"ok": True, "result": result})

    def _fail(self, job: Job, error: str) -> None:
        log.error("[%s] failed: %s", job.id[:8], error)
        self.inflight.discard(job.id)
        if not job.reply.done():
            job.reply.set_result({"ok": False, "error": error})

    def _drop_abandoned(self, job: Job) -> bool:
        if job.abandoned:
            log.info("[%s] backend already disconnected, skipping", job.id[:8])
            self.inflight.discard(job.id)
        return job.abandoned

    # ── stage 1: classifier + duplication checker in parallel ──

    async def stage1_loop(self) -> None:
        while True:
            job = await self.queue.get()
            try:
                if self._drop_abandoned(job):
                    continue

                log.info("[%s] -> classifier and duplication_checker", job.id[:8])
                text = "\n".join(job.fields[k] for k in TEXT_FIELDS if job.fields[k])
                payload_classifier = {"id": job.id, "text": text}
                payload_checker = {"id": job.id, **job.fields}
                results = await asyncio.gather(
                    self.classifier.request(payload_classifier, self.timeout_ab),
                    self.checker.request(payload_checker, self.timeout_ab),
                    return_exceptions=True,
                )
                errors = [str(r) for r in results if isinstance(r, BaseException)]
                if errors:
                    raise ProgramError("; ".join(errors))

                combined = combine(job, *results)
                log.info("[%s] classifier and duplication_checker done, combined", job.id[:8])
                await self.to_c.put((job, combined))  # blocks only if the output generator is far behind
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self._fail(job, str(e))

    # ── stage 2: output generator ──

    async def stage3_loop(self) -> None:
        while True:
            job, combined = await self.to_c.get()
            try:
                if self._drop_abandoned(job):
                    continue
                log.info("[%s] -> output_generator", job.id[:8])
                result = await self.generator.request(combined, self.timeout_c)
                log.info("[%s] output_generator done, replying to backend", job.id[:8])
                self._finish(job, {**result, "duplicates": combined["duplication_checker"]})
            except asyncio.CancelledError:
                raise
            except Exception as e:
                self._fail(job, str(e))


# ───────────────────────────── entry point ──────────────────────────

BUILTIN_PORTS = {"scheduler": 9000, "classifier": 9001, "duplication_checker": 9002, "output_generator": 9003}


def default_config() -> Path | None:
    """The shared app.config: the same file settings.py reads (APP_CONFIG, else <project root>/app.config)."""
    try:
        import settings
    except FileNotFoundError:
        return None  # no app.config: built-in defaults
    return settings.CONFIG_PATH


def load_config(path: Path, required: bool) -> dict:
    """Read the .config file (INI) and return it as argparse defaults.

    A missing default file is fine (built-in defaults are used);
    a missing file passed with --config is an error.
    """
    cp = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    if not cp.read(path, encoding="utf-8"):
        if required:
            raise SystemExit(f"config file not found: {path}")
        return {}

    cfg: dict = {}
    try:
        for section, dest in (
            ("scheduler", "listen"),
            ("classifier", "classifier"),
            ("duplication_checker", "duplication_checker"),
            ("output_generator", "output_generator"),
        ):
            if not cp.has_section(section):
                continue
            host = cp.get(section, "host", fallback="127.0.0.1")
            port = cp.getint(section, "port", fallback=BUILTIN_PORTS[section])
            if not 1 <= port <= 65535:
                raise ValueError(f"[{section}] port {port} is out of range")
            cfg[dest] = f"{host}:{port}"
        for section, option, dest, getter in (
            ("scheduler", "max_queue", "max_queue", cp.getint),
            ("scheduler", "c_buffer", "c_buffer", cp.getint),
            ("timeouts", "ab", "timeout_ab", cp.getfloat),
            ("timeouts", "c", "timeout_c", cp.getfloat),
        ):
            if cp.has_option(section, option):
                cfg[dest] = getter(section, option)
    except (configparser.Error, ValueError) as e:
        raise SystemExit(f"bad config file {path}: {e}")
    return cfg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Priority: command-line flags > config file > built-in defaults."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", help="config file (default: the shared app.config)")
    known, _ = pre.parse_known_args(argv)
    if known.config:
        cfg = load_config(Path(known.config), required=True)
    else:
        path = default_config()
        cfg = load_config(path, required=False) if path else {}

    p = argparse.ArgumentParser(description="Pipeline scheduler", parents=[pre])
    p.add_argument("--listen", default="127.0.0.1:9000", help="where the website backend connects (host:port)")
    p.add_argument("--classifier", default="127.0.0.1:9001", help="the classifier (host:port)")
    p.add_argument("--duplication-checker", default="127.0.0.1:9002", help="the duplication checker (host:port)")
    p.add_argument("--output-generator", default="127.0.0.1:9003", help="the output generator (host:port)")
    p.add_argument("--timeout-ab", type=float, default=60.0,
                   help="seconds to wait for the classifier and for the duplication checker")
    p.add_argument("--timeout-c", type=float, default=60.0, help="seconds to wait for the output generator")
    p.add_argument("--max-queue", type=int, default=1000, help="max waiting items before new ones are rejected")
    p.add_argument("--c-buffer", type=int, default=1, help="combined items allowed to wait for the output generator")
    p.set_defaults(**cfg)  # config file overrides the built-in defaults above
    return p.parse_args(argv)


async def run(args: argparse.Namespace, stop: asyncio.Event, ready: asyncio.Event | None = None) -> None:
    sched = Scheduler(args)
    host, port = parse_addr(args.listen)
    server = await asyncio.start_server(sched.handle_backend, host, port)
    tasks = [asyncio.create_task(sched.stage1_loop()), asyncio.create_task(sched.stage3_loop())]
    log.info("scheduler listening on %s:%d", host, port)
    if ready is not None:
        ready.set()
    try:
        await stop.wait()
    finally:
        log.info("shutting down")
        server.close()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    await run(args, stop)


if __name__ == "__main__":
    asyncio.run(main())