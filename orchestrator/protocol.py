"""TCP messages shared by the orchestrator and the services it calls.

Each connection carries one request and one reply. A message is a 4-byte big-endian
length followed by that many bytes of UTF-8 JSON.

Every message carries the draft's id, a 64-character SHA-256 hex string (new_id), so
concurrent requests can never be mixed up:
    request  {"id": ..., ...}
    reply    {"id": <same id>, "ok": true, "result": {...}}
             {"id": <same id>, "ok": false, "error": "..."}
call() rejects a reply whose id differs from its request's.
"""
import hashlib
import json
import re
import secrets
import socket
import socketserver
import struct
import traceback

HEADER = struct.Struct('>I')
MAX_MESSAGE = 1 << 20
LIMITS = {'title': 80, 'summary': 300, 'details': 500}  # the field limits in website/app.js


class WireError(RuntimeError):
    """A service could not be reached, replied with an error, or sent a malformed message."""


class ServiceError(Exception):
    """Raised by a service handler; its message is sent back to the caller."""


def send(sock, value):
    body = json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()
    if len(body) > MAX_MESSAGE:
        raise WireError('message too large')
    sock.sendall(HEADER.pack(len(body)) + body)


def _read_exact(sock, size):
    chunks = []
    while size:
        chunk = sock.recv(min(size, 65536))
        if not chunk:
            raise WireError('connection closed mid-message')
        chunks.append(chunk)
        size -= len(chunk)
    return b''.join(chunks)


def receive(sock):
    (size,) = HEADER.unpack(_read_exact(sock, HEADER.size))
    if size > MAX_MESSAGE:
        raise WireError('message too large')
    try:
        return json.loads(_read_exact(sock, size))
    except (ValueError, UnicodeError) as exc:
        raise WireError('message is not UTF-8 JSON') from exc


def call(address, message, timeout):
    """Send one request to (host, port) and return its result object, or raise WireError."""
    where = f'{address[0]}:{address[1]}'
    try:
        with socket.create_connection(address, timeout=timeout) as sock:
            send(sock, message)
            reply = receive(sock)
    except OSError as exc:
        raise WireError(f'{where}: {exc}') from exc
    if not isinstance(reply, dict) or not isinstance(reply.get('ok'), bool):
        raise WireError(f'{where}: malformed reply')
    if reply.get('id') != message['id']:
        raise WireError(f'{where}: reply id {reply.get("id")!r} does not match request {message["id"]}')
    if not reply['ok']:
        raise WireError(f'{where}: {reply.get("error") or "service error"}')
    if not isinstance(reply.get('result'), dict):
        raise WireError(f'{where}: result is not an object')
    return reply['result']


def server(handler, host, port, name):
    """Return a threading TCP server that answers each request with handler(message)."""
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.settimeout(30)
            try:
                message = receive(self.request)
            except (WireError, OSError):
                return
            reply = {'id': message.get('id') if isinstance(message, dict) else None}
            try:
                reply.update(ok=True, result=handler(message))
            except ServiceError as exc:
                reply.update(ok=False, error=str(exc))
            except Exception:  # the caller must get a reply rather than wait for its timeout
                traceback.print_exc()
                reply.update(ok=False, error=f'{name} failed unexpectedly')
            try:
                send(self.request, reply)
            except (WireError, OSError):
                pass

    socketserver.ThreadingTCPServer.allow_reuse_address = True
    tcp = socketserver.ThreadingTCPServer((host, port), Handler)
    tcp.daemon_threads = True
    return tcp


def new_id(draft):
    """SHA-256 of the three texts and a random nonce, so identical drafts still get distinct ids."""
    canonical = json.dumps({**draft, 'nonce': secrets.token_hex(16)}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def read_draft(message):
    """Validate {"id", "title", "summary", "details"}; return (id, {title, summary, details})."""
    if not isinstance(message, dict):
        raise ServiceError('expected a JSON object')
    draft_id = message.get('id')
    if not isinstance(draft_id, str) or not re.fullmatch(r'[0-9a-f]{64}', draft_id):
        raise ServiceError('id must be 64 lowercase hexadecimal characters')
    fields = {}
    for name, limit in LIMITS.items():
        value = message.get(name, '')
        if not isinstance(value, str) or len(value.strip()) > limit:
            raise ServiceError(f'{name} must be text of at most {limit} characters')
        fields[name] = value.strip()
    if not fields['title'] or not fields['summary']:
        raise ServiceError('title and summary are required')
    return draft_id, fields


def digest(draft_id, duplicates, criteria):
    """SHA-256 over the request id and both check outputs, as canonical JSON."""
    canonical = json.dumps({'id': draft_id, 'duplicates': duplicates, 'criteria': criteria},
                           ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode()).hexdigest()
