"""Tests for the classifier service, spoken to over protocol.py's wire format."""
import socket
import struct
from concurrent.futures import ThreadPoolExecutor

import pytest

from protocol import MAX_MESSAGE, WireError, call, receive, send
from src.classifier.labels import LABELS

ID = "a" * 64


def exchange(address, message):
    """Send one request and return the whole reply envelope, whatever it holds."""
    with socket.create_connection(address, timeout=30) as sock:
        send(sock, message)
        return receive(sock)


def test_valid_request(server):
    reply = exchange(server, {"id": ID, "text": "hello"})
    assert reply["ok"] is True
    assert reply["id"] == ID
    assert set(reply["result"]) == {"scores", "labels"}


def test_call_returns_the_result(server):
    result = call(server, {"id": ID, "text": "hello"}, timeout=30)
    assert set(result["scores"]) == set(LABELS)
    assert set(result["labels"]) <= set(LABELS)


def test_id_is_echoed_even_if_it_is_not_a_hash(server):
    # The classifier does not validate ids; the scheduler and the website do.
    assert exchange(server, {"id": 7, "text": "hello"})["id"] == 7
    assert exchange(server, {"text": "hello"})["id"] is None


@pytest.mark.parametrize("message", [{"id": ID, "text": ""}, {"id": ID, "text": "   "}, {"id": ID},
                                     {"id": ID, "text": 5}, {"id": ID, "text": ["a"]}])
def test_bad_text_is_rejected(server, message):
    with pytest.raises(WireError, match="non-empty string"):
        call(server, message, timeout=30)


def test_non_object_json_is_rejected(server):
    reply = exchange(server, [1, 2])
    assert reply["ok"] is False
    assert reply["id"] is None


def test_unicode_text(server):
    assert exchange(server, {"id": ID, "text": "naïve café 日本語 ✓"})["ok"] is True


def test_oversized_text_is_rejected(server):
    reply = exchange(server, {"id": ID, "text": "x" * 5000})  # over the 4096-byte limit in test.config
    assert reply["ok"] is False
    assert "too large" in reply["error"]


def test_one_request_per_connection(server):
    with socket.create_connection(server, timeout=30) as sock:
        send(sock, {"id": ID, "text": "hello"})
        assert receive(sock)["ok"] is True
        assert sock.recv(1) == b""  # the server closes after its reply


def test_broken_frames_are_dropped_and_the_server_keeps_going(server):
    garbage = b"this is not json"
    for frame in (struct.pack(">I", len(garbage)) + garbage,      # valid length, body is not JSON
                  struct.pack(">I", MAX_MESSAGE + 1),               # announces an over-large message
                  b"\x00\x00",                                      # hangs up in the middle of the header
                  struct.pack(">I", 100) + b"short"):               # hangs up in the middle of the body
        with socket.create_connection(server, timeout=30) as sock:
            sock.sendall(frame)
            sock.shutdown(socket.SHUT_WR)
            with pytest.raises(WireError):
                receive(sock)  # no reply: the connection just closes
    assert call(server, {"id": ID, "text": "still alive"}, timeout=30)["scores"]


def test_concurrent_requests_get_their_own_answers(server):
    ids = [f"{i:064x}" for i in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda i: call(server, {"id": i, "text": f"text {i}"}, timeout=60), ids))
    assert all(set(r) == {"scores", "labels"} for r in results)  # call() already checked every reply id