"""Classifier TCP service (program A of the pipeline).

    python -m src.classifier.server        (from the project root)

Listens on the [classifier] host and port in app.config and speaks the wire format in
protocol.py: one request and one reply per connection.

    request  {"id": ..., "text": "..."}
    result   {"scores": {label: probability, ...}, "labels": [labels at or above the threshold]}

The scheduler sends the draft's title, summary and details joined into "text". Anything
wrong with the request comes back as {"ok": false, "error": ...}.
"""
import threading

from protocol import ServiceError, server

from . import config
from .deberta_cnn import CheckpointError
from .model import Classifier


def make_handler(classifier):
    # protocol.server runs each connection in its own thread; the model runs one request at a time.
    lock = threading.Lock()

    def handle(message):
        text = message.get("text") if isinstance(message, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ServiceError("'text' must be a non-empty string")
        if len(text.encode()) > config.MAX_REQUEST_BYTES:
            raise ServiceError(f"text too large (limit {config.MAX_REQUEST_BYTES} bytes)")
        with lock:
            return classifier.predict([text])[0]

    return handle


def main():
    try:
        classifier = Classifier()
    except CheckpointError as exc:
        raise SystemExit(f"{exc}\nSee \"Classifier checkpoint\" in README.md.")
    classifier.predict(["warm-up"])  # the first forward pass is slow; take it before accepting requests
    tcp = server(make_handler(classifier), config.HOST, config.PORT, "classifier")
    print(f"classifier listening on {config.HOST}:{config.PORT} (device: {classifier.device})", flush=True)
    try:
        tcp.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        tcp.server_close()


if __name__ == "__main__":
    main()