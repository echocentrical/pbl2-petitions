"""Output generator TCP service (the last stage of the pipeline).

    python -m src.output_generator.server        (from the project root)

Listens on the [output_generator] host and port in app.config and speaks the wire format in
protocol.py: one request and one reply per connection.

    request  {"id": ..., "draft": {"title", "summary", "details"},
                         "classifier": {"scores": {...}, "labels": [...]},
                         "duplication_checker": {"candidates": [...]}}
    result   {"text": "...", "violations": [...], "suggestions": [...], "petitions": [...]}      (see advice.py)

The scheduler passes the result on to the website, which shows the violations and suggestions. With use_model = false
every suggestion is written from the built-in wording and no model is loaded.
"""
import threading

from protocol import server

from . import config
from .advice import build_result


def make_handler(generator=None, **options):
    """Build the request handler. options: max_petitions, max_suggestions, petition_url (default: app.config)."""
    options = {"max_petitions": config.MAX_PETITIONS, "max_suggestions": config.MAX_SUGGESTIONS,
               "petition_url": config.PETITION_URL, **options}
    # protocol.server runs each connection in its own thread; the model runs one request at a time.
    lock = threading.Lock()

    def generate(prompts):
        with lock:
            return generator.generate(prompts)

    def handle(message):
        return build_result(message, generate if generator else None, **options)

    return handle


def main():
    generator = None
    if config.USE_MODEL:
        if not config.MODEL_DIR.is_dir():
            raise SystemExit(f"model folder not found: {config.MODEL_DIR}\n"
                             "See \"Generator checkpoint\" in README.md, or set use_model = false in "
                             "[output_generator] of app.config.")
        from .model import Generator  # imports torch, so only when a model is used
        from .suggestions import DUPLICATE, prompt_for

        generator = Generator()
        generator.generate([prompt_for(DUPLICATE, {"title": "warm-up", "summary": "", "details": ""})])  # the first pass is slow; take it before accepting requests
    tcp = server(make_handler(generator), config.HOST, config.PORT, "output generator")
    mode = f"model on {generator.device}" if generator else "built-in wording only"
    print(f"output generator listening on {config.HOST}:{config.PORT} ({mode})", flush=True)
    try:
        tcp.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        tcp.server_close()


if __name__ == "__main__":
    main()
