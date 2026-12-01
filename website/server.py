"""Serve the research prototype and its similar-petition check.

Run from the repository root, with a local Ollama server and `ollama pull nomic-embed-text`:
    python3 website/server.py
then open http://localhost:8000.

POST /api/similar {"title": "..."} returns {"petitions": [[id, action, background, signatures], ...]}:
the open petitions whose title embedding is within --threshold cosine distance of the draft
title, closest first, at most five. This follows the live service, which compares the draft
title against open petitions by embedding distance (alphagov/e-petitions Petition.duplicates).

POST /api/advice {"title", "summary", "details"} gives the draft a unique id (SHA-256 of the texts
and a nonce, protocol.new_id) and sends both over TCP to the scheduler at the [scheduler] host and
port in app.config. The scheduler replies {"text"}. Returns {"id", "text"}, or 503 {"id", "error"}
if the scheduler fails or its reply has no text.
"""
import argparse
from array import array
from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
WEBSITE = ROOT / 'website'
sys.path.insert(0, str(ROOT))
from duplication_checker.checker import (EMBEDDING_PREFIX, EmbeddingIndex, OllamaEmbedder,  # noqa: E402
                                         PairProviderError)
from protocol import ServiceError, WireError, call, new_id, read_draft  # noqa: E402
import settings  # noqa: E402

TITLE_LIMIT = 80  # matches the title field limit in app.js
SIMILAR_LIMIT = 5
BATCH = 128


def load_index(rows, embedder, cache):
    """Embed every petition title once. Reuse the cache while titles, model and prefix match."""
    digest = embedder.model_digest()
    if digest is None:
        raise SystemExit(f'Ollama model {embedder.model} is not installed locally. '
                         f'Run `ollama pull {embedder.model}` with Ollama running.')
    titles = [row[1] for row in rows]
    key = hashlib.sha256(json.dumps([embedder.model, digest, EMBEDDING_PREFIX,
                                     [[row[0], row[1]] for row in rows]]).encode()).hexdigest().encode()
    vectors = array('f')
    if cache.exists() and cache.read_bytes()[:64] == key:
        vectors.frombytes(cache.read_bytes()[64:])
    else:
        print(f'Embedding {len(titles):,} petition titles with {embedder.model}…', flush=True)
        for start in range(0, len(titles), BATCH):
            for vector in embedder.embed(titles[start:start + BATCH]):
                vectors.extend(vector)
        cache.parent.mkdir(exist_ok=True)
        partial_file = cache.with_suffix('.tmp')
        partial_file.write_bytes(key + vectors.tobytes())
        partial_file.replace(cache)
    dims = len(vectors) // len(rows)
    return EmbeddingIndex({row[0]: vectors[i * dims:(i + 1) * dims] for i, row in enumerate(rows)})


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, similar, advise, **kwargs):
        self.similar = similar
        self.advise = advise
        super().__init__(*args, directory=str(WEBSITE), **kwargs)

    def end_headers(self):
        # Revalidate on every load so an edited app.js is never served from the browser cache.
        if self.command == 'GET' or self.command == 'HEAD':
            self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def do_POST(self):
        if self.path == '/api/advice':
            return self.post_advice()
        if self.path != '/api/similar':
            return self.send_error(404)
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 4096:
                raise ValueError
            title = json.loads(self.rfile.read(length))['title'].strip()
            if not title or len(title) > TITLE_LIMIT:
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.send_json(400, {'error': f'Send {{"title": "..."}} with 1 to {TITLE_LIMIT} characters.'})
        try:
            petitions = self.similar(title)
        except PairProviderError as error:
            self.log_error('similar-petition check failed: %s %s', error.status, error)
            return self.send_json(503, {'error': 'The similar-petition check is unavailable.'})
        self.send_json(200, {'petitions': petitions})

    def post_advice(self):
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 16384:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError
            draft = {name: body.get(name, '') for name in ('title', 'summary', 'details')}
            draft_id, draft = read_draft({**draft, 'id': new_id(draft)})
        except (ValueError, ServiceError) as error:
            return self.send_json(400, {'error': str(error) or 'Send {"title", "summary", "details"} as JSON.'})
        try:
            text = self.advise({'id': draft_id, **draft}).get('text')
            if not isinstance(text, str) or not text.strip():
                raise WireError('scheduler reply has no text')
        except WireError as error:
            self.log_error('advice %s failed: %s', draft_id, error)
            return self.send_json(503, {'id': draft_id, 'error': 'Advice is unavailable.'})
        self.send_json(200, {'id': draft_id, 'text': text})

    def send_json(self, status, value):
        body = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)


def main(argv=None):
    scheduler = settings.section('scheduler')
    timeouts = settings.section('timeouts')
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--model', default='nomic-embed-text', help='Installed local Ollama embedding model.')
    parser.add_argument('--ollama-url', default='http://localhost:11434/api/embed')
    parser.add_argument('--threshold', type=float, default=.25,
                        help='Maximum cosine distance shown as similar (default 0.25, tuned for nomic-embed-text).')
    parser.add_argument('--advice-timeout', type=float,
                        default=timeouts.getfloat('ab') + timeouts.getfloat('c'),
                        help='Seconds to wait for the scheduler (default: [timeouts] ab + c in app.config).')
    args = parser.parse_args(argv)
    scheduler_address = (scheduler['host'], scheduler.getint('port'))

    rows = json.loads((WEBSITE / 'petitions.json').read_text(encoding='utf-8'))
    embedder = OllamaEmbedder(args.model, url=args.ollama_url)
    index = load_index(rows, embedder, WEBSITE / '.cache' / f'title-embeddings-{args.model}.bin')
    by_id = {row[0]: row for row in rows}

    def similar(title):
        hits = index.nearest(embedder.embed([title])[0], SIMILAR_LIMIT, args.threshold)
        return [by_id[hit.petition_id] for hit in hits]

    def advise(request):
        return call(scheduler_address, request, args.advice_timeout)

    server = ThreadingHTTPServer((args.host, args.port), partial(Handler, similar=similar, advise=advise))
    print(f'{len(rows):,} open petitions indexed with {args.model}. Serving http://{args.host}:{args.port}; '
          f'advice from scheduler {scheduler_address[0]}:{scheduler_address[1]}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
