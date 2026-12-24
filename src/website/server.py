"""Serve the research prototype and its similar-petition check.

Run from the repository root, with a local Ollama server and `ollama pull nomic-embed-text`:
    python3 website/server.py
then open http://localhost:8000.

POST /api/similar {"title": "..."} returns {"petitions": [[id, action, background, signatures, additional_details], ...]}:
the open petitions whose title embedding is within --threshold cosine distance of the draft
title, closest first, at most five. This follows the live service, which compares the draft
title against open petitions by embedding distance (alphagov/e-petitions Petition.duplicates).

Loading the page refreshes website/petitions.json from the live petitions API in the background
when the file is older than --refresh-hours (build_petitions.fetch_open). The page is served at
once from the current file; the new list and its title index replace the old ones when ready. A
failed refresh keeps the old file and is retried after the same interval.

POST /api/advice {"title", "summary", "details"} gives the draft a unique id (SHA-256 of the texts
and a nonce, protocol.new_id) and sends both over TCP to the scheduler at the [scheduler] host and
port in app.config. The scheduler replies {"text", "violations", "suggestions", "duplicates"}, where
duplicates is the duplication checker's result passed on unchanged ({"threshold", "candidates"}). Returns
{"id", "text", "violations": [{"label", "rule", "score"}], "suggestions": [{"label", "rule", "text",
"generated"}], "duplicates": {"threshold", "petitions": [{"petition_id", "action", "signatures", "cosine",
"likely_duplicate"}]}}. duplicates is null when the reply has none or it is malformed, so advice still
shows. 503 {"id", "error"} if the scheduler fails or its reply has no text.
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
WEBSITE = ROOT / 'website'
sys.path.insert(0, str(ROOT))
from duplication_checker.checker import EmbeddingCache, EmbeddingIndex, OllamaEmbedder, PairProviderError  # noqa: E402
from website.build_petitions import fetch_open, write_rows  # noqa: E402
from protocol import ServiceError, WireError, call, new_id, read_draft  # noqa: E402
import settings  # noqa: E402

TITLE_LIMIT = 80  # matches the title field limit in app.js
SIMILAR_LIMIT = 5
PAGES = ('/', '/index.html')


def load_index(rows, cache):
    """Title index over rows. The cache is keyed per title, so only titles new since the last load embed."""
    return EmbeddingIndex(dict(zip((row[0] for row in rows), cache.embed([row[1] for row in rows]))))


def top_petitions(result):
    """The duplication checker's {"threshold", "candidates"} as the page shows it."""
    return {'threshold': float(result['threshold']),
            'petitions': [{'petition_id': int(row['petition_id']), 'action': str(row['action']),
                           'signatures': int(row['signatures']), 'cosine': float(row['cosine']),
                           'likely_duplicate': row['decision'] == 'same_requested_action'}
                          for row in result['candidates']]}


def structured_advice(result):
    """The generator's violations and suggestions as the page shows them. generated: the model wrote the text."""
    return {'violations': [{'label': str(row['label']), 'rule': str(row['rule']), 'score': float(row['score'])}
                           for row in result['violations']],
            'suggestions': [{'label': str(row['label']), 'rule': str(row['rule']), 'text': str(row['text']),
                             'generated': row['source'] == 'model'} for row in result['suggestions']]}


class Refresher:
    """Refresh a petitions file from the live API in the background when it is older than max_age seconds."""
    def __init__(self, path, max_age, on_update, fetch=fetch_open):
        self.path, self.max_age, self.on_update, self.fetch = Path(path), max_age, on_update, fetch
        self.last_attempt = 0.0
        self.thread = None
        self._lock = threading.Lock()

    def maybe_start(self):
        with self._lock:
            if self.thread and self.thread.is_alive():
                return False
            if time.time() - max(self.path.stat().st_mtime, self.last_attempt) < self.max_age:
                return False
            self.last_attempt = time.time()
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
            return True

    def _run(self):
        try:
            rows = self.fetch()
            write_rows(rows, self.path)
            self.on_update(rows)
            print(f'Refreshed {len(rows):,} open petitions from the petitions API', flush=True)
        except (OSError, ValueError, PairProviderError) as error:
            print(f'Petition refresh failed, keeping the current list: {error}', flush=True)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, similar, advise, refresh=None, **kwargs):
        self.similar = similar
        self.advise = advise
        self.refresh = refresh
        super().__init__(*args, directory=str(WEBSITE), **kwargs)

    def do_GET(self):
        if self.refresh and self.path.split('?')[0] in PAGES:
            self.refresh()
        super().do_GET()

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

    def read_draft_body(self):
        """Return {"id", "title", "summary", "details"} with a new id, or None after sending a 400."""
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
            self.send_json(400, {'error': str(error) or 'Send {"title", "summary", "details"} as JSON.'})
            return None
        return {'id': draft_id, **draft}

    def post_advice(self):
        request = self.read_draft_body()
        if request is None:
            return
        draft_id = request['id']
        try:
            result = self.advise(request)
            text = result.get('text')
            if not isinstance(text, str) or not text.strip():
                raise WireError('scheduler reply has no text')
        except WireError as error:
            self.log_error('advice %s failed: %s', draft_id, error)
            return self.send_json(503, {'id': draft_id, 'error': 'Advice is unavailable.'})
        try:
            duplicates = top_petitions(result['duplicates'])
        except (KeyError, TypeError, ValueError) as error:
            self.log_error('advice %s: no usable duplicates in scheduler reply: %r', draft_id, error)
            duplicates = None
        try:
            advice = structured_advice(result)
        except (KeyError, TypeError, ValueError) as error:
            self.log_error('advice %s: no usable violations or suggestions in scheduler reply: %r', draft_id, error)
            advice = {'violations': None, 'suggestions': None}  # the page shows the plain text instead
        self.send_json(200, {'id': draft_id, 'text': text, **advice, 'duplicates': duplicates})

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
    parser.add_argument('--refresh-hours', type=float, default=24,
                        help='Refresh petitions.json from the live API on a page load once it is this old.')
    parser.add_argument('--advice-timeout', type=float,
                        default=timeouts.getfloat('ab') + timeouts.getfloat('c'),
                        help='Seconds to wait for the scheduler (default: [timeouts] ab + c in app.config).')
    args = parser.parse_args(argv)
    scheduler_address = (scheduler['host'], scheduler.getint('port'))

    path = WEBSITE / 'petitions.json'
    rows = json.loads(path.read_text(encoding='utf-8'))
    embedder = OllamaEmbedder(args.model, url=args.ollama_url)
    try:
        cache = EmbeddingCache(embedder, WEBSITE / '.cache' / f'titles-{args.model}.f32', batch_size=128)
    except PairProviderError:
        raise SystemExit(f'Ollama model {args.model} is not installed locally. '
                         f'Run `ollama pull {args.model}` with Ollama running.')
    # One tuple, replaced whole, so a request never pairs a new index with old rows.
    state = {'current': (load_index(rows, cache), {row[0]: row for row in rows})}

    def similar(title):
        index, by_id = state['current']
        hits = index.nearest(embedder.embed([title])[0], SIMILAR_LIMIT, args.threshold)
        return [by_id[hit.petition_id] for hit in hits]

    def update(new_rows):
        state['current'] = (load_index(new_rows, cache), {row[0]: row for row in new_rows})

    refresher = Refresher(path, args.refresh_hours * 3600, update)

    def advise(request):
        return call(scheduler_address, request, args.advice_timeout)
    server = ThreadingHTTPServer((args.host, args.port),
                                 partial(Handler, similar=similar, advise=advise, refresh=refresher.maybe_start))
    print(f'{len(rows):,} open petitions indexed with {args.model}. Serving http://{args.host}:{args.port}; '
          f'advice from scheduler {scheduler_address[0]}:{scheduler_address[1]}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
