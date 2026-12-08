"""Start the duplication checker TCP service on the [duplication_checker] address in app.config.

Run from the repository root with Ollama running and the embedding model pulled:
    python3 -m duplication_checker
The first start embeds every open petition; later starts read the vector cache.
The scheduler ([scheduler] in app.config) sends drafts here. APP_CONFIG overrides the config path.
"""
import argparse
from pathlib import Path

from duplication_checker import service
from duplication_checker.checker import (EMBEDDING_PREFIX, GATE_THRESHOLD, CosineJudge, PairProviderError,
                                         embedding_cache, make_ranker)
from protocol import server
import settings

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    config = settings.section('duplication_checker')
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--embed-model', default='nomic-embed-text', help='Installed local Ollama embedding model.')
    parser.add_argument('--embed-url', default='http://localhost:11434/api/embed')
    parser.add_argument('--embedding-dir', default=str(ROOT / '.evaluation' / 'embeddings'),
                        help='Content-addressed vector cache (shared with the evaluation, gitignored).')
    parser.add_argument('--top-k', type=int, default=5, help='Similar open petitions returned per draft.')
    parser.add_argument('--threshold', type=float, default=GATE_THRESHOLD['cosine'],
                        help='Full-text cosine at or above which a petition is flagged as a likely duplicate.')
    parser.add_argument('--petitions', default=str(ROOT / 'website' / 'petitions.json'))
    args = parser.parse_args(argv)

    try:
        cache = embedding_cache(args.embed_model, EMBEDDING_PREFIX, args.embedding_dir, args.embed_url)
    except PairProviderError:
        raise SystemExit(f'Ollama model {args.embed_model} is not installed locally. '
                         f'Run `ollama pull {args.embed_model}` with Ollama running.')
    handle = service.build(args.petitions, make_ranker('hybrid', cache=cache), CosineJudge(cache),
                           args.top_k, args.threshold)
    host, port = config['host'], config.getint('port')
    tcp = server(handle, host, port, 'duplication checker')
    print(f'duplication checker listening on {host}:{port}', flush=True)
    try:
        tcp.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
