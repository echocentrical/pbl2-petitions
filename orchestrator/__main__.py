"""Start the orchestrator and the duplication checker, each on its own local TCP port.

Run from the repository root with Ollama running and the judge model pulled:
    python3 -m orchestrator                  # both
    python3 -m orchestrator duplicates       # only the named one, e.g. one per terminal

orchestrator :9100, duplicates :9101. The criteria checker and advice generator are separate
services, expected at --criteria and --generator. The website server (website/server.py)
sends drafts to the orchestrator.
"""
import argparse
from pathlib import Path
import threading

from duplication_checker import service as duplicates_service
from duplication_checker.checker import OllamaPairProvider
from orchestrator import service as orchestrator_service
from orchestrator.protocol import server

ROOT = Path(__file__).resolve().parents[1]
PORTS = {'orchestrator': orchestrator_service.DEFAULT_PORT, 'duplicates': duplicates_service.DEFAULT_PORT}


def address(value):
    host, _, port = value.rpartition(':')
    return host, int(port)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('services', nargs='*', metavar='SERVICE', help='orchestrator, duplicates (default: both)')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--criteria', type=address, default='127.0.0.1:9102', help='host:port of the criteria checker.')
    parser.add_argument('--generator', type=address, default='127.0.0.1:9103', help='host:port of the advice generator.')
    parser.add_argument('--timeout', type=float, default=300, help='Seconds the orchestrator waits for each service.')
    parser.add_argument('--model', default='gemma4:latest', help='Installed local Ollama model for the duplicate judge.')
    parser.add_argument('--ollama-url', default='http://localhost:11434/api/generate')
    parser.add_argument('--model-timeout', type=float, default=180, help='Seconds per duplicate-judge request.')
    parser.add_argument('--top-k', type=int, default=10, help='Open petitions the duplicate judge compares.')
    parser.add_argument('--petitions', default=str(ROOT / 'website' / 'petitions.json'))
    args = parser.parse_args(argv)
    names = args.services or list(PORTS)
    unknown = set(names) - set(PORTS)
    if unknown:
        parser.error(f'unknown service {", ".join(sorted(unknown))}; choose from {", ".join(PORTS)}')

    def duplicates():
        judge = OllamaPairProvider(args.model, url=args.ollama_url, timeout=args.model_timeout)
        if judge.model_digest() is None:
            raise SystemExit(f'Ollama model {args.model} is not installed locally. '
                             f'Run `ollama pull {args.model}` with Ollama running.')
        return duplicates_service.build(args.petitions, judge, args.top_k)

    builders = {
        'orchestrator': lambda: orchestrator_service.build((args.host, PORTS['duplicates']), args.criteria,
                                                           args.generator, args.timeout),
        'duplicates': duplicates,
    }
    for name in names:
        tcp = server(builders[name](), args.host, PORTS[name], name)
        threading.Thread(target=tcp.serve_forever, daemon=True).start()
        print(f'{name} listening on {args.host}:{PORTS[name]}', flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
