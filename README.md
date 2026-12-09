# pbl2-petitions

Research tools for the UK Parliament petitions service, built on a local export of its petitions.

| Folder | What it holds |
| --- | --- |
| `dataset/` | The petition export, `petitions_2015.01.01-2026.10.31.json`. Kept local and not committed. |
| [duplication_checker/](duplication_checker/) | Module: finds open petitions that ask for the same thing as a draft, plus its historical evaluation. |
| [website/](website/) | Backend and page: the petition creation journey, served by `website/server.py`. Sends drafts to the scheduler for advice. Its similar-petition check uses title embeddings from a local Ollama model via `duplication_checker.checker.EmbeddingIndex`. |
| [protocol.py](protocol.py) | The TCP wire format every module uses (below). |
| [app.config](app.config), [settings.py](settings.py) | Host and port of each module. `settings.section(name)` reads it; `APP_CONFIG` overrides the path. |

Each module folder has its own README, code and `tests/` folder. To add a module, create a new folder with an empty `__init__.py`, and a `tests/` folder with an empty `__init__.py`. Its tests will then run with the others.

## Deployment

```
browser ──HTTP──▶ website/server.py ──TCP──▶ scheduler [scheduler] :9000 ─┬─TCP──▶ duplication checker [program_b] :9002
                    user input + id ◀─ text ─┘                             ├─TCP──▶ classifier          [classifier] :9001
                                                                           └─TCP──▶ generator           [program_c]  :9003
```

The scheduler queues drafts and generates the hash. It sends each draft to the duplication checker and the classifier, then sends their outputs to the generator, and replies to the website with the generator's text. The scheduler, classifier and generator are separate modules owned by other team members.

```sh
python3 -m duplication_checker     # needs `ollama pull nomic-embed-text`; first start embeds the open petitions
python3 website/server.py          # needs `ollama pull nomic-embed-text`; open http://localhost:8000
```

## Protocol

[protocol.py](protocol.py) defines it. Each TCP connection carries one request and one reply. Every message is a 4-byte big-endian length followed by UTF-8 JSON, at most 1 MiB. Every request carries the draft's `id`, a 64-character SHA-256 hex string of the three texts and a random nonce (`protocol.new_id`). Every reply must echo it, including error replies, and `protocol.call` rejects any reply with another id.

```
reply  {"id": "<request id>", "ok": true,  "result": { ... }}
       {"id": "<request id>", "ok": false, "error": "why"}
```

| Hop | Request | `result` |
| --- | --- | --- |
| Website → scheduler | `{"id", "title", "summary", "details"}` | `{"text", "duplicates"}`: the generator's text, and the duplication checker's `result` passed on unchanged |
| Scheduler → duplication checker | `{"id", "title", "summary", "details"}` | `{"threshold", "candidates": [{"petition_id", "action", "signatures", "score", "cosine", "decision", "explanation"}]}` |

Titles are at most 80 characters, summaries 300 and details 500, as in the website form. The scheduler's messages to the classifier and generator are for their owners to define.

## Tests

Run every test from the repository root with Python 3.9 or later:

```sh
python3 -m unittest discover -v
```
