# pbl2-petitions

Research tools for the UK Parliament petitions service, built on a local export of its petitions.

| Folder | What it holds |
| --- | --- |
| [src/website/](src/website/) | Backend and page: the petition creation journey, served by `src/website/server.py`. Sends drafts to the scheduler for advice and shows the reply. Its similar-petition check uses title embeddings from a local Ollama model via `duplication_checker.checker.EmbeddingIndex`. |
| [src/scheduler/](src/scheduler/) | Queues drafts, sends each to the classifier and the duplication checker in parallel, merges their results by id and passes them to the output generator. Returns the generator's reply to the website. |
| [src/classifier/](src/classifier/) | BERT multi-label classifier, one label per petition rule (`labels.py`). Scores a draft and returns the rules it may break. |
| [src/duplication_checker/](src/duplication_checker/) | Module: finds open petitions that ask for the same thing as a draft, plus its historical evaluation (`evaluation/`). |
| [src/output_generator/](src/output_generator/) | Turns the two results into advice: links likely duplicate petitions and writes a gentle suggestion for each raised label (fine-tuned flan-t5, with built-in wording as the fallback). |
| [src/protocol.py](src/protocol.py) | The TCP wire format every module uses (below). |
| [app.config](app.config), [src/settings.py](src/settings.py) | Host, port and options of each module, plus the timeouts. `settings.section(name)` reads it; `APP_CONFIG` overrides the path. |
| [tests/](tests/) | pytest suite for every module. `tests/test.config` gives the tests their own settings. |
| [scripts/](scripts/) | `make_mock_model.py` and `make_mock_generator.py` build stand-in models. `try_it.py` sends one request to a running service. |
| `model/`, `generator_model/` | Model files of the classifier and the output generator. Kept local and not committed. |
| `dataset/` | The petition export, `petitions_2015.01.01-2026.10.31.json`. Kept local and not committed. |

Each module folder has its own README, code and `tests/` folder. To add a module, create a new folder with an empty `__init__.py`, and a `tests/` folder with an empty `__init__.py`. Its tests will then run with the others.

## Deployment

```
browser ──HTTP──▶ src/website/server.py ──TCP──▶ scheduler [scheduler] :9000 ─┬─TCP──▶ duplication checker [duplication_checker] :9002
                          ◀─ text + duplicates ─┘                            ├─TCP──▶ classifier          [classifier]          :9001
                                                                              └─TCP──▶ output generator    [output_generator]    :9003
```

Each module is a separate process. All of them live in `src/` and read their host and port from `app.config`; the names in square brackets are the section names.

The website creates the id of each draft (`protocol.new_id`) and sends the draft to the scheduler. The scheduler queues drafts and sends each one to the classifier and the duplication checker at the same time. It then passes both results to the output generator and returns the generator's reply, with the duplication checker's result added as `duplicates`, to the website. The website shows the advice `text` and the five most similar open petitions.

Run everything from the repository root. Set up once:

```bash
python3 -m scripts.make_mock_model       # placeholder model/ for the classifier
python3 -m scripts.make_mock_generator   # placeholder generator_model/ (or set use_model = false in [output_generator])
ollama pull nomic-embed-text             # embeddings for the duplication checker and the website
```

Then start each module in its own terminal:

```bash
python3 -m src.classifier.server            # [classifier]          :9001
python3 -m src.output_generator.server      # [output_generator]    :9003
(cd src && python3 -m duplication_checker)  # [duplication_checker] :9002
python3 src/scheduler/scheduler.py          # [scheduler]           :9000
python3 src/website/server.py               # website               :8000
```

Open http://localhost:8000. The first start of the duplication checker embeds all open petitions, so it takes a while. To try one module without the others, use `python3 -m scripts.try_it classifier|checker|generator|scheduler ...`.

## Protocol

All modules speak the same wire format, implemented in [src/protocol.py](src/protocol.py): a 4-byte big-endian length followed by a UTF-8 JSON object (at most 1 MiB), with one request and one reply per connection. A reply is either `{"id": …, "ok": true, "result": {…}}` or `{"id": …, "ok": false, "error": "…"}`.

The id of a draft is a SHA-256 hash of the draft plus a random nonce (64 hex characters). The website creates it, every hop carries it, and every reply echoes it.

| Hop | Request | Result |
|---|---|---|
| Website → scheduler | `{"id", "title", "summary", "details"}` | `{"text", "suggestions", "petitions", "duplicates"}`: the output generator's result plus the duplication checker's result unchanged. The website shows `text` and the top 5 in `duplicates`. |
| Scheduler → duplication checker | `{"id", "title", "summary", "details"}` | `{"threshold", "candidates": [{"petition_id", "action", "signatures", "score", "cosine", "decision", "explanation"}]}` |
| Scheduler → classifier | `{"id", "text"}` (title, summary and details joined) | `{"scores", "labels"}` |
| Scheduler → output generator | `{"id", "classifier", "duplication_checker"}` (the two results above) | `{"text", "suggestions", "petitions"}` |

The classifier's labels are defined in [src/classifier/labels.py](src/classifier/labels.py); a label in the result means the petition may break that rule.

Titles are limited to 80 characters, summaries to 300 and details to 500.

## Dependencies

Requires:

- Python >= 3.11
- PyTorch >= 2.15
- Transformers (BERT classifier and flan-t5 output generator)
- Ollama >= v0.40.21, with the `nomic-embed-text` model (`ollama pull nomic-embed-text`), used by the duplication checker and the website

Python packages are listed in `requirements.txt`. Test tools (pytest) are in `requirements-dev.txt`.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -v
```

Run these from the repository root with Python 3.11 or newer. `tests/conftest.py` points the tests at `tests/test.config`, which uses its own ports, so the system can keep running while you test.

Tests that need a trained model are skipped when `model/` or `generator_model/` is missing. `tests/test_live_petitions.py` needs an internet connection.
