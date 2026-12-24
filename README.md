# pbl2-petitions

Research tools for the UK Parliament petitions service, built on a local export of its petitions.

| Folder | What it holds |
| --- | --- |
| [src/website/](src/website/) | Backend and page: the petition creation journey, served by `src/website/server.py`. Sends drafts to the scheduler for advice and shows the reply. Its similar-petition check uses title embeddings from a local Ollama model via `duplication_checker.checker.EmbeddingIndex`. |
| [src/scheduler/](src/scheduler/) | Queues drafts, sends each to the classifier and the duplication checker in parallel, merges their results by id and passes them to the output generator. Returns the generator's reply to the website. |
| [src/classifier/](src/classifier/) | DeBERTa-v3-base + CNN multi-label classifier (`deberta_cnn.py`), one independent sigmoid output per petition rule (`labels.py`), threshold 0.50. Returns the rules a draft may break. |
| [src/duplication_checker/](src/duplication_checker/) | Module: finds open petitions that ask for the same thing as a draft, plus its historical evaluation (`evaluation/`). |
| [src/output_generator/](src/output_generator/) | Turns the draft and the two results into advice: links likely duplicate petitions and writes a suggestion about this draft for each rule it may break (fine-tuned flan-t5-base, with built-in wording as the fallback). |
| [src/protocol.py](src/protocol.py) | The TCP wire format every module uses (below). |
| [app.config](app.config), [src/settings.py](src/settings.py) | Host, port and options of each module, plus the timeouts. `settings.section(name)` reads it; `APP_CONFIG` overrides the path. |
| [tests/](tests/) | pytest suite for every module. `tests/test.config` gives the tests their own settings. |
| [start.py](start.py) | Starts the whole application. |
| [scripts/](scripts/) | Train and evaluate the generator, check a classifier checkpoint, run real petitions end to end. `try_it.py` sends one request to a running service. `make_mock_*.py` build stand-in models for tests; the application does not use them. |
| [research/](research/) | Evaluation results of the classifier configurations we compared. |
| `models/` | Trained weights: `models/deberta-cnn/` and `models/flan-t5-petitions/`. Kept local and not committed. |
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

## Run it

You need Python 3.11 or newer, [Ollama](https://ollama.com), and the two trained checkpoints below.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # on an Intel Mac: requirements-intel-mac.txt
ollama pull nomic-embed-text           # embeddings for the duplication checker and the website
python start.py
```

Open http://localhost:8000, write a petition, and choose **Get advice** on the review page. `start.py` says what is missing if it cannot start, writes each service's output to `logs/`, and stops everything on Ctrl+C. The first start embeds every open petition, which takes a few minutes.

Models run on CUDA, then Apple Metal (MPS), then the CPU, whichever works first. Set `device` in `app.config` to choose one.

To try one service without the others, use `python -m scripts.try_it classifier|checker|generator|scheduler ...`.

### Classifier checkpoint

The trained DeBERTa-v3-base + CNN is not in the repository, and neither is its training code. Copy it to `models/deberta-cnn/`:

| File | What it is |
| --- | --- |
| `model.safetensors`, or one `.pt`, `.pth` or `.bin` file | The state dict of the encoder, the convolutions and the final linear layer. A training checkpoint that wraps it in `model_state_dict`, `state_dict` or `model` also works. |
| `config.json` | The DeBERTa encoder's configuration (`model.encoder.config.save_pretrained(...)`). |
| `tokenizer.json`, `tokenizer_config.json` | From `tokenizer.save_pretrained(...)`. |
| `cnn_head.json` | Needed when the head differs from the defaults: `{"activation": "relu", "pooling": "max", "padding": 0, "labels": [...]}`. `labels` is the order of the outputs; the default is the order in `labels.py`. |

Filter widths and counts are read from the weights. A checkpoint with missing or unexpected weights is refused. The weights cannot show the activation, pooling, padding or label order, so ask whoever trained it, then run:

```bash
python -m scripts.check_classifier
```

It scores real petitions and fails if the result is well below the cross-validation (micro F1 0.714).

The classifier can also stay on the computer that has it. Run `python -m src.classifier.server` there with `host = 0.0.0.0` in its `[classifier]` section, and set `host` to that computer's address here. `start.py` then uses it instead of starting its own. The connection is not encrypted or authenticated, so do this only on a network you trust.

### Generator checkpoint

`models/flan-t5-petitions/` holds flan-t5-base fine-tuned on this project's pairs. Copy the folder from a computer that has it, or make it from the suggestions in `dataset/recommendations/targets.jsonl`:

```bash
python -m scripts.build_generator_pairs
python -m scripts.train_generator --benchmark    # times a few steps and estimates the full run
python -m scripts.train_generator
python -m scripts.evaluate_generator --show 20
```

`train_generator` continues from the last finished epoch if interrupted. See [src/output_generator/README.md](src/output_generator/README.md) for the data, the results and their limits.

### Moving to an Intel Mac mini

1. Clone the repository there, and copy `models/` across, for example `rsync -av models/ mini:pbl2-petitions/models/`. Weights are the same on every platform, and nothing needs converting.
2. Install Python 3.11 and `requirements-intel-mac.txt`. PyTorch has no Intel Mac build after 2.2.2, so this file pins an older PyTorch and Transformers. It is for inference only.
3. Use `model.safetensors` for the classifier. With a `.pt` file, run `python -m scripts.check_classifier` on the first computer to confirm it loads.
4. Install Ollama, run `ollama pull nomic-embed-text`, then `python start.py`. `device = auto` picks the CPU.

Copy `src/.evaluation/embeddings/` too to skip the first embedding of the open petitions. If advice takes longer than `[timeouts]` in `app.config` allows, raise `ab` and `c`.

## Protocol

All modules speak the same wire format, implemented in [src/protocol.py](src/protocol.py): a 4-byte big-endian length followed by a UTF-8 JSON object (at most 1 MiB), with one request and one reply per connection. A reply is either `{"id": …, "ok": true, "result": {…}}` or `{"id": …, "ok": false, "error": "…"}`.

The id of a draft is a SHA-256 hash of the draft plus a random nonce (64 hex characters). The website creates it, every hop carries it, and every reply echoes it.

| Hop | Request | Result |
|---|---|---|
| Website → scheduler | `{"id", "title", "summary", "details"}` | `{"text", "violations", "suggestions", "petitions", "duplicates"}`: the output generator's result plus the duplication checker's result unchanged. The website shows the top 5 in `duplicates`, then the rules the draft may break with a suggestion for each. |
| Scheduler → duplication checker | `{"id", "title", "summary", "details"}` | `{"threshold", "candidates": [{"petition_id", "action", "signatures", "score", "cosine", "decision", "explanation"}]}` |
| Scheduler → classifier | `{"id", "text"}` (title, summary and details joined) | `{"scores", "labels"}` |
| Scheduler → output generator | `{"id", "draft", "classifier", "duplication_checker"}` (the draft's three texts and the two results above) | `{"text", "violations", "suggestions", "petitions"}`. Each suggestion has a `source`: `model` (written for this draft) or `template` (fixed wording). |

The classifier's labels are defined in [src/classifier/labels.py](src/classifier/labels.py); a label in the result means the petition may break that rule.

Titles are limited to 80 characters, summaries to 300 and details to 500.

## Dependencies

Requires:

- Python >= 3.11
- PyTorch and Transformers (the classifier and the output generator)
- Ollama >= v0.40.21, with the `nomic-embed-text` model (`ollama pull nomic-embed-text`), used by the duplication checker and the website

`requirements.txt` pins the tested versions for Apple silicon, Linux and Windows. `requirements-intel-mac.txt` is for Intel Macs, `requirements-rocm.txt` for AMD GPUs. Test tools (pytest) are in `requirements-dev.txt`.

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -v
```

Run these from the repository root with Python 3.11 or newer. `tests/conftest.py` points the tests at `tests/test.config`, which uses its own ports, so the system can keep running while you test.

`tests/test_generator_model.py` is skipped when `models/flan-t5-petitions/` is missing. `tests/test_model.py`, `test_server.py` and `test_labels.py` test the classifier service on the stand-in in `model/`, which `python -m scripts.make_mock_model` creates. `tests/test_live_petitions.py` needs an internet connection.

To send real petitions through every service at once, run `python -m scripts.run_end_to_end`. If the classifier checkpoint is not installed, this script alone uses a stand-in that repeats the annotators' labels, and says so.
