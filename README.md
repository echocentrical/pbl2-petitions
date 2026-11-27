# fucking-petitions

Research tools for the UK Parliament petitions service, built on a local export of its petitions.

| Folder | What it holds |
| --- | --- |
| `dataset/` | The petition export, `petitions_2015.01.01-2026.10.31.json`. Kept local and not committed. |
| [duplication_checker/](duplication_checker/) | Module: finds open petitions that ask for the same thing as a draft, plus its historical evaluation. |
| [orchestrator/](orchestrator/) | Module: sends a draft over TCP to the duplication checker and the separate criteria checker, hashes both outputs and asks the separate advice generator for advice. Defines the TCP protocol. |
| [website/](website/) | Prototype of the petition creation journey, served by `website/server.py`. Its similar-petition check uses title embeddings from a local Ollama model via `duplication_checker.checker.EmbeddingIndex`. |

Each module folder has its own README, code and `tests/` folder. To add a module, create a new folder with an empty `__init__.py`, and a `tests/` folder with an empty `__init__.py`. Its tests will then run with the others.

Run every test from the repository root with Python 3.9 or later:

```sh
python3 -m unittest discover -v
```
