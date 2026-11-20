# fucking-petitions

Research tools for the UK Parliament petitions service, built on a local export of its petitions.

| Folder | What it holds |
| --- | --- |
| `dataset/` | The petition export, `petitions_2015.01.01-2026.10.31.json`. Kept local and not committed. |
| [duplication_checker/](duplication_checker/) | Module: finds open petitions that ask for the same thing as a draft, plus its historical evaluation. |
| [website/](website/) | Static prototype of the petition creation journey. Its similar-petition check is its own JavaScript, not a Python module. |

Each module folder has its own README, code and `tests/` folder. To add a module, create a new folder with an empty `__init__.py`, and a `tests/` folder with an empty `__init__.py`. Its tests will then run with the others.

Run every test from the repository root with Python 3.9 or later:

```sh
python3 -m unittest discover -v
```
