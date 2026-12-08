"""Output generator (the last stage of the pipeline): turns the classifier's and the duplication checker's results into advice."""
import sys
from pathlib import Path

# protocol.py and settings.py sit in src/, next to this package; every service imports them by plain name.
_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
