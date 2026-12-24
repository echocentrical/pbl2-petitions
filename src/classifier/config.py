from src import settings

_cfg = settings.section("classifier")

HOST = _cfg.get("host")
PORT = _cfg.getint("port")
MODEL_DIR = settings.PROJECT_ROOT / _cfg.get("model_dir")
# deberta-cnn: DeBERTa-v3-base + CNN (deberta_cnn.py). sequence-classification: any Hugging Face classifier folder.
ARCHITECTURE = _cfg.get("architecture", fallback="sequence-classification")
if ARCHITECTURE not in ("deberta-cnn", "sequence-classification"):
    raise SystemExit(f"[classifier] architecture {ARCHITECTURE!r} is not deberta-cnn or sequence-classification")
DEVICE = _cfg.get("device", fallback="auto")
MAX_LENGTH = _cfg.getint("max_length", fallback=512)
THRESHOLD = _cfg.getfloat("threshold", fallback=0.5)
MAX_REQUEST_BYTES = _cfg.getint("max_request_bytes", fallback=1048576)