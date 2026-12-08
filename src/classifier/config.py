from src import settings

_cfg = settings.section("classifier")

HOST = _cfg.get("host")
PORT = _cfg.getint("port")
MODEL_DIR = settings.PROJECT_ROOT / _cfg.get("model_dir")
DEVICE = _cfg.get("device", fallback="auto")
MAX_LENGTH = _cfg.getint("max_length", fallback=512)
THRESHOLD = _cfg.getfloat("threshold", fallback=0.5)
MAX_REQUEST_BYTES = _cfg.getint("max_request_bytes", fallback=1048576)