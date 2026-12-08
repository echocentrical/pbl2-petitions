from src import settings

_cfg = settings.section("output_generator")

HOST = _cfg.get("host")
PORT = _cfg.getint("port")
# false: write every suggestion from the built-in wording and never load a model
USE_MODEL = _cfg.getboolean("use_model", fallback=True)
MODEL_DIR = settings.PROJECT_ROOT / _cfg.get("model_dir", fallback="generator_model")
DEVICE = _cfg.get("device", fallback="auto")
MAX_INPUT_LENGTH = _cfg.getint("max_input_length", fallback=256)
MAX_NEW_TOKENS = _cfg.getint("max_new_tokens", fallback=80)
MAX_PETITIONS = _cfg.getint("max_petitions", fallback=3)
MAX_SUGGESTIONS = _cfg.getint("max_suggestions", fallback=5)
PETITION_URL = _cfg.get("petition_url", fallback="https://petition.parliament.uk/petitions/{id}")
