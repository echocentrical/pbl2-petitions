"""Save a stand-in for the fine-tuned suggestion model to generator_model/. The application does not use it.

    python -m scripts.make_mock_generator [--base google/flan-t5-base]

The stand-in is the plain flan-t5 model, not fine-tuned, so most of its text will not pass the
gentleness check and the built-in wording is used instead (the result says which, per suggestion,
in "source"). To try it, set model_dir = generator_model in [output_generator] of app.config. The real model comes
from scripts/train_generator.py.
"""
import argparse

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.settings import PROJECT_ROOT

OUT = PROJECT_ROOT / "generator_model"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="google/flan-t5-base",
                        help="Hugging Face model to start from (use the base the real fine-tune will use).")
    args = parser.parse_args()

    AutoTokenizer.from_pretrained(args.base).save_pretrained(OUT)
    AutoModelForSeq2SeqLM.from_pretrained(args.base).save_pretrained(OUT)
    print("saved", args.base, "to", OUT)


if __name__ == "__main__":
    main()
