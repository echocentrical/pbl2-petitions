"""Save a stand-in for the fine-tuned suggestion model to the [output_generator] model_dir.

    python -m scripts.make_mock_generator [--base google/flan-t5-base]

The stand-in is the plain flan-t5 model, not fine-tuned, so most of its text will not pass the
gentleness check and the built-in wording is used instead (the result says which, per suggestion,
in "source"). Put the fine-tuned model in the same folder, saved with save_pretrained, to replace it.
"""
import argparse

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.output_generator import config


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="google/flan-t5-base",
                        help="Hugging Face model to start from (use the base the real fine-tune will use).")
    args = parser.parse_args()

    AutoTokenizer.from_pretrained(args.base).save_pretrained(config.MODEL_DIR)
    AutoModelForSeq2SeqLM.from_pretrained(args.base).save_pretrained(config.MODEL_DIR)
    print("saved", args.base, "to", config.MODEL_DIR)


if __name__ == "__main__":
    main()
