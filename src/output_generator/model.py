import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.device import pick_device

from . import config


class Generator:
    """The fine-tuned flan-t5 model: prompts in, suggestion texts out."""

    def __init__(self):
        self.device = pick_device(config.DEVICE)
        self.tokenizer = AutoTokenizer.from_pretrained(config.MODEL_DIR)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(config.MODEL_DIR).to(self.device).eval()

    def generate(self, prompts: list[str]) -> list[str]:
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.MAX_INPUT_LENGTH,
        ).to(self.device)

        with torch.inference_mode():
            tokens = self.model.generate(
                **inputs,
                max_new_tokens=config.MAX_NEW_TOKENS,
                do_sample=False,  # the same draft gives the same advice
                num_beams=4,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        return self.tokenizer.batch_decode(tokens, skip_special_tokens=True)
