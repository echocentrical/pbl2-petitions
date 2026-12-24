"""Fine-tune google/flan-t5-base on the pairs from scripts/build_generator_pairs.py.

    python -m scripts.train_generator              (continues an interrupted run)
    python -m scripts.train_generator --benchmark  (times 20 steps and estimates the full run)

Full fine-tuning in 32-bit (T5 overflows in 16-bit), in small batches with gradient accumulation so it fits in 16 GB
of unified memory. After every epoch the validation loss is measured, the best model so far is saved to the
[output_generator] model_dir, and the training state is saved next to it, so a stopped run resumes at the last
finished epoch.
"""
import argparse
import json
import os
import random
import time

import torch
from torch.nn.utils import clip_grad_norm_
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup
import transformers

from src.device import pick_device
from src.output_generator import config
from src.output_generator.suggestions import prompt_for
from src.settings import PROJECT_ROOT

PAIRS = PROJECT_ROOT / "dataset/recommendations/pairs.jsonl"


def load_pairs(split):
    """Pairs of one split, their input rebuilt so it always matches the service's prompt."""
    rows = [json.loads(line) for line in PAIRS.open(encoding="utf-8")]
    return [{**row, "input": prompt_for(row["label"], row["draft"], row["similar"])}
            for row in rows if row["split"] == split]


def batches(rows, size, rng=None):
    """Batches of similar length, so little is spent on padding; in random order when rng is given."""
    order = sorted(rows, key=lambda r: len(r["input"]) + (rng.random() * 200 if rng else 0))
    grouped = [order[i:i + size] for i in range(0, len(order), size)]
    if rng:
        rng.shuffle(grouped)
    return grouped


class Trainer:
    def __init__(self, args):
        self.args, self.device = args, pick_device(args.device)
        self.tokenizer = AutoTokenizer.from_pretrained(args.base)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(args.base, dtype=torch.float32).to(self.device)
        # flan-t5's output layer is not its input embedding, though its config says so. Older transformers versions
        # (requirements-intel-mac.txt) believe the config and would overwrite the trained output layer on loading.
        self.model.config.tie_word_embeddings = False
        self.train_rows, self.val_rows = load_pairs("train"), load_pairs("validation")
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=args.lr, weight_decay=0.01)
        steps = -(-len(self.train_rows) // (args.batch_size * args.accumulate)) * args.epochs
        self.scheduler = get_linear_schedule_with_warmup(self.optimizer, steps // 20, steps)
        self.state = {"epoch": 0, "best": None, "best_epoch": 0, "history": []}

    def loss(self, rows):
        # Lengths are rounded up: Metal keeps memory for every new shape, and with many shapes it runs out.
        inputs = self.tokenizer([r["input"] for r in rows], return_tensors="pt", padding=True, truncation=True,
                                max_length=config.MAX_INPUT_LENGTH, pad_to_multiple_of=64)
        labels = self.tokenizer(text_target=[r["target"] for r in rows], return_tensors="pt", padding=True,
                                truncation=True, max_length=config.MAX_NEW_TOKENS, pad_to_multiple_of=32)["input_ids"]
        labels[labels == self.tokenizer.pad_token_id] = -100
        return self.model(**inputs.to(self.device), labels=labels.to(self.device)).loss

    def step(self, group):
        """One optimizer step over a group of batches (gradient accumulation)."""
        total = 0.0
        for rows in group:
            loss = self.loss(rows) / len(group)
            loss.backward()
            total += loss.item()
        clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        if self.device.type == "mps":
            torch.mps.empty_cache()
        return total

    def memory(self):
        return torch.mps.driver_allocated_memory() / 2**30 if self.device.type == "mps" else float("nan")

    def groups(self, epoch):
        grouped = batches(self.train_rows, self.args.batch_size, random.Random(self.args.seed + epoch))
        return [grouped[i:i + self.args.accumulate] for i in range(0, len(grouped), self.args.accumulate)]

    @torch.inference_mode()
    def validate(self):
        self.model.eval()
        losses = [(self.loss(rows).item(), len(rows)) for rows in batches(self.val_rows, self.args.batch_size)]
        return sum(loss * n for loss, n in losses) / sum(n for _, n in losses)

    # ── saving and resuming ──

    @property
    def checkpoint(self):
        return config.MODEL_DIR / "training-state.pt"

    def save_tokenizer(self):
        self.tokenizer.save_pretrained(config.MODEL_DIR)
        # transformers 5 writes this list under a name that transformers 4 (Intel Macs) reads as something else;
        # both read the older name.
        path = config.MODEL_DIR / "tokenizer_config.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(saved.get("extra_special_tokens"), list):
            saved["additional_special_tokens"] = saved.pop("extra_special_tokens")
        path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")

    def save_state(self):
        partial = self.checkpoint.with_suffix(".partial")
        torch.save({"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(), "state": self.state,
                    "torch_rng": torch.get_rng_state(), "args": vars(self.args)}, partial)
        os.replace(partial, self.checkpoint)  # an interrupted save never destroys the last good one

    def resume(self):
        if not self.checkpoint.exists():
            return
        saved = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        if saved["args"] != vars(self.args):
            raise SystemExit(f"{self.checkpoint} is from a run with other settings: {saved['args']}. Delete it to start over.")
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.scheduler.load_state_dict(saved["scheduler"])
        self.state = saved["state"]
        torch.set_rng_state(saved["torch_rng"])
        print(f"resumed after epoch {self.state['epoch']}", flush=True)

    def benchmark(self, steps=20):
        self.model.train()
        groups = self.groups(0)[:steps + 2]
        for group in groups[:2]:  # the first steps compile the Metal kernels
            self.step(group)
        started = time.time()
        for group in groups[2:]:
            self.step(group)
        each = (time.time() - started) / len(groups[2:])
        per_epoch = each * len(self.groups(0))
        print(f"{each:.2f}s per step of {self.args.batch_size * self.args.accumulate} pairs on {self.device}, "
              f"{per_epoch / 60:.1f} min per epoch, at most {per_epoch * self.args.epochs / 60:.0f} min in all, "
              f"{self.memory():.1f} GB of GPU memory")

    def run(self):
        config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        self.resume()
        print(f"{len(self.train_rows)} training and {len(self.val_rows)} validation pairs on {self.device}", flush=True)
        while self.state["epoch"] < self.args.epochs:
            if self.state["epoch"] - self.state["best_epoch"] >= self.args.patience:
                print("validation loss stopped improving")
                break
            started, losses = time.time(), []
            self.model.train()
            for group in self.groups(self.state["epoch"]):
                losses.append(self.step(group))
            validation = self.validate()
            self.state["epoch"] += 1
            seconds = time.time() - started
            self.state["history"].append({"epoch": self.state["epoch"], "train_loss": sum(losses) / len(losses),
                                          "validation_loss": validation, "seconds": round(seconds)})
            best = self.state["best"] is None or validation < self.state["best"]
            if best:
                self.state.update(best=validation, best_epoch=self.state["epoch"])
                self.model.save_pretrained(config.MODEL_DIR)
                self.save_tokenizer()
            self.save_state()
            print(f"epoch {self.state['epoch']}: train {sum(losses) / len(losses):.4f}, validation {validation:.4f}"
                  f"{' (best, saved)' if best else ''}, {seconds:.0f}s, "
                  f"up to {(self.args.epochs - self.state['epoch']) * seconds / 60:.0f} min left, "
                  f"{self.memory():.1f} GB of GPU memory", flush=True)
        report = {"base": self.args.base, "args": vars(self.args), "device": str(self.device),
                  "train": len(self.train_rows), "validation": len(self.val_rows),
                  "best_epoch": self.state["best_epoch"], "best_validation_loss": self.state["best"],
                  "history": self.state["history"],
                  "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
        (config.MODEL_DIR / "training_report.json").write_text(json.dumps(report, indent=2) + "\n")
        self.checkpoint.unlink(missing_ok=True)  # about 3 GB, and the best model is already saved
        print(f"best epoch {self.state['best_epoch']}, saved to {config.MODEL_DIR}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="google/flan-t5-base")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=2, help="stop after this many epochs without improvement")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=8, help="batches per optimizer step")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    benchmark = args.benchmark
    del args.benchmark  # not a training setting
    torch.manual_seed(args.seed)
    trainer = Trainer(args)
    trainer.benchmark() if benchmark else trainer.run()


if __name__ == "__main__":
    main()
