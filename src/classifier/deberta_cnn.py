"""DeBERTa-v3-base + CNN: the final classifier.

DeBERTa gives one vector per token. Convolutions of several widths run over them, each filter is pooled over
the text, and one linear layer turns the pooled values into a logit per rule. The sigmoid of each logit is that
rule's own probability, so a draft can break several rules or none.

load() reads a checkpoint folder trained elsewhere:

    config.json      the DeBERTa encoder's configuration (model_type deberta-v2)
    tokenizer.json   and tokenizer_config.json, from tokenizer.save_pretrained
    the weights      model.safetensors, or one .bin / .pt / .pth file holding the state dict
    cnn_head.json    optional: {"activation", "pooling", "padding", "labels"}

The number of convolutions, their widths and their filters are read from the weights. The weights cannot show the
activation, pooling or padding, so cnn_head.json gives them when they differ from HEAD_DEFAULTS. Every tensor must
find its place: a checkpoint with missing or left-over weights is refused, never loaded in part. After installing
a checkpoint, run scripts/check_classifier.py, which would show a wrong activation or pooling as a low score.
"""
import json
from pathlib import Path
import re

import torch
from torch import nn
from transformers import AutoConfig, AutoModel

from .labels import LABELS

HEAD_DEFAULTS = {"activation": "relu", "pooling": "max", "padding": 0, "labels": LABELS}
ACTIVATIONS = {"relu": nn.functional.relu, "gelu": nn.functional.gelu, "tanh": torch.tanh}
POOLINGS = {"max": ("max",), "mean": ("mean",), "max+mean": ("max", "mean")}
EMBEDDING = "embeddings.word_embeddings.weight"  # every DeBERTa state dict has it, after some prefix


class CheckpointError(RuntimeError):
    """The checkpoint is missing, or is not a DeBERTa + CNN model for the twelve rules."""


class DebertaCnn(nn.Module):
    def __init__(self, encoder_config, widths, filters, labels=len(LABELS), activation="relu", pooling="max", padding=0):
        super().__init__()
        self.encoder = AutoModel.from_config(encoder_config)
        self.convs = nn.ModuleList(nn.Conv1d(encoder_config.hidden_size, filters, width, padding=padding)
                                   for width in widths)
        self.activation, self.pools = ACTIVATIONS[activation], POOLINGS[pooling]
        self.classifier = nn.Linear(filters * len(widths) * len(self.pools), labels)
        self.shortest = max(widths) - 2 * (padding if isinstance(padding, int) else 0)

    def forward(self, input_ids, attention_mask, **_):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        hidden = (hidden * attention_mask.unsqueeze(-1)).transpose(1, 2)  # batch, hidden size, tokens
        if hidden.shape[2] < self.shortest:  # a text shorter than the widest filter
            hidden = nn.functional.pad(hidden, (0, self.shortest - hidden.shape[2]))
        features = [self.activation(conv(hidden)) for conv in self.convs]
        pooled = [f.amax(dim=2) if pool == "max" else f.mean(dim=2) for pool in self.pools for f in features]
        return self.classifier(torch.cat(pooled, dim=1))


def read_weights(folder: Path) -> dict:
    files = [p for p in sorted(folder.glob("*")) if p.suffix in {".safetensors", ".bin", ".pt", ".pth"}]
    if len(files) != 1:
        raise CheckpointError(f"{folder} must hold exactly one weights file, found {[p.name for p in files]}")
    if files[0].suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(files[0])
    state = torch.load(files[0], map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "state_dict", "model"):  # a training checkpoint wraps the state dict
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise CheckpointError(f"{files[0].name} does not hold a state dict")
    return state


def natural(name: str) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def rename(state: dict) -> tuple[dict, list[int], int]:
    """Give the weights this module's names, whatever the training script called them.

    Returns (weights, convolution widths, filters per width).
    """
    prefixes = [name[:-len(EMBEDDING)] for name in state if name.endswith(EMBEDDING)]
    if len(prefixes) != 1:
        raise CheckpointError("the weights hold no DeBERTa encoder")
    prefix = prefixes[0]
    renamed = {"encoder." + name[len(prefix):]: value for name, value in state.items() if name.startswith(prefix)}
    head = {name: value for name, value in state.items() if not name.startswith(prefix)}
    if not prefix:  # the encoder's weights have no prefix of their own: tell the head apart by name
        head = {name: value for name, value in state.items() if not name.startswith(("embeddings.", "encoder."))}
        renamed = {"encoder." + name: value for name, value in state.items() if name not in head}
    head = {name: value for name, value in head.items() if not name.endswith("position_ids")}

    convs = sorted((name[:-len(".weight")] for name, v in head.items() if name.endswith(".weight") and v.dim() == 3),
                   key=natural)
    linears = [name[:-len(".weight")] for name, v in head.items() if name.endswith(".weight") and v.dim() == 2]
    if not convs or len(linears) != 1:
        raise CheckpointError(f"expected convolutions and one linear layer after the encoder, found {sorted(head)}")
    shapes = [tuple(head[f"{name}.weight"].shape) for name in convs]
    if len({filters for filters, _, _ in shapes}) != 1:
        raise CheckpointError(f"the convolutions have different numbers of filters: {shapes}")
    for ours, theirs in [(f"convs.{i}", name) for i, name in enumerate(convs)] + [("classifier", linears[0])]:
        for part in ("weight", "bias"):
            if f"{theirs}.{part}" in head:
                renamed[f"{ours}.{part}"] = head.pop(f"{theirs}.{part}")
    if head:
        raise CheckpointError(f"weights this architecture has no place for: {sorted(head)}")
    return renamed, [width for _, _, width in shapes], shapes[0][0]


def load(folder) -> tuple[DebertaCnn, list[str]]:
    """Return (model, labels in the order of its outputs)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise CheckpointError(f"classifier checkpoint not found: {folder}")
    options = dict(HEAD_DEFAULTS)
    if (folder / "cnn_head.json").exists():
        options.update(json.loads((folder / "cnn_head.json").read_text(encoding="utf-8")))
    if unknown := set(options) - set(HEAD_DEFAULTS):
        raise CheckpointError(f"cnn_head.json: unknown settings {sorted(unknown)}")
    if options["activation"] not in ACTIVATIONS or options["pooling"] not in POOLINGS:
        raise CheckpointError(f"cnn_head.json: activation is one of {list(ACTIVATIONS)}, pooling one of {list(POOLINGS)}")
    labels = options.pop("labels")
    if sorted(labels) != sorted(LABELS):
        raise CheckpointError(f"the checkpoint's labels are not the twelve rules: {labels}")
    try:
        encoder_config = AutoConfig.from_pretrained(folder)
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"{folder} needs the encoder's config.json: {exc}") from exc
    if encoder_config.model_type != "deberta-v2":  # the model type of DeBERTa-v3 in transformers
        raise CheckpointError(f"{folder} holds a {encoder_config.model_type} model, not DeBERTa-v3")
    state, widths, filters = rename(read_weights(folder))
    model = DebertaCnn(encoder_config, widths, filters, len(labels), **options)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise CheckpointError(f"the weights do not fit DeBERTa + CNN (widths {widths}, {filters} filters, "
                              f"{options}): {exc}") from exc
    return model.float().eval(), labels
