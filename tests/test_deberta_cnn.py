"""The DeBERTa + CNN loader, on a tiny random model: no download and no trained checkpoint needed."""
import json

import pytest
import torch
from transformers import DebertaV2Config

from src.classifier import deberta_cnn
from src.classifier.labels import LABELS

TINY = {"vocab_size": 64, "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 32,
        "relative_attention": True, "position_biased_input": False, "pos_att_keys": ["p2c", "c2p"],
        "norm_rel_ebd": "layer_norm", "share_att_key": True, "position_buckets": 8}
IDS = torch.tensor([[1, 5, 6, 7, 8, 9, 2], [1, 5, 2, 0, 0, 0, 0]])
MASK = (IDS != 0).long()


@pytest.fixture
def checkpoint(tmp_path):
    """Save a random model under a training script's own names; returns (folder, model, state dict)."""
    torch.manual_seed(0)
    config = DebertaV2Config(**TINY)
    model = deberta_cnn.DebertaCnn(config, [2, 3, 4], 8).eval()
    config.save_pretrained(tmp_path)
    theirs = {name.replace("encoder.", "deberta.", 1).replace("convs.", "cnn.convs.").replace("classifier.", "head.out.")
              : value for name, value in model.state_dict().items()}
    torch.save({"model_state_dict": theirs, "epoch": 3}, tmp_path / "best.pt")
    return tmp_path, model, theirs


def test_loads_every_weight_whatever_the_names(checkpoint):
    folder, model, _ = checkpoint
    loaded, labels = deberta_cnn.load(folder)
    assert labels == LABELS
    with torch.inference_mode():
        assert torch.equal(loaded(IDS, MASK), model(IDS, MASK))
    assert loaded(IDS, MASK).shape == (2, 12)


def test_left_over_and_missing_weights_are_refused(checkpoint):
    folder, _, theirs = checkpoint
    torch.save({**theirs, "attention_pool.weight": torch.zeros(3)}, folder / "best.pt")
    with pytest.raises(deberta_cnn.CheckpointError, match="attention_pool"):
        deberta_cnn.load(folder)
    torch.save({k: v for k, v in theirs.items() if "word_embeddings" in k or "encoder" not in k}, folder / "best.pt")
    with pytest.raises(deberta_cnn.CheckpointError, match="do not fit"):
        deberta_cnn.load(folder)


def test_pooling_that_does_not_match_the_weights_is_refused(checkpoint):
    (checkpoint[0] / "cnn_head.json").write_text(json.dumps({"pooling": "max+mean"}))
    with pytest.raises(deberta_cnn.CheckpointError, match="do not fit"):
        deberta_cnn.load(checkpoint[0])


def test_the_label_order_comes_from_the_checkpoint_and_must_be_the_twelve_rules(checkpoint):
    head = checkpoint[0] / "cnn_head.json"
    head.write_text(json.dumps({"labels": LABELS[::-1]}))
    assert deberta_cnn.load(checkpoint[0])[1] == LABELS[::-1]
    head.write_text(json.dumps({"labels": LABELS[:-1]}))
    with pytest.raises(deberta_cnn.CheckpointError, match="twelve rules"):
        deberta_cnn.load(checkpoint[0])


def test_a_missing_checkpoint_and_another_model_type_are_refused(tmp_path):
    with pytest.raises(deberta_cnn.CheckpointError, match="not found"):
        deberta_cnn.load(tmp_path / "nothing")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "bert"}))
    with pytest.raises(deberta_cnn.CheckpointError, match="bert model"):
        deberta_cnn.load(tmp_path)
