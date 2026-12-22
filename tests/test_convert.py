from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch
from torch import nn
from transformers import BertConfig, BertModel

from signclip.convert import convert_state_dict, load_fairseq_state_dict
from signclip.modeling import SignCLIPModel

from .conftest import VOCAB, tiny_bert

CLS, SEP, PAD = VOCAB.index("[CLS]"), VOCAB.index("[SEP]"), VOCAB.index("[PAD]")


def upstream_state_dict(*, projection: bool = False) -> dict[str, torch.Tensor]:
    """Weights laid out like upstream MMFusionSeparate (keys prefixed with ``mmmodel.``)."""
    torch.manual_seed(0)
    config = BertConfig(**tiny_bert())
    video = nn.Module()
    video.videomlp = nn.Module()
    video.videomlp.linear1 = nn.Linear(609, 16)
    video.videomlp.LayerNorm = nn.LayerNorm(16)
    video.videomlp.linear2 = nn.Linear(16, 16)
    video.bert = BertModel(config)  # with pooler, full vocabulary
    root = nn.Module()
    root.video_encoder = video
    root.text_encoder = BertModel(config)
    if projection:
        root.video_projection = nn.Module()
        root.video_projection.linear = nn.Linear(16, 16, bias=False)
        root.text_projection = nn.Module()
        root.text_projection.linear = nn.Linear(16, 16, bias=False)
    state = {f"mmmodel.{k}": v for k, v in root.state_dict().items()}
    # Older transformers versions saved this buffer; upstream checkpoints have it.
    state["mmmodel.text_encoder.embeddings.position_ids"] = torch.arange(64)[None]
    return state


def convert(state: dict[str, torch.Tensor], **kwargs: object):  # type: ignore[no-untyped-def]
    return convert_state_dict(
        state,
        BertConfig(**tiny_bert()),
        cls_token_id=CLS,
        sep_token_id=SEP,
        pad_token_id=PAD,
        max_pose_frames=32,
        max_text_len=12,
        **kwargs,  # type: ignore[arg-type]
    )


def test_round_trip_loads_strictly() -> None:
    state = upstream_state_dict()
    config, weights = convert(state)
    model = SignCLIPModel(config)
    model.load_state_dict(weights, strict=True)

    assert config.pose_bert["vocab_size"] == 2
    assert config.pose_bert["num_hidden_layers"] == 2
    assert config.pose_input_dim == 609
    special = weights["pose_encoder.bert.embeddings.word_embeddings.weight"]
    full = state["mmmodel.video_encoder.bert.embeddings.word_embeddings.weight"]
    torch.testing.assert_close(special, full[[CLS, SEP]])
    torch.testing.assert_close(
        weights["text_encoder.bert.encoder.layer.1.output.dense.weight"],
        state["mmmodel.text_encoder.encoder.layer.1.output.dense.weight"],
    )


def test_projection_must_be_declared() -> None:
    state = upstream_state_dict(projection=True)
    with pytest.raises(ValueError, match="projection"):
        convert(state)
    config, weights = convert(state, projection="l2_norm")
    SignCLIPModel(config).load_state_dict(weights, strict=True)
    with pytest.raises(ValueError, match="no projection"):
        convert(upstream_state_dict(), projection="linear")


def test_unknown_weights_are_rejected() -> None:
    state = upstream_state_dict()
    state["mmmodel.something_new.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="something_new"):
        convert(state)


def test_load_fairseq_checkpoint_safely(tmp_path: Path) -> None:
    state = upstream_state_dict()
    path = tmp_path / "checkpoint_best.pt"
    torch.save(
        {
            "args": None,
            "cfg": {"model": argparse.Namespace(arch="mmarch")},
            "model": state,
            "last_optimizer_state": {"state": {}},
        },
        path,
    )
    loaded = load_fairseq_state_dict(path)
    assert loaded.keys() == state.keys()


def test_load_rejects_non_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "x.pt"
    torch.save({"weights": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match="fairseq checkpoint"):
        load_fairseq_state_dict(path)
