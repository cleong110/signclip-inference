from __future__ import annotations

from pathlib import Path

import pytest
import torch
from pose_format import Pose
from transformers import BertConfig, BertTokenizerFast

from signclip import SignCLIP, SignCLIPConfig
from signclip.modeling import SignCLIPModel

DATA = Path(__file__).parent / "data"
HOUSE = DATA / "house.pose"

# A tiny word-piece vocabulary is enough to exercise tokenization offline.
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "<", ">", "en", "ase", "house", "police", "hello", "##s"]


def tiny_bert(**overrides: object) -> dict[str, object]:
    cfg = BertConfig(
        vocab_size=len(VOCAB),
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
    ).to_dict()
    cfg.pop("transformers_version", None)
    cfg.update(overrides)
    return cfg


@pytest.fixture
def tiny_config() -> SignCLIPConfig:
    return SignCLIPConfig(
        text_bert=tiny_bert(),
        pose_bert=tiny_bert(vocab_size=2),
        pose_input_dim=609,
        max_pose_frames=32,
        max_text_len=12,
        cls_token_id=VOCAB.index("[CLS]"),
        sep_token_id=VOCAB.index("[SEP]"),
        pad_token_id=VOCAB.index("[PAD]"),
    )


@pytest.fixture
def tiny_tokenizer(tmp_path: Path) -> BertTokenizerFast:
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(VOCAB) + "\n", encoding="utf-8")
    return BertTokenizerFast(vocab_file=str(vocab), do_lower_case=False)


@pytest.fixture
def tiny_model(tiny_config: SignCLIPConfig, tiny_tokenizer: BertTokenizerFast) -> SignCLIP:
    torch.manual_seed(0)
    return SignCLIP(SignCLIPModel(tiny_config), tiny_tokenizer, device="cpu")


@pytest.fixture
def house() -> Pose:
    return Pose.read(HOUSE.read_bytes())
