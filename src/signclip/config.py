"""Model configuration, stored as ``config.json`` next to ``model.safetensors``."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from transformers import BertConfig

__all__ = ["CONFIG_NAME", "FORMAT_VERSION", "WEIGHTS_NAME", "SignCLIPConfig"]

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"
FORMAT_VERSION = 1

Projection = Literal["linear", "l2_norm"]


@dataclass(frozen=True)
class SignCLIPConfig:
    """Everything needed to rebuild a SignCLIP model without its training YAML.

    Attributes:
        text_bert: ``BertConfig`` dict of the text tower.
        pose_bert: ``BertConfig`` dict of the pose tower. Its ``vocab_size`` is 2:
            only the [CLS] and [SEP] embeddings of the original vocabulary are kept.
        pose_input_dim: features per frame (609 for reduced-face MediaPipe Holistic).
        max_pose_frames: longest pose sequence the model accepts. The pose tower always
            sees this many frame slots (padding is masked), because the trailing [SEP]
            token's position embedding depends on it.
        max_text_len: upstream ``max_len``; captions are cut to ``max_text_len - 3`` tokens.
        projection: optional linear projection after pooling, with or without L2 norm.
        source: free-form provenance (original checkpoint name, hash, config).
    """

    text_bert: dict[str, Any]
    pose_bert: dict[str, Any]
    pose_input_dim: int = 609
    max_pose_frames: int = 256
    max_text_len: int = 64
    projection: Projection | None = None
    cls_token_id: int = 101
    sep_token_id: int = 102
    pad_token_id: int = 0
    source: dict[str, Any] = field(default_factory=dict)
    format_version: int = FORMAT_VERSION

    @property
    def max_caption_tokens(self) -> int:
        return self.max_text_len - 3

    @property
    def embedding_dim(self) -> int:
        return int(self.text_bert["hidden_size"])

    def text_bert_config(self) -> BertConfig:
        return BertConfig(**self.text_bert)

    def pose_bert_config(self) -> BertConfig:
        return BertConfig(**self.pose_bert)

    def save(self, directory: str | Path) -> Path:
        path = Path(directory) / CONFIG_NAME
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, directory: str | Path) -> SignCLIPConfig:
        data = json.loads((Path(directory) / CONFIG_NAME).read_text(encoding="utf-8"))
        version = data.get("format_version")
        if version != FORMAT_VERSION:
            raise ValueError(f"Unsupported SignCLIP config format_version {version!r}; expected {FORMAT_VERSION}.")
        return cls(**data)
