"""Convert an upstream fairseq ``checkpoint_best.pt`` to ``config.json`` + ``model.safetensors``.

The fairseq checkpoint (2.6 GB) holds the model, the optimizer state and training
metadata. Only the model weights are kept. The checkpoint is read with
``torch.load(weights_only=True)``, allowing only ``argparse.Namespace`` besides tensors,
so converting does not execute code from the pickle and does not need fairseq.

The architecture is read from the weight shapes. The training YAML is not needed, but
``max_pose_frames``, ``max_text_len`` and ``projection`` cannot be recovered from the
weights: their defaults match the released SignCLIP configs (``max_video_len: 256``,
``max_len: 64``, no ``multimodal_projection``).
"""

from __future__ import annotations

import argparse
import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, BertConfig

from .config import WEIGHTS_NAME, Projection, SignCLIPConfig
from .modeling import POSE_CLS_INDEX, POSE_SEP_INDEX, SignCLIPModel

__all__ = ["convert_checkpoint", "convert_state_dict", "load_fairseq_state_dict"]

_PREFIX = "mmmodel."
_IGNORED = re.compile(r"(\.position_ids$|\.pooler\.)")


def load_fairseq_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """Load only the model weights of a fairseq MMPT checkpoint, without running pickled code."""
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(checkpoint, Mapping) or "model" not in checkpoint:
        raise ValueError(f"{path} does not look like a fairseq checkpoint (no 'model' entry).")
    return dict(checkpoint["model"])


def _count_layers(state: Mapping[str, torch.Tensor], prefix: str) -> int:
    pattern = re.compile(re.escape(prefix) + r"encoder\.layer\.(\d+)\.")
    layers = {int(m.group(1)) for key in state if (m := pattern.match(key))}
    if not layers or layers != set(range(len(layers))):
        raise ValueError(f"Could not find contiguous encoder layers under {prefix!r}.")
    return len(layers)


def convert_state_dict(
    state: Mapping[str, torch.Tensor],
    base_config: BertConfig,
    *,
    cls_token_id: int,
    sep_token_id: int,
    pad_token_id: int,
    max_pose_frames: int = 256,
    max_text_len: int = 64,
    projection: Projection | None = None,
    source: dict[str, Any] | None = None,
) -> tuple[SignCLIPConfig, dict[str, torch.Tensor]]:
    """Map upstream ``mmmodel.*`` weights to this package's layout.

    Args:
        state: the checkpoint's ``model`` state dict.
        base_config: config of the BERT both towers started from (``bert-base-cased``).
        cls_token_id, sep_token_id, pad_token_id: that BERT tokenizer's special tokens.
            The [CLS] and [SEP] rows are the only word embeddings the pose tower uses.
    """
    state = {k.removeprefix(_PREFIX): v for k, v in state.items()}
    has_projection = any(k.startswith(("video_projection.", "text_projection.")) for k in state)
    if has_projection and projection is None:
        raise ValueError("The checkpoint has projection layers: pass projection='linear' or 'l2_norm'.")
    if projection is not None and not has_projection:
        raise ValueError(f"projection={projection!r} given, but the checkpoint has no projection layers.")

    base = base_config.to_dict()
    for key in ("transformers_version", "architectures", "_name_or_path", "torch_dtype", "dtype"):
        base.pop(key, None)

    linear1 = state["video_encoder.videomlp.linear1.weight"]
    pose_bert = {
        **base,
        "num_hidden_layers": _count_layers(state, "video_encoder.bert."),
        "vocab_size": 2,
    }
    text_bert = {**base, "num_hidden_layers": _count_layers(state, "text_encoder.")}
    config = SignCLIPConfig(
        text_bert=text_bert,
        pose_bert=pose_bert,
        pose_input_dim=int(linear1.shape[1]),
        max_pose_frames=max_pose_frames,
        max_text_len=max_text_len,
        projection=projection,
        cls_token_id=cls_token_id,
        sep_token_id=sep_token_id,
        pad_token_id=pad_token_id,
        source=source or {},
    )

    converted: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        if _IGNORED.search(key):
            continue
        if key.startswith("video_encoder.videomlp."):
            new = "pose_encoder." + key.removeprefix("video_encoder.")
        elif key.startswith("video_encoder.bert."):
            new = "pose_encoder." + key.removeprefix("video_encoder.")
            if new.endswith("embeddings.word_embeddings.weight"):
                rows = [0, 0]
                rows[POSE_CLS_INDEX], rows[POSE_SEP_INDEX] = cls_token_id, sep_token_id
                tensor = tensor[rows]
        elif key.startswith("text_encoder."):
            new = "text_encoder.bert." + key.removeprefix("text_encoder.")
        elif key.startswith("video_projection."):
            new = "pose_projection." + key.removeprefix("video_projection.")
        elif key.startswith("text_projection."):
            new = "text_projection." + key.removeprefix("text_projection.")
        else:
            raise ValueError(f"Unexpected weight {key!r} in checkpoint.")
        converted[new] = tensor.detach().to(torch.float32).contiguous().clone()

    # Fail loudly on any mismatch rather than silently leaving weights random.
    expected = SignCLIPModel(config).state_dict()
    missing = sorted(set(expected) - set(converted))
    unexpected = sorted(set(converted) - set(expected))
    if missing or unexpected:
        raise ValueError(f"Weight mismatch after conversion. Missing: {missing}. Unexpected: {unexpected}.")
    for key, tensor in converted.items():
        if tensor.shape != expected[key].shape:
            raise ValueError(f"Shape mismatch for {key}: {tuple(tensor.shape)} vs {tuple(expected[key].shape)}.")
    return config, converted


def _sha256(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def convert_checkpoint(
    checkpoint: str | Path,
    output_dir: str | Path,
    *,
    bert_name: str = "bert-base-cased",
    max_pose_frames: int = 256,
    max_text_len: int = 64,
    projection: Projection | None = None,
    extra_source: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``config.json``, ``model.safetensors`` and the tokenizer files to ``output_dir``.

    Downloads ``bert_name``'s config and tokenizer from the Hugging Face Hub (small files)
    so that the output directory works offline afterwards.
    """
    checkpoint = Path(checkpoint)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_config = BertConfig.from_pretrained(bert_name)
    tokenizer = AutoTokenizer.from_pretrained(bert_name)
    source = {
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": _sha256(checkpoint),
        "bert_name": bert_name,
        **(extra_source or {}),
    }
    config, weights = convert_state_dict(
        load_fairseq_state_dict(checkpoint),
        base_config,
        cls_token_id=tokenizer.cls_token_id,
        sep_token_id=tokenizer.sep_token_id,
        pad_token_id=tokenizer.pad_token_id,
        max_pose_frames=max_pose_frames,
        max_text_len=max_text_len,
        projection=projection,
        source=source,
    )
    save_file(weights, str(output_dir / WEIGHTS_NAME), metadata={"format": "pt"})
    config.save(output_dir)
    tokenizer.save_pretrained(output_dir)
    return output_dir
