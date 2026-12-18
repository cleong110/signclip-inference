"""SignCLIP's two towers, rebuilt on plain ``transformers.BertModel``.

Upstream (``examples/MMPT/mmpt`` in J22Melody/fairseq) wraps BERT in fairseq's
``MMFusionSeparate`` with a custom ``MMBertEmbeddings``. For inference that custom code
reduces to ``BertModel`` fed with ``inputs_embeds``: the pose sequence is

    [CLS] frame_1 ... frame_T <pad> ... <pad> [SEP]      (always max_pose_frames slots)

with absolute positions 0..L-1, token type 0 and padding masked. Embeddings are the mean
of the last hidden states over the frames and the final [SEP] ([CLS] excluded). The text
tower is a standard BERT over ``[CLS] tokens [SEP]``, pooled the same way.
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import BertConfig, BertModel
from transformers.activations import ACT2FN

from .config import SignCLIPConfig

__all__ = ["PoseEncoder", "Projection", "SignCLIPModel", "TextEncoder", "masked_mean"]

# Rows of the pose tower's 2-token vocabulary (see SignCLIPConfig.pose_bert).
POSE_CLS_INDEX = 0
POSE_SEP_INDEX = 1


def masked_mean(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of ``hidden`` (B, L, H) over positions where ``mask`` (B, L) is true."""
    weights = mask.to(hidden.dtype)
    weights = weights / weights.sum(dim=1, keepdim=True)
    return torch.einsum("blh,bl->bh", hidden, weights)


class VideoTokenMLP(nn.Module):
    """Per-frame projection from pose features to BERT's hidden size (upstream ``VideoTokenMLP``)."""

    def __init__(self, input_dim: int, hidden_size: int, hidden_act: str) -> None:
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size)  # name matches the checkpoint
        self.activation = ACT2FN[hidden_act]
        self.linear2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden: torch.Tensor = self.linear2(self.LayerNorm(self.activation(self.linear1(features))))
        return hidden


class Projection(nn.Module):
    """Optional post-pooling projection (upstream ``Multimodal_Projection``)."""

    def __init__(self, hidden_size: int, *, l2_norm: bool) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size, bias=False)
        self.l2_norm = l2_norm

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        out = self.linear(pooled)
        return nn.functional.normalize(out, p=2, dim=-1) if self.l2_norm else out


class PoseEncoder(nn.Module):
    def __init__(self, bert_config: BertConfig, input_dim: int, max_frames: int) -> None:
        super().__init__()
        if max_frames + 2 > bert_config.max_position_embeddings:
            raise ValueError(
                f"max_frames={max_frames} needs {max_frames + 2} positions, "
                f"but the pose BERT has {bert_config.max_position_embeddings}."
            )
        self.max_frames = max_frames
        self.videomlp = VideoTokenMLP(input_dim, bert_config.hidden_size, bert_config.hidden_act)
        self.bert = BertModel(bert_config, add_pooling_layer=False)

    def forward(self, features: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        """Embed ``features`` (B, T, D) where ``frame_mask`` (B, T) marks real frames.

        ``T`` may be anything up to ``max_frames``. Upstream always pads the sequence to
        ``max_frames`` slots, so [SEP] sits at position ``max_frames + 1``. Padding is
        masked out of attention and pooling, so it changes nothing but the cost: here the
        sequence is only as long as the batch's longest pose, and [SEP] gets its upstream
        position through ``position_ids``. Results match full padding to float precision,
        and short windows embed many times faster.
        """
        batch, frames, _ = features.shape
        if frames > self.max_frames:
            raise ValueError(f"Got {frames} frames; this model accepts at most {self.max_frames}.")
        frame_mask = frame_mask.to(torch.bool)

        tokens = self.videomlp(features)
        special = self.bert.embeddings.word_embeddings.weight
        cls = special[POSE_CLS_INDEX].expand(batch, 1, -1)
        sep = special[POSE_SEP_INDEX].expand(batch, 1, -1)
        inputs = torch.cat([cls, tokens, sep], dim=1)

        positions = torch.cat(
            [
                torch.arange(frames + 1, device=inputs.device),
                torch.tensor([self.max_frames + 1], device=inputs.device),
            ]
        ).expand(batch, -1)
        ones = frame_mask.new_ones((batch, 1))
        attention_mask = torch.cat([ones, frame_mask, ones], dim=1)
        token_type_ids = torch.zeros(attention_mask.shape, dtype=torch.long, device=inputs.device)
        hidden = self.bert(
            inputs_embeds=inputs,
            attention_mask=attention_mask.long(),
            token_type_ids=token_type_ids,
            position_ids=positions,
        ).last_hidden_state

        pool_mask = torch.cat([~ones, frame_mask, ones], dim=1)  # [CLS] excluded, [SEP] included
        return masked_mean(hidden, pool_mask)


class TextEncoder(nn.Module):
    def __init__(self, bert_config: BertConfig) -> None:
        super().__init__()
        self.bert = BertModel(bert_config, add_pooling_layer=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Embed ``[CLS] tokens [SEP] <pad>...`` sequences."""
        attention_mask = attention_mask.to(torch.bool)
        hidden = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask.long(),
            token_type_ids=torch.zeros_like(input_ids),
        ).last_hidden_state
        pool_mask = attention_mask.clone()
        pool_mask[:, 0] = False  # [CLS] excluded, tokens and [SEP] included
        return masked_mean(hidden, pool_mask)


class SignCLIPModel(nn.Module):
    """Both towers plus optional projections. Pure ``torch.nn.Module``; see ``signclip.SignCLIP`` for the API."""

    def __init__(self, config: SignCLIPConfig) -> None:
        super().__init__()
        self.config = config
        self.pose_encoder = PoseEncoder(config.pose_bert_config(), config.pose_input_dim, config.max_pose_frames)
        self.text_encoder = TextEncoder(config.text_bert_config())
        self.pose_projection: Projection | None = None
        self.text_projection: Projection | None = None
        if config.projection is not None:
            l2_norm = config.projection == "l2_norm"
            self.pose_projection = Projection(config.embedding_dim, l2_norm=l2_norm)
            self.text_projection = Projection(config.embedding_dim, l2_norm=l2_norm)

    def encode_pose(self, features: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        pooled: torch.Tensor = self.pose_encoder(features, frame_mask)
        if self.pose_projection is not None:
            pooled = self.pose_projection(pooled)
        return pooled

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pooled: torch.Tensor = self.text_encoder(input_ids, attention_mask)
        if self.text_projection is not None:
            pooled = self.text_projection(pooled)
        return pooled
