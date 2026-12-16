"""Lightweight, fairseq-free inference for SignCLIP (Jiang et al., EMNLP 2024)."""

from .api import LongPosePolicy, SignCLIP, format_prompt
from .config import SignCLIPConfig
from .preprocessing import UnsupportedPoseError, pose_to_features

__all__ = [
    "LongPosePolicy",
    "SignCLIP",
    "SignCLIPConfig",
    "UnsupportedPoseError",
    "format_prompt",
    "pose_to_features",
]
__version__ = "0.1.0"
