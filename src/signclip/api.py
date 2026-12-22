"""High-level API: load a converted SignCLIP model and embed poses and text."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import torch
from pose_format import Pose
from safetensors.torch import load_file
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from .config import CONFIG_NAME, WEIGHTS_NAME, SignCLIPConfig
from .modeling import SignCLIPModel
from .preprocessing import pose_to_features

__all__ = ["LongPosePolicy", "SignCLIP", "WindowNormalization", "format_prompt"]

FloatArray = npt.NDArray[np.float32]
LongPosePolicy = Literal["error", "truncate"]
WindowNormalization = Literal["window", "video"]


def format_prompt(text: str, *, spoken: str = "en", signed: str = "ase") -> str:
    """Build SignCLIP's text prompt, e.g. ``<en> <ase> house``.

    ``spoken`` is the language of the text and ``signed`` the sign language, as language
    codes (ISO 639-3 for sign languages: ``ase`` ASL, ``gsg`` DGS, ``bfi`` BSL, ...).
    """
    return f"<{spoken}> <{signed}> {text}"


def _batches(n: int, size: int) -> Iterator[slice]:
    if size < 1:
        raise ValueError(f"batch_size must be positive, got {size}.")
    for start in range(0, n, size):
        yield slice(start, min(start + size, n))


def _resolve(model: str | Path, revision: str | None) -> Path:
    path = Path(model)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=str(model), revision=revision))


class SignCLIP:
    """A SignCLIP model ready for inference.

    Embeddings are float32 NumPy arrays of shape ``(n, 768)``. They are not L2-normalized:
    upstream scores pose/text pairs with a plain dot product, so the norms are kept.
    Use :meth:`normalize` for cosine similarity.

    Example:
        >>> model = SignCLIP.from_pretrained("path/to/signclip-asl")
        >>> poses = model.embed_poses([Pose.read(p.read_bytes()) for p in paths])
        >>> texts = model.embed_texts([format_prompt("house")])
        >>> scores = poses @ texts.T
    """

    def __init__(
        self,
        model: SignCLIPModel,
        tokenizer: PreTrainedTokenizerBase,
        *,
        device: torch.device | str = "cpu",
    ) -> None:
        self.config: SignCLIPConfig = model.config
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer

    @classmethod
    def from_pretrained(
        cls,
        model: str | Path,
        *,
        device: torch.device | str | None = None,
        revision: str | None = None,
    ) -> SignCLIP:
        """Load from a local directory or a Hugging Face Hub repo id.

        ``device`` defaults to CUDA when available, else CPU.
        """
        directory = _resolve(model, revision)
        for name in (CONFIG_NAME, WEIGHTS_NAME):
            if not (directory / name).is_file():
                raise FileNotFoundError(f"{directory} has no {name}; convert a checkpoint with `signclip convert`.")
        config = SignCLIPConfig.load(directory)
        net = SignCLIPModel(config)
        net.load_state_dict(load_file(str(directory / WEIGHTS_NAME)), strict=True)
        tokenizer = AutoTokenizer.from_pretrained(str(directory))
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return cls(net, tokenizer, device=device)

    @property
    def max_frames(self) -> int:
        return self.config.max_pose_frames

    # ------------------------------------------------------------------ poses

    def embed_poses(
        self,
        poses: Sequence[Pose],
        *,
        batch_size: int = 32,
        long_poses: LongPosePolicy = "error",
    ) -> FloatArray:
        """Embed MediaPipe Holistic poses, one vector per pose.

        Args:
            long_poses: what to do with poses longer than :attr:`max_frames`:
                ``"error"`` (default) or ``"truncate"`` to keep the first frames.
                For long videos, use :meth:`embed_windows` instead.
        """
        return self.embed_features([pose_to_features(p) for p in poses], batch_size=batch_size, long_poses=long_poses)

    def embed_features(
        self,
        features: Sequence[npt.ArrayLike],
        *,
        batch_size: int = 32,
        long_poses: LongPosePolicy = "error",
    ) -> FloatArray:
        """Embed already preprocessed ``(frames, features)`` arrays (see :func:`pose_to_features`)."""
        arrays = [np.asarray(f, dtype=np.float32) for f in features]
        for i, arr in enumerate(arrays):
            if arr.ndim != 2 or arr.shape[1] != self.config.pose_input_dim:
                raise ValueError(
                    f"features[{i}] has shape {arr.shape}; expected (frames, {self.config.pose_input_dim})."
                )
            if arr.shape[0] == 0:
                raise ValueError(f"features[{i}] has no frames.")
            if arr.shape[0] > self.max_frames:
                if long_poses == "error":
                    raise ValueError(
                        f"features[{i}] has {arr.shape[0]} frames; the model accepts at most {self.max_frames}. "
                        "Pass long_poses='truncate' or use embed_windows()."
                    )
                arrays[i] = arr[: self.max_frames]

        out = np.empty((len(arrays), self.config.embedding_dim), dtype=np.float32)
        for batch in _batches(len(arrays), batch_size):
            chunk = arrays[batch]
            longest = max(a.shape[0] for a in chunk)
            feats = np.zeros((len(chunk), longest, self.config.pose_input_dim), dtype=np.float32)
            mask = np.zeros((len(chunk), longest), dtype=bool)
            for j, a in enumerate(chunk):
                feats[j, : a.shape[0]] = a
                mask[j, : a.shape[0]] = True
            with torch.inference_mode():
                emb = self.model.encode_pose(
                    torch.from_numpy(feats).to(self.device), torch.from_numpy(mask).to(self.device)
                )
            out[batch] = emb.float().cpu().numpy()
        return out

    def embed_windows(
        self,
        pose: Pose | npt.ArrayLike,
        *,
        window_frames: int,
        stride: int,
        normalization: WindowNormalization = "window",
        batch_size: int = 32,
    ) -> tuple[FloatArray, npt.NDArray[np.int64]]:
        """Embed sliding windows over one long pose.

        Windows start every ``stride`` frames, plus one final window ending on the last
        frame so the end of the video is always covered. A video shorter than one window
        gives a single window over the whole video.

        Args:
            pose: a MediaPipe Holistic pose, or features from :func:`pose_to_features`.
            normalization: for a ``Pose`` only. ``"window"`` (default) cuts each window
                out of the raw pose and preprocesses it on its own, so it is centered and
                scaled by its own shoulders, like every clip SignCLIP was trained on and
                like :meth:`embed_poses`. ``"video"`` preprocesses the whole video once
                and slices the features: faster, but each window then depends on the
                signer's average position over the entire video. Precomputed features are
                sliced as given.

        Returns:
            ``(embeddings, spans)``: ``embeddings`` is ``(n_windows, 768)`` and ``spans`` is
            ``(n_windows, 2)`` with each window's ``[start, end)`` frame indices.
        """
        if not 0 < window_frames <= self.max_frames:
            raise ValueError(f"window_frames must be in 1..{self.max_frames}, got {window_frames}.")
        if stride < 1:
            raise ValueError(f"stride must be positive, got {stride}.")
        if normalization not in ("window", "video"):
            raise ValueError(f"normalization must be 'window' or 'video', got {normalization!r}.")

        features: FloatArray | None = None
        if isinstance(pose, Pose):
            total = int(pose.body.data.shape[0])
            if normalization == "video":
                features = pose_to_features(pose)
        else:
            features = np.asarray(pose, dtype=np.float32)
            total = int(features.shape[0])
        if total == 0:
            raise ValueError("The pose has no frames.")

        starts = list(range(0, max(total - window_frames, 0) + 1, stride))
        if starts[-1] + window_frames < total:
            starts.append(total - window_frames)
        spans = np.array([(s, min(s + window_frames, total)) for s in starts], dtype=np.int64)

        if features is not None:
            windows = [features[s:e] for s, e in spans]
        else:
            assert isinstance(pose, Pose)
            windows = [pose_to_features(Pose(pose.header, pose.body[s:e])) for s, e in spans]
        return self.embed_features(windows, batch_size=batch_size), spans

    # ------------------------------------------------------------------- text

    def embed_texts(self, texts: Sequence[str], *, batch_size: int = 64) -> FloatArray:
        """Embed text prompts. Use :func:`format_prompt` to add the language tags the model expects.

        Captions longer than ``max_text_len - 3`` (61) word pieces are cut, as upstream.
        """
        if isinstance(texts, str):
            raise TypeError("embed_texts takes a sequence of strings; wrap a single string in a list.")
        cfg = self.config
        out = np.empty((len(texts), cfg.embedding_dim), dtype=np.float32)
        for batch in _batches(len(texts), batch_size):
            pieces = [
                self.tokenizer(t, add_special_tokens=False)["input_ids"][: cfg.max_caption_tokens] for t in texts[batch]
            ]
            longest = max(len(p) for p in pieces) + 2
            ids = np.full((len(pieces), longest), cfg.pad_token_id, dtype=np.int64)
            mask = np.zeros((len(pieces), longest), dtype=bool)
            for j, p in enumerate(pieces):
                seq = [cfg.cls_token_id, *p, cfg.sep_token_id]
                ids[j, : len(seq)] = seq
                mask[j, : len(seq)] = True
            with torch.inference_mode():
                emb = self.model.encode_text(
                    torch.from_numpy(ids).to(self.device), torch.from_numpy(mask).to(self.device)
                )
            out[batch] = emb.float().cpu().numpy()
        return out

    # ---------------------------------------------------------------- helpers

    @staticmethod
    def normalize(embeddings: npt.ArrayLike) -> FloatArray:
        """L2-normalize rows, for cosine similarity."""
        arr = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        out: FloatArray = arr / np.maximum(norms, np.finfo(np.float32).tiny)
        return out
