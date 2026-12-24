"""Search long videos for a sign: a sliding-window index over poses, queried by embedding.

The index embeds every video in overlapping windows with :meth:`SignCLIP.embed_windows`,
each window normalized on its own as every training clip was (``normalization="window"``),
and keeps the window embeddings L2-normalized, plus their original lengths. A search scores
windows by cosine similarity by default, or by the plain dot product SignCLIP was trained
with (``scoring="dot"``). Use ``"dot"`` for text queries: one dimension of every SignCLIP
embedding is large and nearly constant, so text-to-pose cosine mostly ranks windows by their
length. For pose queries the two score about the same.

Neighbouring windows score alike, so :meth:`WindowIndex.search` keeps only the best window
within ``min_gap_sec`` of any better hit in the same video (non-maximum suppression) and
returns one hit per sign occurrence instead of a run of near-duplicates.

Example:
    >>> index = WindowIndex.build(model, {"video-a": pose_a, "video-b": pose_b})
    >>> query = model.embed_features([index_clip])[0]
    >>> hits = index.search(query, k=10)
    >>> text = model.embed_texts([format_prompt("house")])[0]
    >>> hits = index.search(text, k=10, scoring="dot")
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
from pose_format import Pose

from .api import SignCLIP, WindowNormalization
from .preprocessing import pose_to_features

__all__ = [
    "DEFAULT_STRIDE_SEC",
    "DEFAULT_WINDOW_SEC",
    "Hit",
    "Scoring",
    "Span",
    "WindowIndex",
    "centered_clip",
    "centered_pose_clip",
]

FloatArray = npt.NDArray[np.float32]
Scoring = Literal["cosine", "dot"]

DEFAULT_WINDOW_SEC = 0.65
"""Window length. SignCLIP was trained on isolated signs, mostly well under a second long."""
DEFAULT_STRIDE_SEC = 0.1


@dataclass(frozen=True)
class Span:
    """A time span in one video, in seconds."""

    video_id: str
    start_sec: float
    end_sec: float

    def overlaps(self, video_id: str, start_sec: float, end_sec: float) -> bool:
        return self.video_id == video_id and start_sec < self.end_sec and self.start_sec < end_sec


@dataclass(frozen=True)
class Hit:
    """One search result: a window, its score against the query, and its rank (0 = best)."""

    rank: int
    video_id: str
    start_sec: float
    end_sec: float
    score: float

    @property
    def midpoint_sec(self) -> float:
        return (self.start_sec + self.end_sec) / 2


def seconds_to_frames(seconds: float, fps: float) -> int:
    """Whole frames in ``seconds`` at ``fps``, at least 1."""
    return max(1, round(seconds * fps))


def centered_clip(features: npt.ArrayLike, fps: float, midpoint_sec: float, window_sec: float) -> FloatArray:
    """The ``window_sec`` of ``features`` centred on ``midpoint_sec``, shifted inside the video at its ends.

    Query clips cut this way have the same length as the index windows, which keeps query
    and index embeddings comparable.
    """
    arr = np.asarray(features, dtype=np.float32)
    start, end = _centered_frames(arr.shape[0], fps, midpoint_sec, window_sec)
    return arr[start:end]


def centered_pose_clip(pose: Pose, midpoint_sec: float, window_sec: float) -> FloatArray:
    """Like :func:`centered_clip`, but cut from a raw pose and normalized on its own.

    Use this for queries against an index built with ``normalization="window"``.
    """
    start, end = _centered_frames(int(pose.body.data.shape[0]), float(pose.body.fps), midpoint_sec, window_sec)
    return pose_to_features(Pose(pose.header, pose.body[start:end]))


def _centered_frames(total: int, fps: float, midpoint_sec: float, window_sec: float) -> tuple[int, int]:
    length = min(seconds_to_frames(window_sec, fps), total)
    start = round(midpoint_sec * fps) - length // 2
    start = min(max(start, 0), total - length)
    return start, start + length


@dataclass
class WindowIndex:
    """Normalized window embeddings of a set of videos, with each window's video and time span."""

    embeddings: FloatArray  # (n_windows, dim), L2-normalized
    video_ids: npt.NDArray[np.str_]  # (n_windows,)
    starts_sec: npt.NDArray[np.float64]  # (n_windows,)
    ends_sec: npt.NDArray[np.float64]  # (n_windows,)
    window_sec: float
    stride_sec: float
    norms: FloatArray | None = None  # (n_windows,), lengths before normalization; needed for scoring="dot"
    normalization: WindowNormalization = "video"  # how poses were normalized before embedding

    def __post_init__(self) -> None:
        n = self.embeddings.shape[0]
        if not (len(self.video_ids) == len(self.starts_sec) == len(self.ends_sec) == n):
            raise ValueError("embeddings, video_ids, starts_sec and ends_sec must have the same length.")
        if self.norms is not None and self.norms.shape != (n,):
            raise ValueError(f"norms must have shape ({n},), got {self.norms.shape}.")

    def __len__(self) -> int:
        return int(self.embeddings.shape[0])

    @classmethod
    def build(
        cls,
        model: SignCLIP,
        poses: Mapping[str, Pose] | Iterable[tuple[str, Pose]],
        *,
        window_sec: float = DEFAULT_WINDOW_SEC,
        stride_sec: float = DEFAULT_STRIDE_SEC,
        normalization: WindowNormalization = "window",
        batch_size: int = 64,
    ) -> WindowIndex:
        """Embed each video's pose in windows of ``window_sec``, starting every ``stride_sec``.

        Window and stride are converted to frames at each pose's own frame rate.
        ``normalization`` is as in :meth:`SignCLIP.embed_windows`. Cut query clips the same
        way: :func:`centered_pose_clip` for ``"window"``, :func:`centered_clip` for ``"video"``.
        """
        items = poses.items() if isinstance(poses, Mapping) else poses
        parts = [
            cls._embed(model, video_id, pose, float(pose.body.fps), window_sec, stride_sec, normalization, batch_size)
            for video_id, pose in items
        ]
        return cls.concatenate(parts)

    @classmethod
    def from_features(
        cls,
        model: SignCLIP,
        video_id: str,
        features: npt.ArrayLike,
        fps: float,
        *,
        window_sec: float = DEFAULT_WINDOW_SEC,
        stride_sec: float = DEFAULT_STRIDE_SEC,
        batch_size: int = 64,
    ) -> WindowIndex:
        """Index one video from preprocessed ``(frames, features)`` (see :func:`pose_to_features`).

        Windows are sliced from the features as given, which is ``normalization="video"``.
        """
        return cls._embed(
            model, video_id, np.asarray(features, dtype=np.float32), fps, window_sec, stride_sec, "video", batch_size
        )

    @classmethod
    def _embed(
        cls,
        model: SignCLIP,
        video_id: str,
        pose: Pose | FloatArray,
        fps: float,
        window_sec: float,
        stride_sec: float,
        normalization: WindowNormalization,
        batch_size: int,
    ) -> WindowIndex:
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}.")
        emb, spans = model.embed_windows(
            pose,
            window_frames=seconds_to_frames(window_sec, fps),
            stride=seconds_to_frames(stride_sec, fps),
            normalization=normalization,
            batch_size=batch_size,
        )
        return cls(
            embeddings=SignCLIP.normalize(emb),
            video_ids=np.full(len(spans), video_id),
            starts_sec=spans[:, 0] / fps,
            ends_sec=spans[:, 1] / fps,
            window_sec=window_sec,
            stride_sec=stride_sec,
            norms=np.linalg.norm(emb, axis=1),
            normalization=normalization,
        )

    @classmethod
    def concatenate(cls, parts: Sequence[WindowIndex]) -> WindowIndex:
        if not parts:
            raise ValueError("Nothing to concatenate.")
        settings = {(p.window_sec, p.stride_sec, p.normalization) for p in parts}
        if len(settings) > 1:
            raise ValueError(f"Indexes were built with different window/stride/normalization: {sorted(settings)}.")
        norms = [p.norms for p in parts if p.norms is not None]
        if norms and len(norms) != len(parts):
            raise ValueError("Some indexes have norms and some do not; rebuild the older ones.")
        return cls(
            embeddings=np.concatenate([p.embeddings for p in parts]),
            video_ids=np.concatenate([p.video_ids for p in parts]),
            starts_sec=np.concatenate([p.starts_sec for p in parts]),
            ends_sec=np.concatenate([p.ends_sec for p in parts]),
            window_sec=parts[0].window_sec,
            stride_sec=parts[0].stride_sec,
            norms=np.concatenate(norms) if norms else None,
            normalization=parts[0].normalization,
        )

    # ------------------------------------------------------------------ search

    def scores(self, query: npt.ArrayLike, *, scoring: Scoring = "cosine") -> FloatArray:
        """Cosine similarity or dot product of every window with one query embedding (not L2-normalized)."""
        if scoring not in ("cosine", "dot"):
            raise ValueError(f"scoring must be 'cosine' or 'dot', got {scoring!r}.")
        q = np.asarray(query, dtype=np.float32).reshape(1, -1)
        if scoring == "cosine":
            cosine: FloatArray = self.embeddings @ SignCLIP.normalize(q)[0]
            return cosine
        if self.norms is None:
            raise ValueError("This index has no norms (saved by an older version); rebuild it to use scoring='dot'.")
        dot: FloatArray = (self.embeddings @ q[0]) * self.norms
        return dot

    def search(
        self,
        query: npt.ArrayLike,
        *,
        k: int = 10,
        min_gap_sec: float | None = None,
        exclude: Sequence[Span] = (),
        scoring: Scoring = "cosine",
    ) -> list[Hit]:
        """The ``k`` best windows, at most one within ``min_gap_sec`` (default: one window length) per video.

        Windows overlapping any ``exclude`` span are skipped, e.g. the query's own location
        when the query was cut from an indexed video. Use ``scoring="dot"`` for text queries
        (see the module docstring).
        """
        if k < 1:
            raise ValueError(f"k must be positive, got {k}.")
        gap = self.window_sec if min_gap_sec is None else min_gap_sec
        scores = self.scores(query, scoring=scoring)
        mids = (self.starts_sec + self.ends_sec) / 2
        kept: dict[str, list[float]] = {}
        hits: list[Hit] = []
        for i in np.argsort(-scores, kind="stable"):
            video = str(self.video_ids[i])
            start, end = float(self.starts_sec[i]), float(self.ends_sec[i])
            if any(span.overlaps(video, start, end) for span in exclude):
                continue
            taken = kept.setdefault(video, [])
            if any(abs(mids[i] - m) < gap for m in taken):
                continue
            taken.append(float(mids[i]))
            hits.append(Hit(len(hits), video, start, end, float(scores[i])))
            if len(hits) == k:
                break
        return hits

    # ------------------------------------------------------------------ storage

    def save(self, path: str | Path) -> None:
        """Write the index to one ``.npz`` file."""
        np.savez(
            path,
            embeddings=self.embeddings,
            video_ids=self.video_ids,
            starts_sec=self.starts_sec,
            ends_sec=self.ends_sec,
            settings=np.array([self.window_sec, self.stride_sec]),
            norms=np.empty(0, dtype=np.float32) if self.norms is None else self.norms,  # empty = no norms
            normalization=np.array(self.normalization),
        )

    @classmethod
    def load(cls, path: str | Path) -> WindowIndex:
        with np.load(path, allow_pickle=False) as data:
            window_sec, stride_sec = (float(x) for x in data["settings"])
            has_norms = "norms" in data and len(data["norms"]) > 0
            return cls(
                embeddings=data["embeddings"].astype(np.float32),
                video_ids=data["video_ids"],
                starts_sec=data["starts_sec"],
                ends_sec=data["ends_sec"],
                window_sec=window_sec,
                stride_sec=stride_sec,
                norms=data["norms"].astype(np.float32) if has_norms else None,
                # Indexes saved before this was recorded were all built from whole-video features.
                normalization="window"
                if "normalization" in data and str(data["normalization"]) == "window"
                else "video",
            )
