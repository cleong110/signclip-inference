from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pose_format import Pose

from signclip import SignCLIP
from signclip.search import Span, WindowIndex, centered_clip, centered_pose_clip

HOUSE = Path(__file__).parent / "data" / "house.pose"


def toy_index(scores_by_video: dict[str, list[float]], stride: float = 0.1, window: float = 0.3) -> WindowIndex:
    """An index whose windows have the given cosine similarity to the query [1, 0]."""
    emb, vids, starts = [], [], []
    for video, scores in scores_by_video.items():
        for i, s in enumerate(scores):
            emb.append([s, np.sqrt(max(0.0, 1 - s * s))])
            vids.append(video)
            starts.append(i * stride)
    start_arr = np.array(starts)
    return WindowIndex(
        embeddings=np.array(emb, dtype=np.float32),
        video_ids=np.array(vids),
        starts_sec=start_arr,
        ends_sec=start_arr + window,
        window_sec=window,
        stride_sec=stride,
    )


QUERY = np.array([2.0, 0.0], dtype=np.float32)  # not unit length: search normalizes it


def test_search_suppresses_neighbouring_windows() -> None:
    index = toy_index({"a": [0.1, 0.8, 0.9, 0.85, 0.1, 0.1, 0.7], "b": [0.95, 0.2]})
    hits = index.search(QUERY, k=3)
    assert [(h.video_id, round(h.start_sec, 1)) for h in hits] == [("b", 0.0), ("a", 0.2), ("a", 0.6)]
    assert [h.rank for h in hits] == [0, 1, 2]
    assert hits[0].score == pytest.approx(0.95, abs=1e-6)


def test_search_excludes_spans_and_respects_gap() -> None:
    index = toy_index({"a": [0.9, 0.1, 0.1, 0.8, 0.1, 0.7]})
    hits = index.search(QUERY, k=5, exclude=[Span("a", 0.0, 0.05)])
    # Window 0.0 overlaps the excluded span; 0.3 wins and suppresses every window within 0.3 s.
    assert [round(h.start_sec, 1) for h in hits] == [0.3]
    no_gap = index.search(QUERY, k=6, min_gap_sec=0.0)
    assert len(no_gap) == 6


def test_save_load_round_trip(tmp_path: Path) -> None:
    index = toy_index({"a": [0.1, 0.5], "b": [0.3]})
    index.save(tmp_path / "i.npz")
    loaded = WindowIndex.load(tmp_path / "i.npz")
    np.testing.assert_array_equal(loaded.embeddings, index.embeddings)
    assert loaded.video_ids.tolist() == ["a", "a", "b"]
    assert (loaded.window_sec, loaded.stride_sec) == (0.3, 0.1)


def test_dot_scoring_uses_window_lengths(tmp_path: Path) -> None:
    index = toy_index({"a": [0.9, 0.5]})
    with pytest.raises(ValueError, match="no norms"):
        index.search(QUERY, scoring="dot")
    index.norms = np.array([1.0, 3.0], dtype=np.float32)
    index.save(tmp_path / "i.npz")
    index = WindowIndex.load(tmp_path / "i.npz")
    np.testing.assert_allclose(index.scores(QUERY, scoring="dot"), [1.8, 3.0], rtol=1e-6)
    assert index.search(QUERY, k=1)[0].start_sec == 0.0
    assert index.search(QUERY, k=1, scoring="dot")[0].start_sec == pytest.approx(0.1)
    with pytest.raises(ValueError, match="scoring must be"):
        index.scores(QUERY, scoring="l2")  # type: ignore[arg-type]


def test_dot_scores_match_raw_embeddings(tiny_model: SignCLIP) -> None:
    feats = np.random.default_rng(1).normal(size=(30, 609)).astype(np.float32)
    index = WindowIndex.from_features(tiny_model, "v", feats, fps=10.0, window_sec=1.0, stride_sec=0.5)
    raw, _ = tiny_model.embed_windows(feats, window_frames=10, stride=5)
    both = WindowIndex.concatenate([index, index])
    np.testing.assert_allclose(both.scores(raw[0], scoring="dot"), np.tile(raw @ raw[0], 2), rtol=1e-4, atol=1e-5)


def test_concatenate_rejects_mixed_norms() -> None:
    with_norms = toy_index({"a": [0.1]})
    with_norms.norms = np.ones(1, dtype=np.float32)
    with pytest.raises(ValueError, match="have norms"):
        WindowIndex.concatenate([with_norms, toy_index({"b": [0.1]})])


def test_concatenate_rejects_mixed_settings() -> None:
    with pytest.raises(ValueError, match="different window/stride"):
        WindowIndex.concatenate([toy_index({"a": [0.1]}), toy_index({"b": [0.1]}, window=0.5)])


def test_centered_clip_stays_inside() -> None:
    feats = np.arange(100, dtype=np.float32).reshape(100, 1)
    assert centered_clip(feats, fps=10, midpoint_sec=5.0, window_sec=1.0)[:, 0].tolist() == list(range(45, 55))
    assert centered_clip(feats, fps=10, midpoint_sec=0.0, window_sec=1.0)[0, 0] == 0
    assert centered_clip(feats, fps=10, midpoint_sec=9.99, window_sec=1.0)[-1, 0] == 99
    assert len(centered_clip(feats[:4], fps=10, midpoint_sec=0.2, window_sec=1.0)) == 4


def test_from_features_uses_frame_rate(tiny_model: SignCLIP) -> None:
    feats = np.random.default_rng(0).normal(size=(40, 609)).astype(np.float32)
    index = WindowIndex.from_features(tiny_model, "v", feats, fps=10.0, window_sec=1.0, stride_sec=0.5)
    assert index.starts_sec.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    assert index.ends_sec[-1] == pytest.approx(4.0)
    np.testing.assert_allclose(np.linalg.norm(index.embeddings, axis=1), 1.0, rtol=1e-5)
    hits = index.search(index.embeddings[3], k=1)
    assert hits[0].start_sec == pytest.approx(1.5)


def test_build_normalizes_each_window_on_its_own(tiny_model: SignCLIP, tmp_path: Path) -> None:
    pose = Pose.read(HOUSE.read_bytes())
    fps = float(pose.body.fps)
    index = WindowIndex.build(tiny_model, {"v": pose}, window_sec=0.4, stride_sec=0.2)
    assert index.normalization == "window"
    start, end = (round(t * fps) for t in (index.starts_sec[2], index.ends_sec[2]))
    alone = tiny_model.embed_poses([Pose(pose.header, pose.body[start:end])])[0]
    assert index.norms is not None
    np.testing.assert_allclose(index.embeddings[2] * index.norms[2], alone, rtol=1e-4, atol=1e-5)
    query = tiny_model.embed_features([centered_pose_clip(pose, (start + (end - start) // 2) / fps, 0.4)])[0]
    np.testing.assert_allclose(query, alone, rtol=1e-4, atol=1e-5)

    index.save(tmp_path / "i.npz")
    assert WindowIndex.load(tmp_path / "i.npz").normalization == "window"
    video = WindowIndex.build(tiny_model, {"w": pose}, window_sec=0.4, stride_sec=0.2, normalization="video")
    assert np.abs(video.embeddings - index.embeddings).max() > 1e-3
    with pytest.raises(ValueError, match="normalization"):
        WindowIndex.concatenate([index, video])
