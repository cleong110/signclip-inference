from __future__ import annotations

import numpy as np
import pytest
from pose_format import Pose

from signclip import SignCLIP, format_prompt, pose_to_features

ATOL = 1e-5


def test_format_prompt() -> None:
    assert format_prompt("house") == "<en> <ase> house"
    assert format_prompt("Haus", spoken="de", signed="gsg") == "<de> <gsg> Haus"


def test_batch_matches_single_and_padding_is_masked(tiny_model: SignCLIP) -> None:
    rng = np.random.default_rng(0)
    feats = [rng.normal(size=(n, 609)).astype(np.float32) for n in (1, 5, 17, 32)]
    batched = tiny_model.embed_features(feats, batch_size=4)
    single = np.concatenate([tiny_model.embed_features([f]) for f in feats])
    np.testing.assert_allclose(batched, single, atol=ATOL)
    assert batched.shape == (4, 16)


def test_pose_and_features_agree(tiny_model: SignCLIP, house: Pose) -> None:
    house.body = house.body[:20]
    np.testing.assert_allclose(
        tiny_model.embed_poses([house]), tiny_model.embed_features([pose_to_features(house)]), atol=ATOL
    )


def test_long_pose_policy(tiny_model: SignCLIP) -> None:
    long = np.ones((40, 609), dtype=np.float32)  # tiny model accepts 32 frames
    with pytest.raises(ValueError, match="at most 32"):
        tiny_model.embed_features([long])
    truncated = tiny_model.embed_features([long], long_poses="truncate")
    np.testing.assert_allclose(truncated, tiny_model.embed_features([long[:32]]), atol=ATOL)


def test_bad_feature_shapes(tiny_model: SignCLIP) -> None:
    with pytest.raises(ValueError, match="expected"):
        tiny_model.embed_features([np.zeros((3, 10))])
    with pytest.raises(ValueError, match="no frames"):
        tiny_model.embed_features([np.zeros((0, 609))])


def test_windows_cover_the_video(tiny_model: SignCLIP) -> None:
    feats = np.random.default_rng(1).normal(size=(50, 609)).astype(np.float32)
    emb, spans = tiny_model.embed_windows(feats, window_frames=16, stride=10)
    assert spans.tolist() == [[0, 16], [10, 26], [20, 36], [30, 46], [34, 50]]
    np.testing.assert_allclose(emb[1], tiny_model.embed_features([feats[10:26]])[0], atol=ATOL)

    short_emb, short_spans = tiny_model.embed_windows(feats[:5], window_frames=16, stride=10)
    assert short_spans.tolist() == [[0, 5]]
    assert short_emb.shape == (1, 16)


def test_text_batch_matches_single(tiny_model: SignCLIP) -> None:
    texts = ["", "house", format_prompt("house"), "police police police police police police police police police"]
    batched = tiny_model.embed_texts(texts, batch_size=3)
    single = np.concatenate([tiny_model.embed_texts([t]) for t in texts])
    np.testing.assert_allclose(batched, single, atol=ATOL)


def test_text_is_truncated(tiny_model: SignCLIP) -> None:
    # max_text_len=12 -> at most 9 caption word pieces
    nine = " ".join(["house"] * 9)
    np.testing.assert_allclose(
        tiny_model.embed_texts([nine + " police police"]), tiny_model.embed_texts([nine]), atol=ATOL
    )


def test_embed_texts_rejects_bare_string(tiny_model: SignCLIP) -> None:
    with pytest.raises(TypeError):
        tiny_model.embed_texts("house")  # type: ignore[arg-type]


def test_normalize() -> None:
    out = SignCLIP.normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 0.0]])


def _clip(pose: Pose, start: int, end: int) -> Pose:
    return Pose(pose.header, pose.body[start:end])


def test_windows_normalize_each_window_by_default(tiny_model: SignCLIP, house: Pose) -> None:
    emb, spans = tiny_model.embed_windows(house, window_frames=16, stride=20)
    expected = tiny_model.embed_poses([_clip(house, s, e) for s, e in spans])
    np.testing.assert_allclose(emb, expected, atol=ATOL)


def test_windows_video_normalization_slices_whole_video_features(tiny_model: SignCLIP, house: Pose) -> None:
    emb, spans = tiny_model.embed_windows(house, window_frames=16, stride=20, normalization="video")
    features = pose_to_features(house)
    expected = tiny_model.embed_features([features[s:e] for s, e in spans])
    np.testing.assert_allclose(emb, expected, atol=ATOL)
    per_window, _ = tiny_model.embed_windows(house, window_frames=16, stride=20)
    assert not np.allclose(emb, per_window, atol=1e-3)


def test_windows_reject_unknown_normalization(tiny_model: SignCLIP, house: Pose) -> None:
    with pytest.raises(ValueError, match="normalization"):
        tiny_model.embed_windows(house, window_frames=16, stride=20, normalization="clip")  # type: ignore[arg-type]
