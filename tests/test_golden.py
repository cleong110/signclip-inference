"""Compare against embeddings saved from the original upstream code.

The reference embeddings in ``tests/data/golden`` were produced by
``scripts/make_reference_embeddings.py`` with J22Melody/fairseq at commit
a819944 (torch 2.6.0, transformers 4.51.2, pose-format 0.9.0, CPU).

These tests need the converted models (about 780 MB each), so they are skipped
unless ``SIGNCLIP_MODELS_DIR`` points at a directory holding ``baseline_temporal/``
and ``asl_finetune/`` made by ``signclip convert``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from pose_format import Pose

from signclip import SignCLIP

from .conftest import DATA, HOUSE

GOLDEN = DATA / "golden"
MODELS = ("baseline_temporal", "asl_finetune")
# Observed differences are ~3e-6 on values of magnitude ~10; leave room for other BLAS/hardware.
ATOL, RTOL = 1e-4, 1e-4

pytestmark = pytest.mark.golden


@pytest.fixture(scope="module", params=MODELS)
def model(request: pytest.FixtureRequest) -> tuple[str, SignCLIP]:
    root = os.environ.get("SIGNCLIP_MODELS_DIR")
    if not root:
        pytest.skip("SIGNCLIP_MODELS_DIR not set")
    name: str = request.param
    return name, SignCLIP.from_pretrained(Path(root) / name, device="cpu")


@pytest.fixture(scope="module")
def meta() -> dict[str, object]:
    return json.loads((GOLDEN / "meta.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_pose_embeddings_match_upstream(model: tuple[str, SignCLIP], meta: dict[str, object]) -> None:
    name, signclip = model
    raw = HOUSE.read_bytes()
    poses = []
    for start, end in meta["slices"].values():  # type: ignore[attr-defined]
        pose = Pose.read(raw)
        pose.body = pose.body[start:end]
        poses.append(pose)
    expected = np.load(GOLDEN / f"{name}_pose.npy")
    np.testing.assert_allclose(signclip.embed_poses(poses), expected, atol=ATOL, rtol=RTOL)


def test_text_embeddings_match_upstream(model: tuple[str, SignCLIP], meta: dict[str, object]) -> None:
    name, signclip = model
    expected = np.load(GOLDEN / f"{name}_text.npy")
    np.testing.assert_allclose(signclip.embed_texts(meta["texts"]), expected, atol=ATOL, rtol=RTOL)  # type: ignore[arg-type]


def test_house_ranks_house_first(model: tuple[str, SignCLIP]) -> None:
    _, signclip = model
    pose = signclip.embed_poses([Pose.read(HOUSE.read_bytes())])
    prompts = ["<en> <ase> house", "<en> <ase> police", "<en> <ase> how are you?", "random text"]
    scores = (pose @ signclip.embed_texts(prompts).T)[0]
    assert int(np.argmax(scores)) == 0
