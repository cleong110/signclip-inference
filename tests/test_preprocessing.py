from __future__ import annotations

import numpy as np
import pytest
from pose_format import Pose

from signclip import UnsupportedPoseError, pose_to_features


def test_features_shape_and_dtype(house: Pose) -> None:
    features = pose_to_features(house)
    assert features.shape == (house.body.data.shape[0], 609)  # 203 points x 3 dims
    assert features.dtype == np.float32
    assert np.isfinite(features).all()


def test_input_pose_is_not_modified(house: Pose) -> None:
    before = np.ma.getdata(house.body.data).copy()
    before_conf = house.body.confidence.copy()
    pose_to_features(house)
    np.testing.assert_array_equal(np.ma.getdata(house.body.data), before)
    np.testing.assert_array_equal(house.body.confidence, before_conf)


def test_legs_are_zeroed(house: Pose) -> None:
    features = pose_to_features(house).reshape(house.body.data.shape[0], 203, 3)
    pose_points = list(house.header.components[0].points)
    knee = pose_points.index("LEFT_KNEE")
    assert np.all(features[:, knee] == 0)


def test_rejects_non_mediapipe(house: Pose) -> None:
    only_body = house.get_components(["POSE_LANDMARKS"])
    with pytest.raises(UnsupportedPoseError, match="FACE_LANDMARKS"):
        pose_to_features(only_body)
