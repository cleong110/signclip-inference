"""Turn MediaPipe Holistic ``.pose`` files into SignCLIP input features.

This reproduces ``preprocess_pose`` from upstream ``examples/MMPT/demo_sign.py``
(J22Melody/fairseq), which is how the released checkpoints are meant to be fed:

1. keep the body, the 128 face-contour points of the face mesh, and both hands;
2. normalize by shoulder width (``pose.normalize``);
3. zero out the legs;
4. replace NaN with 0 and flatten each frame to ``points * dims`` values.

For MediaPipe Holistic with 3D coordinates this gives 203 points x 3 = 609
features per frame.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from pose_format import Pose

__all__ = [
    "FACEMESH_CONTOURS_POINTS",
    "POSE_COMPONENTS",
    "UnsupportedPoseError",
    "pose_to_features",
]

# The face-mesh contour points, i.e. sorted(set(mediapipe FACEMESH_CONTOURS)),
# hardcoded upstream so that mediapipe need not be installed.
FACEMESH_CONTOURS_POINTS: tuple[str, ...] = (
    "0", "7", "10", "13", "14", "17", "21", "33", "37", "39", "40", "46", "52", "53", "54", "55", "58", "61",
    "63", "65", "66", "67", "70", "78", "80", "81", "82", "84", "87", "88", "91", "93", "95", "103", "105",
    "107", "109", "127", "132", "133", "136", "144", "145", "146", "148", "149", "150", "152", "153", "154",
    "155", "157", "158", "159", "160", "161", "162", "163", "172", "173", "176", "178", "181", "185", "191",
    "234", "246", "249", "251", "263", "267", "269", "270", "276", "282", "283", "284", "285", "288", "291",
    "293", "295", "296", "297", "300", "308", "310", "311", "312", "314", "317", "318", "321", "323", "324",
    "332", "334", "336", "338", "356", "361", "362", "365", "373", "374", "375", "377", "378", "379", "380",
    "381", "382", "384", "385", "386", "387", "388", "389", "390", "397", "398", "400", "402", "405", "409",
    "415", "454", "466",
)  # fmt: skip

POSE_COMPONENTS: tuple[str, ...] = (
    "POSE_LANDMARKS",
    "FACE_LANDMARKS",
    "LEFT_HAND_LANDMARKS",
    "RIGHT_HAND_LANDMARKS",
)

_LEG_POINTS: tuple[str, ...] = tuple(
    f"{side}_{name}" for name in ("KNEE", "ANKLE", "HEEL", "FOOT_INDEX") for side in ("LEFT", "RIGHT")
)


class UnsupportedPoseError(ValueError):
    """The pose file is not in the MediaPipe Holistic layout SignCLIP was trained on."""


def pose_to_features(pose: Pose) -> npt.NDArray[np.float32]:
    """Convert a MediaPipe Holistic pose to a ``(frames, features)`` float32 array.

    The input pose is not modified.

    Raises:
        UnsupportedPoseError: if the pose lacks a MediaPipe Holistic component.
    """
    available = {component.name for component in pose.header.components}
    missing = [name for name in POSE_COMPONENTS if name not in available]
    if missing:
        raise UnsupportedPoseError(
            f"SignCLIP expects MediaPipe Holistic poses; missing components {missing}. Found {sorted(available)}."
        )

    # get_components builds new arrays, so the in-place steps below leave `pose` alone.
    reduced = pose.get_components(
        list(POSE_COMPONENTS),
        {"FACE_LANDMARKS": list(FACEMESH_CONTOURS_POINTS)},
    )
    reduced = reduced.normalize(
        reduced.header.normalization_info(
            p1=("POSE_LANDMARKS", "RIGHT_SHOULDER"),
            p2=("POSE_LANDMARKS", "LEFT_SHOULDER"),
        )
    )

    legs = [reduced.header._get_point_index("POSE_LANDMARKS", name) for name in _LEG_POINTS]  # noqa: SLF001
    reduced.body.confidence[:, :, legs] = 0
    reduced.body.data[:, :, legs, :] = 0

    # Upstream passes the masked array straight to torch.from_numpy, which reads the
    # underlying buffer and ignores the mask. getdata() keeps that behaviour explicit:
    # masked (undetected) points keep whatever value normalization gave them.
    features = np.ma.getdata(np.nan_to_num(reduced.body.data))
    frames = features.shape[0]
    # Only the first person is used, as upstream (shape: frames, people, points, dims).
    return np.ascontiguousarray(features[:, 0].reshape(frames, -1), dtype=np.float32)
