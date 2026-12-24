"""Search Open Sign Bibles (OSB) videos by sign with SignCLIP: write a run for the OSB sign-search benchmark.

The benchmark (queries, graded qrels, evaluator) lives in the sign-bibles-dataset repository,
``sign_bibles_dataset/tasks/sign2video/sign_search``. This script is one system for it:

1. index every ``*.pose-mediapipe.pose`` in ``--poses`` in sliding windows (cached in ``--index``);
2. embed each query: ``example`` queries as the window-length clip centred on the annotated
   sign, normalized on its own like the index windows; ``gloss`` queries as SignCLIP text prompts
   (``<en> <ase> duck`` for ASL Citizen gloss ``DUCK1``);
3. rank windows by cosine similarity (``example``) or raw dot product (``gloss``), one hit per
   ``--min-gap-sec``, skipping the query's own location, and write the top ``--depth`` hits per query.

Usage:
    python examples/osb_sign_search.py MODEL_DIR --poses osb/ --queries bench/queries.csv \
        --index osb_index.npz --run signclip_run.csv --videos videos.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path

import numpy as np
from pose_format import Pose

from signclip import SignCLIP, format_prompt
from signclip.search import DEFAULT_STRIDE_SEC, DEFAULT_WINDOW_SEC, Span, WindowIndex, centered_pose_clip

logger = logging.getLogger("osb_sign_search")

POSE_SUFFIX = ".pose-mediapipe.pose"
_VARIANT_NUMBER = re.compile(r"\d+$")


def gloss_prompt(gloss: str) -> str:
    """SignCLIP prompt for an ASL Citizen gloss: variant number dropped, lower case."""
    return format_prompt(_VARIANT_NUMBER.sub("", gloss).lower())


def pose_paths(folder: Path) -> dict[str, Path]:
    return {p.name[: -len(POSE_SUFFIX)]: p for p in sorted(folder.glob("*" + POSE_SUFFIX))}


def build_or_load_index(
    model: SignCLIP, paths: dict[str, Path], cache: Path, window: float, stride: float
) -> WindowIndex:
    if cache.exists():
        index = WindowIndex.load(cache)
        if (index.window_sec, index.stride_sec) != (window, stride):
            raise SystemExit(f"{cache} was built with window/stride {index.window_sec}/{index.stride_sec}")
        missing = set(paths) - set(np.unique(index.video_ids))
        if missing:
            raise SystemExit(f"{cache} lacks {len(missing)} of the videos in --poses; delete it to rebuild")
        if index.normalization != "window":
            raise SystemExit(f"{cache} was built with whole-video normalization; delete it to rebuild")
        if index.norms is None:
            raise SystemExit(f"{cache} was built by an older version without window norms; delete it to rebuild")
        return index
    parts = []
    for video_id, path in paths.items():
        logger.info("Indexing %s", video_id)
        pose = Pose.read(path.read_bytes())
        parts.append(WindowIndex.build(model, {video_id: pose}, window_sec=window, stride_sec=stride))
    index = WindowIndex.concatenate(parts)
    index.save(cache)
    return index


def embed_example_queries(
    model: SignCLIP, rows: list[dict[str, str]], paths: dict[str, Path], window: float
) -> np.ndarray:
    """One embedding per example query, cutting clips video by video so each pose is read once."""
    out = np.zeros((len(rows), model.config.embedding_dim), dtype=np.float32)
    by_video: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        by_video.setdefault(row["video_id"], []).append(i)
    for video_id, positions in by_video.items():
        if video_id not in paths:
            raise SystemExit(f"No pose for query video {video_id}")
        pose = Pose.read(paths[video_id].read_bytes())
        clips = []
        for i in positions:
            mid = (float(rows[i]["start_sec"]) + float(rows[i]["end_sec"])) / 2
            clips.append(centered_pose_clip(pose, mid, window))
        out[positions] = model.embed_features(clips, batch_size=64)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="Converted SignCLIP model directory")
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True, help="queries.csv from build_queries")
    parser.add_argument("--index", type=Path, required=True, help="Index cache (.npz); built if missing")
    parser.add_argument("--run", type=Path, required=True, help="Output run CSV")
    parser.add_argument("--videos", type=Path, help="Also write video_id,duration_sec (for the random baseline)")
    parser.add_argument("--window-sec", type=float, default=DEFAULT_WINDOW_SEC)
    parser.add_argument("--stride-sec", type=float, default=DEFAULT_STRIDE_SEC)
    parser.add_argument("--min-gap-sec", type=float, help="Hit spacing within a video (default: window length)")
    parser.add_argument("--depth", type=int, default=100)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    model = SignCLIP.from_pretrained(args.model, device=args.device)
    paths = pose_paths(args.poses)
    index = build_or_load_index(model, paths, args.index, args.window_sec, args.stride_sec)
    logger.info("Index: %d windows over %d videos", len(index), len(paths))

    with args.queries.open(newline="", encoding="utf-8") as f:
        queries = list(csv.DictReader(f))
    examples = [q for q in queries if q["task"] == "example"]
    glosses = [q for q in queries if q["task"] == "gloss"]
    embeddings = {}
    if examples:
        embeddings.update(
            zip(
                (q["query_id"] for q in examples),
                embed_example_queries(model, examples, paths, args.window_sec),
                strict=True,
            )
        )
    if glosses:
        text = model.embed_texts([gloss_prompt(q["gloss"]) for q in glosses])
        embeddings.update(zip((q["query_id"] for q in glosses), text, strict=True))

    with args.run.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "rank", "video_id", "start_sec", "end_sec", "score"])
        for q in queries:
            exclude = []
            if q["task"] == "example":
                exclude = [Span(q["video_id"], float(q["start_sec"]), float(q["end_sec"]))]
            for h in index.search(
                embeddings[q["query_id"]],
                k=args.depth,
                min_gap_sec=args.min_gap_sec,
                exclude=exclude,
                scoring="dot" if q["task"] == "gloss" else "cosine",
            ):
                writer.writerow(
                    [q["query_id"], h.rank, h.video_id, f"{h.start_sec:.3f}", f"{h.end_sec:.3f}", f"{h.score:.5f}"]
                )
    logger.info("Wrote %s (%d queries)", args.run, len(queries))

    if args.videos:
        with args.videos.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["video_id", "duration_sec"])
            for video_id in paths:
                writer.writerow([video_id, f"{index.ends_sec[index.video_ids == video_id].max():.3f}"])


if __name__ == "__main__":
    main()
