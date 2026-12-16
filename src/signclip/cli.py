"""Command line: ``signclip convert``, ``signclip embed-poses``, ``signclip embed-texts``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np


def _convert(args: argparse.Namespace) -> None:
    from .convert import convert_checkpoint

    out = convert_checkpoint(
        args.checkpoint,
        args.output_dir,
        bert_name=args.bert_name,
        max_pose_frames=args.max_pose_frames,
        max_text_len=args.max_text_len,
        projection=args.projection,
    )
    print(f"Wrote {out}")


def _embed_poses(args: argparse.Namespace) -> None:
    from pose_format import Pose

    from .api import SignCLIP

    model = SignCLIP.from_pretrained(args.model, device=args.device)
    poses = [Pose.read(path.read_bytes()) for path in args.poses]
    embeddings = model.embed_poses(poses, batch_size=args.batch_size, long_poses=args.long_poses)
    np.savez(args.output, embeddings=embeddings, paths=np.array([str(p) for p in args.poses]))
    print(f"Wrote {embeddings.shape[0]} embeddings to {args.output}")


def _embed_texts(args: argparse.Namespace) -> None:
    from .api import SignCLIP, format_prompt

    model = SignCLIP.from_pretrained(args.model, device=args.device)
    texts = list(args.texts)
    prompts = [format_prompt(t, spoken=args.spoken, signed=args.signed) for t in texts] if args.signed else texts
    embeddings = model.embed_texts(prompts, batch_size=args.batch_size)
    np.savez(args.output, embeddings=embeddings, texts=np.array(prompts))
    print(f"Wrote {embeddings.shape[0]} embeddings to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="signclip", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("convert", help="Convert an upstream fairseq checkpoint to safetensors.")
    p.add_argument("checkpoint", type=Path, help="fairseq checkpoint_best.pt")
    p.add_argument("output_dir", type=Path)
    p.add_argument("--bert-name", default="bert-base-cased")
    p.add_argument("--max-pose-frames", type=int, default=256)
    p.add_argument("--max-text-len", type=int, default=64)
    p.add_argument("--projection", choices=["linear", "l2_norm"], default=None)
    p.set_defaults(func=_convert)

    for name, func, helptext in (
        ("embed-poses", _embed_poses, "Embed .pose files to an .npz file."),
        ("embed-texts", _embed_texts, "Embed text prompts to an .npz file."),
    ):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("model", help="Converted model directory or Hugging Face Hub repo id.")
        p.add_argument("-o", "--output", type=Path, required=True)
        p.add_argument("--device", default=None)
        p.add_argument("--batch-size", type=int, default=32)
        if name == "embed-poses":
            p.add_argument("poses", type=Path, nargs="+")
            p.add_argument("--long-poses", choices=["error", "truncate"], default="error")
        else:
            p.add_argument("texts", nargs="+")
            p.add_argument("--spoken", default="en", help="Spoken-language tag, used with --signed.")
            p.add_argument("--signed", default=None, help="Sign-language tag (e.g. ase); adds '<en> <ase>' prompts.")
        p.set_defaults(func=func)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
