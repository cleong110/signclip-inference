"""Produce the reference embeddings in tests/data/golden with the ORIGINAL upstream code.

This script does not use this package. It runs J22Melody/fairseq's own MMPT code and
demo_sign.py preprocessing, so the golden tests compare the port against upstream.

Environment used for the committed files (CPU, Python 3.12, no fairseq needed):

    torch==2.6.0 (CPU wheel) transformers==4.51.2 tokenizers==0.21.1 omegaconf==2.0.5
    numpy==1.26.4 pose-format==0.9.0 pandas==2.2.3 tqdm==4.67.1 scikit-learn==1.6.1

Usage:

    git clone https://github.com/J22Melody/fairseq && git -C fairseq checkout a819944
    cd fairseq/examples/MMPT
    python /path/to/make_reference_embeddings.py --mmpt . --ckpt-dir CKPTS --out OUT

where CKPTS holds baseline_temporal.pt and asl_finetune.pt from the SignCLIP Google
Drive folder linked in the upstream README.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_parser = argparse.ArgumentParser()
_parser.add_argument("--mmpt", type=Path, required=True, help="upstream examples/MMPT directory (also the cwd)")
_parser.add_argument("--ckpt-dir", type=Path, required=True)
_parser.add_argument("--out", type=Path, required=True)
_parser.add_argument("--pose", type=Path, default=None, help="defaults to MMPT/house.pose")
ARGS = _parser.parse_args()
MMPT = ARGS.mmpt.resolve()
sys.path.insert(0, str(MMPT))

import argparse as _ap  # noqa: E402

import demo_sign  # noqa: E402
from mmpt.models import MMFusionSeparate, MMPTModel  # noqa: E402
from mmpt.processors import Aligner  # noqa: E402
from mmpt.utils import recursive_config  # noqa: E402
from pose_format import Pose  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

TEXTS = [
    "",
    "random text",
    "house",
    "<en> <ase> house",
    "<en> <gsg> house",
    "<en> <ase> police",
    "<en> <ase> how are you?",
    "<de> <sgg> Haus",
    "<en> <ase> In the beginning God created the heavens and the earth. Now the earth was formless and empty, "
    "darkness was over the surface of the deep, and the Spirit of God was hovering over the waters.",
    "<zh> <csl> 房子",
]


def build(config_rel: str, ckpt: Path) -> dict:
    config = recursive_config(str(MMPT / "projects/retri" / f"{config_rel}.yaml"))
    config.dataset.train_path = None  # inference
    model = MMFusionSeparate(config)
    with torch.serialization.safe_globals([_ap.Namespace]):
        state = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)["model"]
    state = {k.removeprefix("mmmodel."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(config_rel, "missing:", missing, "unexpected:", unexpected)
    wrapper = MMPTModel(config, model, None).eval()
    tokenizer = AutoTokenizer.from_pretrained(config.dataset.bert_name, use_fast=config.dataset.use_fast)
    return {"model": wrapper, "tokenizer": tokenizer, "aligner": Aligner(config.dataset)}


def main() -> None:
    args = ARGS
    if args.pose is None:
        args.pose = MMPT / "house.pose"
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    demo_sign.models["default"] = build("signclip_v1_1/baseline_temporal", args.ckpt_dir / "baseline_temporal.pt")
    demo_sign.models["asl_finetune"] = build("signclip_asl/asl_finetune", args.ckpt_dir / "asl_finetune.pt")

    pose = Pose.read(args.pose.read_bytes())
    n = pose.body.data.shape[0]
    print("house.pose frames:", n, "fps:", pose.body.fps, "components:", [c.name for c in pose.header.components])
    slices = {"full": (0, n), "first40": (0, 40), "mid": (10, 70), "tail": (n - 25, n), "one": (5, 6)}
    meta = {"pose_file": args.pose.name, "frames": n, "slices": slices, "texts": TEXTS}

    for name in ("default", "asl_finetune"):
        out_name = "baseline_temporal" if name == "default" else name
        poses = {}
        for sname, (a, b) in slices.items():
            sub = Pose.read(args.pose.read_bytes())
            sub.body = sub.body[a:b]
            poses[sname] = sub
        single = np.concatenate([demo_sign.embed_pose(poses[s], name) for s in slices])
        batched = demo_sign.embed_pose([poses[s] for s in slices], name)  # upstream zero-pads without masking
        text = demo_sign.embed_text(TEXTS, name)
        text_single = np.concatenate([demo_sign.embed_text(t, name) for t in TEXTS])
        np.save(args.out / f"{out_name}_pose.npy", single)
        np.save(args.out / f"{out_name}_pose_batched_upstream.npy", batched)
        np.save(args.out / f"{out_name}_text.npy", text)
        print(name, "text batch vs single max abs diff:", float(np.abs(text - text_single).max()))
        print(name, "pose batch vs single max abs diff:", float(np.abs(batched - single).max()))
        print(name, "house scores:", (single[:1] @ text.T).round(2).tolist())
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
