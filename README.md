# signclip-inference

Lightweight inference for [SignCLIP](https://aclanthology.org/2024.emnlp-main.518) (Jiang et al., EMNLP 2024): embed sign language poses and text in one space, without fairseq, hydra, YAML trees or a special folder layout.

- Plain PyTorch + `transformers.BertModel`; Python 3.10+, torch 2.5+.
- Weights as `model.safetensors` (777 MB instead of the 2.6 GB fairseq checkpoint, which also carries optimizer state).
- Matches the original code to within 3e-6 on reference embeddings (see [Verification](#verification)).
- Batching is exact: a pose embeds the same alone or in a batch (see [Differences from upstream](#differences-from-upstream)).

> **Status:** private, early. The SignCLIP weights belong to Zifan Jiang and have no stated license, so converted weights are not published here.

## Install

```bash
uv pip install "git+https://github.com/cleong110/signclip-inference"
# CPU-only machines: install torch from https://download.pytorch.org/whl/cpu first
```

## Get a model

Download a checkpoint from the [SignCLIP Google Drive folder](https://drive.google.com/drive/folders/10q7FxPlicrfwZn7_FgtNqKFDiAJi6CTc) linked in the [upstream README](https://github.com/J22Melody/fairseq/tree/main/examples/MMPT), then convert it once:

```bash
signclip convert asl_finetune_checkpoint_best.pt models/signclip-asl
```

The output directory holds `config.json`, `model.safetensors` and the tokenizer, and works offline. Conversion reads the checkpoint with `torch.load(weights_only=True)`, so it runs no pickled code and needs no fairseq.

| Checkpoint | What it is |
| --- | --- |
| `baseline_temporal` | Multilingual SignCLIP, pretrained on Spread the Sign (paper E7.2) |
| `asl_finetune` | Fine-tuned on PopSign, ASL Citizen and Sem-Lex |
| `asl_citizen_finetune`, `sem_lex_finetune`, `asl_signs_finetune`, `pop_sign_finetune`, `suisse_finetune`, `bobsl_finetune` | Single-dataset fine-tunes (same architecture; not yet checked against upstream here) |

## Use

```python
from pathlib import Path

from pose_format import Pose
from signclip import SignCLIP, format_prompt

model = SignCLIP.from_pretrained("models/signclip-asl")  # CUDA if available

poses = [Pose.read(p.read_bytes()) for p in sorted(Path("poses").glob("*.pose"))]
pose_emb = model.embed_poses(poses, batch_size=32)  # (n, 768) float32
text_emb = model.embed_texts([format_prompt("house"), format_prompt("police")])  # "<en> <ase> house"

scores = pose_emb @ text_emb.T  # what upstream reports
cosine = SignCLIP.normalize(pose_emb) @ SignCLIP.normalize(text_emb).T

# Long videos: sliding windows, each up to 256 frames
window_emb, spans = model.embed_windows(poses[0], window_frames=64, stride=16)
```

Poses must be MediaPipe Holistic (`POSE_LANDMARKS`, `FACE_LANDMARKS`, both hands), as made by `video_to_pose --format mediapipe`. Preprocessing follows upstream `demo_sign.py`: 128 face-contour points, shoulder normalization, legs zeroed, 609 features per frame. Embeddings are not L2-normalized.

### Search long videos for a sign

`signclip.search.WindowIndex` embeds videos in overlapping windows, each normalized by its own shoulders like the training clips, and returns the best windows for a query embedding, one hit per window length in each video:

```python
from signclip.search import Span, WindowIndex

index = WindowIndex.build(model, {"video-a": pose_a, "video-b": pose_b}, window_sec=0.65, stride_sec=0.1)
index.save("index.npz")
hits = index.search(query_embedding, k=10, exclude=[Span("video-a", 12.0, 12.5)])  # skip the query's own spot
text_hits = index.search(text_emb[0], k=10, scoring="dot")  # text queries: use the raw dot product
```

Search text queries with `scoring="dot"`. One dimension of every SignCLIP embedding (557) is large and nearly constant, so text-to-pose cosine mostly ranks windows by embedding length. Pose queries score about the same either way and default to cosine.

`examples/osb_sign_search.py` runs this over Open Sign Bibles ASL videos for the sign-search benchmark in `sign-bibles-dataset` (`tasks/sign2video/sign_search`).

From the shell:

```bash
signclip embed-poses models/signclip-asl poses/*.pose -o pose_emb.npz
signclip embed-texts models/signclip-asl house police --signed ase -o text_emb.npz
```

## Differences from upstream

- **Batches are masked correctly.** Upstream `demo_sign.embed_pose` zero-pads a batch to its longest pose but does not mask the padding, so shorter poses get different embeddings in a batch than alone (up to 2.2 to 3.0 absolute difference on `house.pose` slices). Here padding is masked and batch results equal single results.
- **Long poses are an explicit choice.** Upstream asserts on poses over 256 frames (or truncates in some scripts). Here `long_poses="error"` (default) or `"truncate"`, or use `embed_windows`.
- **Short poses cost less.** Upstream pads every pose to 256 frames. Padding is masked, so here the sequence is only as long as the batch's longest pose and [SEP] keeps its upstream position (257) via `position_ids`. The golden tests still pass. On 4 CPU cores, 16-frame windows embed about 14 times faster (107 vs 7.5 windows/s).
- **No silent position-embedding interpolation.** Upstream's embeddings module rebuilds its position table in place for sequences over 512 tokens; this package never does.
- **Smaller weights.** The pose tower keeps only the [CLS] and [SEP] rows of BERT's word embeddings (the only ones it uses), and the unused BERT poolers are dropped.

## Verification

`tests/data/golden` holds embeddings made by `scripts/make_reference_embeddings.py`, which runs the **original** upstream code (J22Melody/fairseq `a819944`, torch 2.6.0, transformers 4.51.2) on slices of upstream's `house.pose` and ten text prompts. Re-running it reproduces the files bit for bit.

```bash
SIGNCLIP_MODELS_DIR=models uv run pytest   # models/ holds baseline_temporal/ and asl_finetune/
```

| Model | Max abs. difference, pose | Max abs. difference, text |
| --- | --- | --- |
| `baseline_temporal` | 3.2e-6 | 9.8e-7 |
| `asl_finetune` | 1.1e-6 | 9.5e-7 |

Checked with torch 2.16 / transformers 5.27 and with the oldest supported versions (torch 2.5, transformers 4.44, pose-format 0.9). CI runs the unit tests; the golden tests skip there because they need the weights.

## Development

```bash
uv venv && uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e . --group dev
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

## Credits

SignCLIP and its weights are by [Zifan Jiang](https://github.com/J22Melody) and colleagues at the University of Zurich; cite their paper if you use them. The model code is ported from [J22Melody/fairseq `examples/MMPT`](https://github.com/J22Melody/fairseq/tree/main/examples/MMPT), itself based on Facebook's VideoCLIP (MIT). `tests/data/house.pose` comes from that repository.
