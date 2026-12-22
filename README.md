# signclip-inference

Lightweight inference for [SignCLIP](https://aclanthology.org/2024.emnlp-main.518) (Jiang et al., EMNLP 2024): embed sign language poses and text in one space, without fairseq, hydra, YAML trees or a special folder layout.

- Plain PyTorch + `transformers.BertModel`; Python 3.10+, torch 2.5+.
- Weights as `model.safetensors` (777 MB instead of the 2.6 GB fairseq checkpoint, which also carries optimizer state).
- Matches the original code to within 3e-6 on reference embeddings (see [Verification](#verification)).
- Batching is exact: a pose embeds the same alone or in a batch (see [Differences from upstream](#differences-from-upstream)).

> **Status:** early (0.1.0). Zifan Jiang has agreed to the converted weights being shared under MIT, provided the authors and the original paper are credited. Converted weights: [cdleong/signclip-asl](https://huggingface.co/cdleong/signclip-asl) and [cdleong/signclip-multilingual](https://huggingface.co/cdleong/signclip-multilingual); their model cards are in [`model_cards/`](model_cards).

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

model = SignCLIP.from_pretrained("cdleong/signclip-asl")  # or a local converted dir; CUDA if available

poses = [Pose.read(p.read_bytes()) for p in sorted(Path("poses").glob("*.pose"))]
pose_emb = model.embed_poses(poses, batch_size=32)  # (n, 768) float32
text_emb = model.embed_texts([format_prompt("house"), format_prompt("police")])  # "<en> <ase> house"

scores = pose_emb @ text_emb.T  # what upstream reports
cosine = SignCLIP.normalize(pose_emb) @ SignCLIP.normalize(text_emb).T

# Long videos: sliding windows, each up to 256 frames, each normalized on its own
window_emb, spans = model.embed_windows(poses[0], window_frames=16, stride=4)
```

`embed_windows` normalizes each window by its own shoulders by default (`normalization="window"`), as every training clip was. `normalization="video"` normalizes the whole video once and is faster, but then each window depends on where the signer stands on average over the whole video.

Poses must be MediaPipe Holistic (`POSE_LANDMARKS`, `FACE_LANDMARKS`, both hands), as made by `video_to_pose --format mediapipe`. Preprocessing follows upstream `demo_sign.py`: 128 face-contour points, shoulder normalization, legs zeroed, 609 features per frame. Embeddings are not L2-normalized.

From the shell:

```bash
signclip embed-poses models/signclip-asl poses/*.pose -o pose_emb.npz
signclip embed-texts models/signclip-asl house police --signed ase -o text_emb.npz
```

## Differences from upstream

- **Batches are masked correctly.** Upstream `demo_sign.embed_pose` zero-pads a batch to its longest pose but does not mask the padding, so shorter poses get different embeddings in a batch than alone (up to 2.2 to 3.0 absolute difference on `house.pose` slices). Here padding is masked and batch results equal single results.
- **Long poses are an explicit choice.** Upstream asserts on poses over 256 frames (or truncates in some scripts). Here `long_poses="error"` (default) or `"truncate"`, or use `embed_windows`.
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

## Credits and citation

SignCLIP and its weights are by Zifan Jiang, Gerard Sant, Amit Moryossef, Mathias Müller, Rico Sennrich and Sarah Ebling (University of Zurich). If you use this package or the converted weights, credit them and cite their paper:

```bibtex
@inproceedings{jiang-etal-2024-signclip,
    title = "{S}ign{CLIP}: Connecting Text and Sign Language by Contrastive Learning",
    author = "Jiang, Zifan  and Sant, Gerard  and Moryossef, Amit  and M{\"u}ller, Mathias  and Sennrich, Rico  and Ebling, Sarah",
    booktitle = "Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing",
    year = "2024",
    address = "Miami, Florida, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.emnlp-main.518/",
    doi = "10.18653/v1/2024.emnlp-main.518",
    pages = "9171--9193",
}
```

The model code is ported from [J22Melody/fairseq `examples/MMPT`](https://github.com/J22Melody/fairseq/tree/main/examples/MMPT), itself based on Facebook's VideoCLIP (MIT). `tests/data/house.pose` comes from that repository.
