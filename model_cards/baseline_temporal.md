---
license: mit
library_name: signclip-inference
pipeline_tag: feature-extraction
language:
- multilingual
tags:
- sign-language
- pose
- mediapipe
- contrastive-learning
- clip
- signclip
---

# SignCLIP multilingual (baseline_temporal)

The multilingual SignCLIP model pretrained on Spread the Sign (experiment E7.2 in the paper, config `signclip_v1_1/baseline_temporal`), converted to `safetensors` for use without fairseq.

**SignCLIP is by Zifan Jiang, Gerard Sant, Amit Moryossef, Mathias Müller, Rico Sennrich and Sarah Ebling (University of Zurich).** These are their trained weights; only the file format changed. Please cite their paper (below) if you use this model. The original code and checkpoints are at [J22Melody/fairseq `examples/MMPT`](https://github.com/J22Melody/fairseq/tree/main/examples/MMPT). The weights are shared under the MIT license with Zifan Jiang's permission, on the condition that the authors and the original paper are credited.

## What it does

SignCLIP embeds sign language poses and text into one 768-dimensional space, trained contrastively like CLIP. Use it for sign-to-text retrieval, text-to-sign retrieval, and sign-to-sign similarity (for example, searching videos for a sign).

- **Pose tower:** a 12-layer BERT over MediaPipe Holistic poses (body, 128 face-contour points, both hands; 609 features per frame), up to 256 frames.
- **Text tower:** `bert-base-cased`, fine-tuned. Prompts carry language tags, for example `<en> <ase> house` (ASL), `<en> <gsg> house` (DGS), `<de> <sgg> Haus` (Swiss German Sign Language).
- Embeddings are mean-pooled and **not** L2-normalized; the original code scores pairs with a dot product.

## Usage

```bash
pip install "git+https://github.com/cleong110/signclip-inference"
```

```python
from pose_format import Pose
from signclip import SignCLIP, format_prompt

model = SignCLIP.from_pretrained("cdleong/signclip-multilingual")
pose = Pose.read(open("sign.pose", "rb").read())  # MediaPipe Holistic, e.g. from `video_to_pose --format mediapipe`
pose_emb = model.embed_poses([pose])
text_emb = model.embed_texts([format_prompt("house")])
score = pose_emb @ text_emb.T
```

## Training data

Spread the Sign pose data (isolated signs in many sign languages), as described in the paper. See the paper for details, splits and evaluation results.

## Conversion and verification

Converted from the original fairseq checkpoint `baseline_temporal_checkpoint_best.pt` (2,612,374,849 bytes, [Google Drive](https://drive.google.com/file/d/1_B_VZMaLqY1nV6z9AokWU_G6LvOQLZFu/view)) with `signclip convert`. The optimizer state and unused BERT pooler weights were dropped, and the pose tower keeps only the [CLS] and [SEP] rows of its word embeddings, which are the only ones it uses. The SHA-256 of the source checkpoint is recorded in `config.json`.

The converted model reproduces embeddings from the original upstream code (J22Melody/fairseq `a819944`) to within 3.2e-6 for poses and 1e-6 for text, on clips of `house.pose` and ten text prompts. The test data and the script that made it are in the [signclip-inference repository](https://github.com/cleong110/signclip-inference).

## Limitations

- Input must be MediaPipe Holistic poses. Other pose estimators (OpenPose, DWPose) are not supported.
- Trained on inputs of at most 256 frames, which is the default limit. Longer videos need windows (`embed_windows`) or truncation. The limit can be raised (`max_pose_frames` in `config.json`, up to 510 here, as with `max_video_len` upstream), but Zifan Jiang notes that longer inputs are out of distribution and untested.
- Trained on isolated signs: embeddings of continuous signing are out of distribution, and results there should be checked.
- Pose data identifies signers to some extent (body proportions, movement style); handle pose files with the same care as video.

## Citation

```bibtex
@inproceedings{jiang-etal-2024-signclip,
    title = "{S}ign{CLIP}: Connecting Text and Sign Language by Contrastive Learning",
    author = "Jiang, Zifan  and
      Sant, Gerard  and
      Moryossef, Amit  and
      M{\"u}ller, Mathias  and
      Sennrich, Rico  and
      Ebling, Sarah",
    booktitle = "Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing",
    month = nov,
    year = "2024",
    address = "Miami, Florida, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2024.emnlp-main.518/",
    doi = "10.18653/v1/2024.emnlp-main.518",
    pages = "9171--9193",
}
```

## Credits

Model, training and original code: Zifan Jiang and co-authors, University of Zurich. The model code builds on Facebook AI's VideoCLIP (fairseq, MIT). Conversion and the `signclip-inference` package: Claude Opus 5.5 (Anthropic), with Colin Leong.
