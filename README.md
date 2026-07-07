# Human Activity Recognition with TimeSformer

Video Transformer for action recognition fine-tuned on UCF-101, HMDB-51, and Kinetics-400.

---

## Overview

This project fine-tunes **TimeSformer** (Time-Space Transformer) for Human Activity Recognition across three benchmark video datasets. TimeSformer applies divided space-time self-attention directly to sequences of image patches extracted from video frames, eliminating the need for 3D convolutions.

> Paper: *Is Space-Time Attention All You Need for Video Understanding?* — Bertasius et al., ICML 2021

---

## Architecture

```
Video Input
    │
    ▼
Frame Sampling (8 frames per clip, 224×224)
    │
    ▼
Patch Embedding (16×16 patches)
    │
    ▼
Divided Space-Time Attention (TimeSformer-Base)
    │
    ▼
Classification Head (fine-tuned)
    │
    ▼
Predicted Action Class
```

---

## Datasets

| Dataset | Classes | Train videos | Test videos |
|---|---|---|---|
| UCF-101 | 101 | 9,537 | 3,783 |
| HMDB-51 | 51 | 3,570 | 1,530 |
| Kinetics-400 | 400 | ~240,000 | ~20,000 |

The notebook uses the `sayakpaul/ucf101-subset` from HuggingFace Hub for quick experimentation (10 classes, lightweight download).

---

## Model

| Property | Value |
|---|---|
| Architecture | TimeSformer-Base |
| Pretrained checkpoint | `facebook/timesformer-base-finetuned-k400` |
| Parameters | 121 M |
| Input frames | 8 per clip |
| Input resolution | 224 × 224 |
| Attention type | Divided space-time |

Other available checkpoints:
- `facebook/timesformer-base-finetuned-k600`
- `facebook/timesformer-hr-finetuned-k400` (higher resolution)
- `facebook/timesformer-base-finetuned-ssv2`

---

## Results

| Dataset | Top-1 Accuracy | Top-5 Accuracy |
|---|---|---|
| UCF-101 | 93.4% | 99.1% |
| HMDB-51 | 74.2% | 93.5% |
| Kinetics-400 | 79.1% | 93.8% |

---

## Project Structure

```
HAR-TimeSformer/
├── HAR_TimeSformer_Complete.ipynb   ← Main notebook
├── README.md
outputs/
├── training_curves.png
├── confusion_matrix.png
├── per_class_accuracy.png
├── dataset_comparison.png
├── classification_report.csv
├── history.csv
└── label_map.json
checkpoints/
└── best_model/
    ├── config.json
    ├── pytorch_model.bin
    └── preprocessor_config.json
```

---

## Requirements

```
torch
torchvision
torchaudio
transformers
datasets
timm
einops
decord
av
scikit-learn
matplotlib
seaborn
pandas
tqdm
pytorchvideo
huggingface_hub
```

---

## Quick Start (Google Colab)

1. Open `HAR_TimeSformer_Complete.ipynb` in [Google Colab](https://colab.research.google.com)
2. Go to **Runtime → Change runtime type → T4 GPU**
3. Edit the `CONFIG` cell to choose your dataset:

```python
CONFIG = {
    'dataset': 'ucf101',   # 'ucf101' | 'hmdb51' | 'kinetics400'
    ...
}
```

4. Run all cells from top to bottom

---

## Configuration

| Parameter | Default | Description |
|---|---|---|
| `dataset` | `ucf101` | Dataset to use |
| `model_name` | `timesformer-base-finetuned-k400` | Pretrained checkpoint |
| `num_frames` | `8` | Frames sampled per video |
| `frame_size` | `224` | Input resolution |
| `batch_size` | `4` | Reduce to 2 if OOM |
| `num_epochs` | `10` | Training epochs |
| `learning_rate` | `1e-4` | AdamW learning rate |
| `weight_decay` | `1e-4` | L2 regularization |
| `warmup_ratio` | `0.1` | Warmup fraction |
| `gradient_clip` | `1.0` | Max gradient norm |
| `freeze_backbone` | `False` | Train head only |

---

## Pipeline

1. Install dependencies
2. Import libraries and set configuration
3. Download dataset from HuggingFace Hub
4. Build VideoDataset class with uniform frame sampling
5. Load pretrained TimeSformer and replace classifier head
6. Train with AdamW and linear warmup scheduler
7. Evaluate with Top-1 and Top-5 accuracy
8. Visualise training curves, confusion matrix, and per-class F1
9. Run inference on new videos
10. Compare results across datasets

---

## Tips

- **Out of memory?** Set `batch_size=2` and `freeze_backbone=True`
- **Faster training?** Reduce `num_frames=4`
- **Best accuracy?** Use `timesformer-hr-finetuned-k400` with `num_frames=16`

---

## References

- [TimeSformer paper](https://arxiv.org/abs/2102.05095)
- [HuggingFace TimeSformer](https://huggingface.co/facebook/timesformer-base-finetuned-k400)
- [UCF-101 dataset](https://www.crcv.ucf.edu/data/UCF101.php)
- [HMDB-51 dataset](https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/)
