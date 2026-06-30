# Routing Entropy for OOD Detection

Official implementation of **Routing Entropy**, an OOD detection method for MoE-Mask2Former, accepted at **ASE 2025**.

> **Important:** This repository includes a **modified Mask2Former** with MoE layers and gating-score export (`Mask2Former/`). Do **not** replace it with the upstream Mask2Former from GitHub — Routing Entropy will not work without these modifications.

When a Mask2Former decoder is equipped with Mixture-of-Experts (MoE) routing, the entropy of expert selection distributions becomes a strong OOD signal. This repository provides everything needed to:

1. Train **MoE-Mask2Former** on CARLA in-distribution data
2. Extract **MoE gating scores** at inference time
3. Compute **Routing Entropy** and evaluate **ID/OOD separability** (AUROC, FPR@TPR95)

---

## Overview

```
Training          Extraction              Evaluation
─────────         ──────────              ──────────
train.py    →     extract_routing_entropy.py    →    evaluate_ood.py
(MoE-Mask2Former) (gating logits per image)         (Routing Entropy + AUROC/FPR95)
```

**Routing Entropy** (image-level):

For each object query token, compute the entropy of the softmax expert routing distribution, then average over all queries in the image. Higher Routing Entropy indicates the sample is more likely OOD.

---

## Repository Structure

```
.
├── Mask2Former/                  # Modified Mask2Former (MoE + gating score export)
├── train.py                      # Train MoE-Mask2Former
├── extract_routing_entropy.py    # Extract gating scores from images
├── evaluate_ood.py               # Evaluate Routing Entropy OOD detection
├── requirements.txt
└── routing_entropy/              # Shared config, dataset, metrics
    ├── config.py
    ├── dataset.py
    └── metrics.py
```

### MoE modifications in `Mask2Former/`

| File | Change |
|------|--------|
| `mask2former/modeling/transformer_decoder/moe_layer.py` | **New** — MoE FFN with top-k routing |
| `mask2former/modeling/transformer_decoder/mask2former_transformer_decoder.py` | MoE FFN at configurable layers; exports `gating_scores_*` at inference |
| `mask2former/maskformer_model.py` | MoE aux loss (training); per-image gating score export (inference) |
| `mask2former/config.py` | MoE config keys |

---

## Installation

### 1. Clone this repository

```bash
git clone <your-repo-url> routing-entropy-ood
cd routing-entropy-ood
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Install Detectron2

Follow the [Detectron2 installation guide](https://github.com/facebookresearch/detectron2/blob/main/INSTALL.md) for your CUDA/PyTorch version. Example:

```bash
pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.0/index.html
```

### 4. Build Mask2Former deformable attention ops

```bash
cd Mask2Former/mask2former/modeling/pixel_decoder/ops
python setup.py build install
cd -
```

### 5. Download dataset

Download the CARLA ID/OOD semantic segmentation dataset used in the paper from Figshare:

**https://doi.org/10.6084/m9.figshare.32833763**

Extract the archive and place the folders under `data/` in the repository root. The expected layout is:

```
data/
├── train_id/
│   ├── rgb/                    # *.jpg
│   └── semantic_segmentation/  # *.png
├── val_id/
│   ├── rgb/
│   └── semantic_segmentation/
├── test_id/
│   ├── rgb/
│   └── semantic_segmentation/
└── <ood_split>/                # e.g., fog_ood/, rain_ood/, night_ood/, …
    ├── rgb/
    └── semantic_segmentation/
```

OOD splits included in the paper experiments: `fog_ood`, `rain_ood`, `night_ood`, `blur_31`, `blur_51`, `noise`, and `cityscapes` (see the Figshare description for details).

---

## Usage

All commands below assume you run from the **repository root** (the directory containing `train.py`).

### Step 1 — Train MoE-Mask2Former

```bash
python train.py --num-gpus 1 --output-dir outputs/train
```

Key hyperparameters are defined in `routing_entropy/config.py` and match the paper:

| Setting | Value |
|---------|-------|
| Decoder layers | 7 |
| MoE at layer | 5 |
| Experts | 8, top-k=2 |
| Training iterations | 30,000 |
| Input size | 576–1024 |

Checkpoint is saved to `outputs/train/model_final.pth`.

### Step 2 — Extract gating scores

```bash
# ID test set
python extract_routing_entropy.py \
    --input-dir data/test_id/rgb \
    --output-dir outputs/metrics \
    --weights outputs/train/model_final.pth

# OOD test set (example: fog)
python extract_routing_entropy.py \
    --input-dir data/fog_ood/rgb \
    --output-dir outputs/metrics \
    --weights outputs/train/model_final.pth
```

Output: `outputs/metrics/routing_entropy_<dataset_name>.pt`

### Step 3 — Evaluate OOD detection

```bash
python evaluate_ood.py \
    --id-metrics outputs/metrics/routing_entropy_test_id.pt \
    --ood-metrics outputs/metrics/routing_entropy_fog_ood.pt \
    --output-dir outputs/eval/fog \
    --show-legend
```

Output:
- Console: AUROC, FPR@TPR95
- `outputs/eval/fog/roc_curve.png`
- `outputs/eval/fog/routing_entropy_distribution.png`
- `outputs/eval/fog/results.txt`

---

## Citation

If you use this code, please cite our ASE 2025 paper:

```bibtex
@inproceedings{lee2025routing,
  title     = {Unseen Data Detection using Routing Entropy in Mixture-of-Experts for Autonomous Vehicles},
  booktitle = {2025 40th IEEE/ACM International Conference on Automated Software Engineering (ASE)},
  year      = {2025},
  pages     = {3866-3870},
  doi       = {10.1109/ASE63991.2025.00332}
}
```

---

## License

This project builds on [Mask2Former](https://github.com/facebookresearch/Mask2Former) (included under `Mask2Former/` with MoE modifications) and [Detectron2](https://github.com/facebookresearch/detectron2). Please refer to `Mask2Former/LICENSE` and Detectron2's license. MoE modifications and Routing Entropy code are provided for research purposes.
