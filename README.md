# robust-detection-baselines

[![Paper (TMLR)](https://img.shields.io/badge/TMLR-OpenReview-b31b1b.svg)](https://openreview.net/forum?id=M2Kw5EHTsC)
[![arXiv](https://img.shields.io/badge/arXiv-2612.22626-b31b1b.svg)](https://arxiv.org/abs/2612.22626)
[![License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0%20%2B%20Third--Party-blue.svg)](licenses/THIRD_PARTY.md)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model%20Zoo-ffd21e.svg)](https://huggingface.co/JohannesTheo/robust-detection-baselines)
[![Weights & Biases](https://img.shields.io/badge/W%26B-Benchmark%20Logs-FFBE00.svg)](https://wandb.ai/theodoridis/robust-detection-baselines)

Official codebase for the paper **"Robustness and Out-of-Distribution Generalization in Object Detection and Instance Segmentation Models"** [TMLR 2026].

[Overview](#overview) · [Model Zoo](#model-zoo) · [Installation](#installation) · [Datasets](#datasets) · [Usage](#usage) · [Features](#features) · [License & Attribution](#license--attribution) · [Citation](#citation)

![COCO Annotation Comparison](assets/figures/coco_annotations.jpg)

---

## Overview

This repository provides improved and aligned baselines for object detection and instance segmentation. Each model is trained on MS-COCO and evaluated on MS-COCO val2017, SAMA-COCO, and COCO-ReM. In addition, each model is evaluated on 4 robustness and OOD benchmarks: NAO, COCO-O, COCO-C, and OCS-COCO (including Boundary-IoU and TIDE error breakdowns).

The core package, `robdet`, extends MMDetection 3, supports Detectron2 evaluation, and integrates many external methods not included in MMDetection 3 or other popular libraries such as `timm`. For a complete feature list see [Features](#features).

![Robustness and Out-of-Distribution Benchmarks](assets/figures/ood_datasets.jpg)

> [!NOTE]
> Every model in this repository has full evaluation metrics across **3 COCO `val2017` annotation sets** and **4 robustness & OOD datasets** (including Boundary-IoU and TIDE error breakdowns):
> - **Annotations (`val2017`):** MS-COCO, SAMA-COCO, COCO-ReM
> - **Robustness & OOD datasets:** NAO (with & without OOD images), COCO-O (6 natural shift domains), COCO-C (15 corruptions × 5 severities), OCS-COCO (stylized full image, objects, and background)
>
> The Model Zoo tables below show the main paper metrics; complete results (including SAMA-COCO, COCO-ReM, per-domain COCO-O, and complexity/licensing metadata) are available in [`robdet/hub/manifest.json`](robdet/hub/manifest.json), embedded in each `.safetensors` header, and logged on [Weights & Biases](https://wandb.ai/theodoridis/robust-detection-baselines).

---

<a id="model-zoo"></a>

## Model Zoo (275 models)

[![Weights & Biases Benchmark Banner](assets/wandb_banner.png)](https://wandb.ai/theodoridis/robust-detection-baselines)

- **[Weights & Biases](https://wandb.ai/theodoridis/robust-detection-baselines):** All training and evaluation runs (public logs, curves, and full metric breakdowns).
- **[Hugging Face](https://huggingface.co/JohannesTheo/robust-detection-baselines):** Pretrained `.safetensors` checkpoints (275 models live across Backbones, Frameworks, Scale, Combinations, Ablations & Additional Exploratory Models).

### Backbone Exploration (Mask R-CNN + Backbone)

| W&B | HF | Backbone | MS-COCO<br>AP<sup>b</sup> | MS-COCO<br>AP<sup>m</sup> | MS-COCO<br>AP<sup>o</sup> | NAO<br>AP<sup>b</sup> | NAO<br>w/o | COCO-O<br>AP<sup>b</sup> | COCO-O<br>ER | COCO-C<br>mPC | COCO-C<br>rPC | OCS-obj<br>mPC | OCS-obj<br>rPC | Config |
|:---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/1o44rchh) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/backbone_exploration/mask_rcnn_transnext_t_fpn_tx_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp.safetensors) | **TransNeXt-T** | **52.1** | **46.5** | **31.1** | 22.9 | 32.2 | **31.8** | **8.4** | **36.7** | 70.5 | **37.1** | 71.3 | [cfg](configs/models/mask_rcnn/mask_rcnn_transnext_t_fpn.py) |
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/0o1z83wx) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/backbone_exploration/mask_rcnn_dat++_t_fpn_tc_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp.safetensors) | **DAT-T++** | 50.8 | 45.5 | 30.2 | **23.5** | 32.9 | 30.6 | 7.8 | 36.2 | **71.3** | 36.1 | 71.1 | [cfg](configs/models/mask_rcnn/mask_rcnn_dat++_t_fpn.py) |
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/9p2lnnks) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/backbone_exploration/mask_rcnn_biformer_s_sbn_fpn_bi_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp.safetensors) | **BiFormer-S** | 50.7 | 45.5 | 30.0 | 22.5 | **33.9** | 30.5 | 7.6 | 35.2 | 69.4 | 36.6 | **72.1** | [cfg](configs/models/mask_rcnn/mask_rcnn_biformer_s_sbn_fpn.py) |
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/6ti274u6) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/baseline_exploration/mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x.safetensors) | **ResNet-50** *(Baseline)* | 44.3 | 40.6 | 25.9 | 22.3 | 29.4 | 19.0 | -1.0 | 23.2 | 52.4 | 25.4 | 57.4 | [cfg](configs/models/mask_rcnn/mask_rcnn_r50_sbn_fpn.py) |

→ [Complete Backbone Exploration table (44 backbones)](model_zoo/backbones.md)

### Framework Exploration (Framework + ResNet-50)

| W&B | HF | Framework | MS-COCO<br>AP<sup>b</sup> | MS-COCO<br>AP<sup>m</sup> | MS-COCO<br>AP<sup>o</sup> | NAO<br>AP<sup>b</sup> | NAO<br>w/o | COCO-O<br>AP<sup>b</sup> | COCO-O<br>ER | COCO-C<br>mPC | COCO-C<br>rPC | OCS-obj<br>mPC | OCS-obj<br>rPC | Config |
|:---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/eo2as2fr) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/framework_exploration/ddq_detr_5s_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x.safetensors) | **DDQ-DETR** | **54.4** | — | — | **26.5** | **36.3** | **26.3** | **1.8** | **32.0** | **58.7** | **33.8** | **62.0** | [cfg](configs/models/ddq/ddq_detr_5s_r50_sbn_cm.py) |
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/edw8tqv3) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/framework_exploration/align_detr_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x.safetensors) | **Align-DETR** | 53.8 | — | — | 24.6 | 34.5 | 25.2 | 1.0 | 31.4 | 58.5 | 33.3 | 61.9 | [cfg](configs/models/align_detr/align_detr_r50_sbn_cm.py) |
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/owtey2xl) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/framework_exploration/co_detr_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x.safetensors) | **Co-DETR** | 53.7 | — | — | 25.2 | 35.1 | 24.5 | 0.3 | 31.3 | 58.2 | 32.8 | 61.0 | [cfg](configs/models/co_detr/co_detr_r50_sbn_cm.py) |
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/6ti274u6) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/baseline_exploration/mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x.safetensors) | **Mask R-CNN** *(Baseline)* | 44.3 | 40.6 | 25.9 | 22.3 | 29.4 | 19.0 | -1.0 | 23.2 | 52.4 | 25.4 | 57.4 | [cfg](configs/models/mask_rcnn/mask_rcnn_r50_sbn_fpn.py) |

→ [Complete Framework Exploration table (33 frameworks)](model_zoo/frameworks.md)

### Scale Exploration (Mask R-CNN + Scaled Backbones)

| W&B | HF | Backbone | MS-COCO<br>AP<sup>b</sup> | MS-COCO<br>AP<sup>m</sup> | MS-COCO<br>AP<sup>o</sup> | NAO<br>AP<sup>b</sup> | NAO<br>w/o | COCO-O<br>AP<sup>b</sup> | COCO-O<br>ER | COCO-C<br>mPC | COCO-C<br>rPC | OCS-obj<br>mPC | OCS-obj<br>rPC | Config |
|:---:|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/e9y753fu) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/scale_exploration/mask_rcnn_vitdet_l_sfp_fb_mae_ms_coco_0_0_0_lsj_swin_mm_3x_amp.safetensors) | **ViTDet-L** | **53.8** | **47.9** | **32.4** | **26.5** | **37.9** | 30.6 | 6.4 | **38.0** | 70.7 | 36.1 | 67.2 | [cfg](configs/models/mask_rcnn/mask_rcnn_vitdet_l_sfp.py) |
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/u79v8din) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/scale_exploration/mask_rcnn_mvit_v2_l_fpn_fb_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp.safetensors) | **MViT-v2-L** | 53.5 | 47.5 | 32.0 | **26.5** | 36.9 | 32.1 | 8.0 | 37.5 | 70.0 | **37.6** | **70.2** | [cfg](configs/models/mask_rcnn/mask_rcnn_mvit_v2_l_fpn.py) |
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/yy6c16o3) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/scale_exploration/mask_rcnn_transnext_b_fpn_tx_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp.safetensors) | **TransNeXt-B** | 53.5 | 47.5 | 32.3 | 24.6 | 36.2 | **32.5** | **8.5** | **38.0** | **71.1** | 37.2 | 69.6 | [cfg](configs/models/mask_rcnn/mask_rcnn_transnext_b_fpn.py) |
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/6ti274u6) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/baseline_exploration/mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x.safetensors) | **ResNet-50** *(Baseline)* | 44.3 | 40.6 | 25.9 | 22.3 | 29.4 | 19.0 | -1.0 | 23.2 | 52.4 | 25.4 | 57.4 | [cfg](configs/models/mask_rcnn/mask_rcnn_r50_sbn_fpn.py) |

→ [Complete Scale Exploration table (28 models)](model_zoo/scale.md)

### Backbone × Framework Combinations (5×5 Grid, 1x) + Align-DETR TransNeXt-B (3x)

| W&B | HF | Backbone | Framework | Sched | MS-COCO<br>AP<sup>b</sup> | MS-COCO<br>AP<sup>m</sup> | MS-COCO<br>AP<sup>o</sup> | NAO<br>AP<sup>b</sup> | NAO<br>w/o | COCO-O<br>AP<sup>b</sup> | COCO-O<br>ER | COCO-C<br>mPC | COCO-C<br>rPC | OCS-obj<br>mPC | OCS-obj<br>rPC | Config |
|:---:|:---:|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/lg7oq3nt) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/scale_exploration/align_detr_transnext_b_cm_tx_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x.safetensors) | **TransNeXt-B** | **Align-DETR** | **3x** | **59.0** | — | — | 28.6 | 43.1 | **42.2** | **15.6** | **44.3** | **75.1** | **41.2** | **69.9** | [cfg](configs/models/align_detr/align_detr_transnext_b_cm.py) |
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/vhiy0lxo) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/scale_exploration/align_detr_transnext_b_cm_tx_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x.safetensors) | **TransNeXt-B** | **Align-DETR** | 1x | 56.0 | — | — | 30.5 | 42.0 | 39.4 | 14.2 | 41.8 | 74.6 | 38.5 | 68.8 | [cfg](configs/models/align_detr/align_detr_transnext_b_cm.py) |
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/d1p3oovc) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/scale_exploration/ddq_detr_5ds_transnext_b_cm_tx_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x.safetensors) | **TransNeXt-B** | **DDQ-DETR** | 1x | 55.6 | — | — | **32.1** | **44.0** | 39.3 | 14.2 | 41.5 | 74.7 | 38.2 | 68.8 | [cfg](configs/models/ddq/ddq_detr_5ds_transnext_b_cm.py) |
| [run](https://wandb.ai/theodoridis/robust-detection-baselines/runs/829slt4z) | [ckpt](https://huggingface.co/JohannesTheo/robust-detection-baselines/blob/main/checkpoints/scale_exploration/mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_1x.safetensors) | **ResNet-50** | **Mask R-CNN** *(1x Baseline)* | 1x | 41.1 | 37.9 | 23.4 | 20.9 | 26.7 | 17.4 | -1.0 | 22.1 | 53.9 | 23.2 | 56.5 | [cfg](configs/models/mask_rcnn/mask_rcnn_r50_sbn_fpn.py) |

→ [Complete Backbone × Framework Combinations table (26 models)](model_zoo/combinations.md)

### Ablations & Additional Studies

- **[Hyperparameter & Baseline Search (38 models)](model_zoo/hyperparams.md)** — ResNet-50 recipe ablations (schedules, augmentations, normalization, initializations)
- **[Multi-Seed Variance / Noise Exploration (35 models)](model_zoo/noise.md)** — 5-seed runs across 5 Mask R-CNN backbones and 3 detection frameworks
- **[Normalization (BN / FrozenBN / SyncBN) (9 models)](model_zoo/normalization.md)** — batch normalization ablations across backbones
- **[Window Size & Receptive Field (9 models)](model_zoo/window.md)** — HorNet, MaxViT, FocalNet, and Swin-v2 receptive-field ablations
- **[Query & Feature-Scale Ablations (15 models)](model_zoo/query.md)** — default vs. 5-scale / 900-query comparisons for query-based detectors
- **[Neck & Feature-Pyramid Ablations (17 models)](model_zoo/neck.md)** — SFP vs. FPN comparisons for plain ViT, Vim, and Robust-ResNet backbones
- **[Training Micro-Ablations: DropPath & LLRD (56 models)](model_zoo/micro_ablations.md)** — separate tables for DropPath sweeps, LLRD sweeps, and LLRD on/off control pairs
- **[Additional Exploratory Models — Not in Paper (17 models)](model_zoo/additional.md)** — auxiliary runs trained alongside the main benchmark (not included in the paper tables)

*All scores follow the main paper tables under the shortest-edge 800 resize protocol (`1333×800`, logged as `val.se_800`, 0–100 scale): AP<sup>b</sup>/AP<sup>m</sup>/AP<sup>o</sup> = bbox / mask / boundary AP; NAO w/o = without OOD images; ER = effective robustness; OCS-obj = OCS-COCO stylized objects (feature space). Additional metrics (SAMA-COCO, COCO-ReM, per-domain COCO-O, full COCO-C / OCS-COCO) and complexity/licensing metadata are available in [`robdet/hub/manifest.json`](robdet/hub/manifest.json), `.safetensors` headers, and W&B.*

---

## Installation

### 1. Standard Install (39/44 backbones, all 33 frameworks)

```bash
uv venv --python 3.11 --python-preference only-managed --prompt rdb .venv
source .venv/bin/activate

uv pip install --torch-backend=cu121 -r env/requirements.txt
uv pip install --torch-backend=cu121 -r env/requirements-extra.txt
```

> [!NOTE]
> Reference stack: `x86_64` Linux, Python 3.11, PyTorch `2.4.0+cu121`, NVIDIA `sm_70`–`sm_90` (CUDA 12.1+ driver), [`uv`](https://docs.astral.sh/uv/), `git`, and `g++`. Pinned forks of `mmdet`, `detectron2`, `boundary-iou`, `tidecv`, and `faster-coco-eval` are installed automatically for easier setup. Support for newer GPU architectures (e.g., Blackwell) is coming soon.

### 2. Custom CUDA Ops (TransNeXt, InternImage, VMamba, MSVMamba, VRWKV)

Requires a user-provided CUDA 12.x toolkit (`nvcc` on `PATH` / `CUDA_HOME`) and C/C++ compiler (`gcc`/`g++` ≤ 13) on a GPU node:

```bash
uv pip install --torch-backend=cu121 --no-build-isolation -r env/requirements-cuda-ops.txt
```

<details>
<summary>Verify Installation</summary>

Standard install:
```bash
python -c "
import torch, torchvision, numpy, mmcv, mmengine, mmpretrain, mmdet, detectron2, timm, wandb
import boundary_iou.utils, boundary_iou.coco_instance_api, tidecv, faster_coco_eval, imagecorruptions
import safetensors, huggingface_hub, fairscale, gdown
import natten, causal_conv1d_cuda, selective_scan_cuda, mamba_ssm, transformers
from mmcv.ops.multi_scale_deform_attn import MultiScaleDeformableAttnFunction
import robdet.engine
print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'available:', torch.cuda.is_available())
print('mmcv:', mmcv.__version__, 'mmdet:', mmdet.__version__, 'mmpretrain:', mmpretrain.__version__)
print('numpy:', numpy.__version__, 'timm:', timm.__version__, 'natten:', natten.__version__)
assert torch.__version__.startswith('2.4.0') and torch.version.cuda == '12.1'
assert numpy.__version__.startswith('1.')
assert torch.cuda.is_available(), 'CUDA not available'
print('Standard install OK')
"
```

With custom CUDA ops (`env/requirements-cuda-ops.txt`):
```bash
python -c "
import swattention, DCNv3, selective_scan_cuda_oflex, bi_wkv
print('Custom CUDA ops OK')
"
```
</details>

---

## Datasets

![Benchmark Dataset Statistics](assets/figures/datasets_stats.png)

- **MS-COCO 2017:** [cocodataset.org](https://cocodataset.org/#download)
- **SAMA-COCO** *(optional)*: [sama.com/sama-coco-dataset](https://www.sama.com/sama-coco-dataset) — after downloading `sama-coco-val.zip` and `sama-coco-train.zip`, merge with `python tools/merge_sama_coco.py --dir /path/to/datasets/sama-coco`
- **COCO-ReM** *(optional)*: [cocorem.xyz](https://cocorem.xyz)
- **NAO** *(optional)*: [arXiv:2111.04204](https://arxiv.org/abs/2111.04204)
- **COCO-O** *(optional)*: [alibaba/easyrobust](https://github.com/alibaba/easyrobust/tree/main/benchmarks/coco_o)
- **OCS-COCO** *(optional)*: [JohannesTheo/trapped-in-texture-bias](https://github.com/JohannesTheo/trapped-in-texture-bias) ([Google Drive](https://drive.google.com/drive/folders/1NNX8oaxr--PUUYdH7pfJiNwkQ9zGkY0E))
- **COCO-C** *(optional)*: generated on the fly via `imagecorruptions` (no disk data required)

Place datasets under the root passed to `--data-root /path/to/datasets`:

```text
datasets/
├── coco/          # annotations/instances_{train,val}2017.json, train2017/, val2017/
├── sama-coco/     # annotations/ (merged), train2017/, val2017/ (symlinked from coco/)
├── coco-rem/      # annotations/instances_{train,val}rem.json, train2017/, val2017/ (symlinked)
├── nao/           # annotations/instances_all.json, images/
├── ood_coco/      # {sketch,weather,cartoon,painting,tattoo,handmake}/{annotations/,val2017/}
└── ocs-coco/      # {stylized_coco,stylized_coco_objects,stylized_coco_background}/{annotations/,feature_space/{0.0..1.0}/}
```

---

## Usage

`train.py` composes modular configs from `configs/` (`--model`, `--dataset`, `--dataloader`, `--train-pipeline`, `--test-pipeline`, `--schedule`) and resolves pretrained backbone weights via [`configs/weights_registry.py`](configs/weights_registry.py).

### Training (Mask R-CNN ResNet-50, 3x LSJ on 8 GPUs)

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=8 train.py \
    --launcher pytorch \
    --data-root /path/to/datasets \
    --model mask_rcnn/mask_rcnn_r50_sbn_fpn.py \
    --model-backbone-weights mmdet.resnet50.tv2_in1k \
    --dataset ms_coco.py \
    --dataloader dataloader.py \
    --train-pipeline train_lsj.py \
    --test-pipeline test_se_800.py \
    --schedule swin_mm_3x.py \
    --seed 0 --sampler-seed 0 --data-seed 0 \
    --extra-datasets nao coco-o
```

Add `--amp` for mixed-precision training and `--wandb-entity <entity> --wandb-project <project>` for W&B logging.

### Evaluation (`--val-only`)

Load any registered checkpoint directly via `hf://<run_name>` (or pass a local `.safetensors` path):

```bash
torchrun --standalone --nnodes=1 --nproc-per-node=8 train.py \
    --launcher pytorch \
    --data-root /path/to/datasets \
    --model ddq/ddq_detr_5s_r50_sbn_cm.py \
    --dataset ms_coco.py \
    --dataloader dataloader.py \
    --train-pipeline train_lsj.py \
    --test-pipeline test_se_800.py \
    --schedule swin_mm_3x.py \
    --val-only \
    --model-weights hf://ddq_detr_5s_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x \
    --extra-datasets nao coco-o
```

- **Browse registered models in Python:** `from robdet.hub import list_models, get_model_info` (see [`robdet/hub/manifest.json`](robdet/hub/manifest.json)).
- **DiffusionDet multi-seed eval:** Pass `--fixed-val-seed 0` (and repeat for `1`, `2`) to average across 3 fixed proposal seeds.
- **Skip the 5k train-split eval:** Append `--cfg-options val_cfg.train_val_dataloader=None test_cfg.train_val_dataloader=None`.

> [!NOTE]
> **Reproducing the evaluation bugs from the paper:** Standalone notebooks, cached predictions, and annotations for reproducing the ViTDet-H and SOLO v2 evaluation bugs discussed in the paper are provided in the companion [evaluation bugs repository](https://github.com/tmlrsubmission10704-authors/tmlr.submission.10704/tree/main/evaluation_bugs) *(uses Git LFS)*.

---

## Features

Key additions over standard MMDetection 3:

- **Modular CLI configs:** Compose `--model`, `--dataset`, `--dataloader`, `--train-pipeline`, `--test-pipeline`, and `--schedule` via `train.py` without duplicating full configs.
- **Unified weight registry:** Load pretrained backbones across OpenMMLab, `timm`, Detectron2, and upstream URLs via [`configs/weights_registry.py`](configs/weights_registry.py).
- **Multi-dataset OOD & robustness eval:** Evaluate MS-COCO, SAMA-COCO, COCO-ReM, NAO / NAO w/o, COCO-O, on-the-fly COCO-C, and OCS-COCO in one run.
- **Parallel COCO, Boundary-IoU & TIDE metrics:** Multi-process evaluation (`--num-eval-workers`) for fast scoring with Boundary-IoU and TIDE error breakdowns.
- **Detectron2 interoperability:** Run and evaluate Detectron2 models (e.g., ViTDet, DiffusionDet, Mask R-CNN v2) inside the same runner and metric pipeline.
- **Expanded model library:** 44 backbones and 33 frameworks (TransNeXt, DAT++, BiFormer, InternImage, VMamba, MSVMamba, VRWKV, ViLDet, DDQ-DETR, Align-DETR, Co-DETR, DETA, and more) under aligned recipes.
- **Safe checkpointing:** Weight-only `.safetensors` loading alongside PyTorch checkpoints.
- **Fine-grained reproducibility:** Independent model, sampler, worker, and eval seeds (`--seed`, `--sampler-seed`, `--data-seed`, `--fixed-val-seed`).
- **Complexity profiling:** Built-in parameter, MAC, activation, and latency profiling (`--test-model-complexity`).
- **Cluster ergonomics & logging:** Epoch-bounded training (`--stop-after-epoch`) and structured W&B metric logging.

---

## License & Attribution

Original code in this repository is released under the [Apache-2.0 License](LICENSE). It builds on top of [MMDetection](https://github.com/open-mmlab/mmdetection), [MMEngine](https://github.com/open-mmlab/mmengine), [MMPretrain](https://github.com/open-mmlab/mmpretrain), and [Detectron2](https://github.com/facebookresearch/detectron2).

Vendored and ported third-party models retain their original copyright notices and remain subject to their respective upstream licenses — see [`licenses/THIRD_PARTY.md`](licenses/THIRD_PARTY.md) for the complete attribution table, modification summaries, pretrained weight/dataset terms (including CC-BY-NC 4.0 weights for Meta MAE, ConvNeXt-V2, and Hiera), and local copies of non-permissive licenses in [`licenses/`](licenses/) (NVIDIA Source Code License-NC for FAN and GC-ViT, Dual GPL-3.0/Commercial for MPViT, CC-BY-NC 4.0 for DiffusionDet, and Academic 2-Clause BSD/Non-Commercial for AdelaiDet SOLOv2).

---

## Citation

```bibtex
@article{
  theodoridis2026robustness,
  title={Robustness and Out-of-Distribution Generalization in Object Detection and Instance Segmentation Models},
  author={Johannes Theodoridis and Johannes Maucher and Andreas Schilling},
  journal={Transactions on Machine Learning Research},
  issn={2835-8856},
  year={2026},
  url={https://openreview.net/forum?id=M2Kw5EHTsC},
  note={}
}
```
