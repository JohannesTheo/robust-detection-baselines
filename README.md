# robust-detection-baselines

[![Paper (TMLR)](https://img.shields.io/badge/TMLR-OpenReview-b31b1b.svg)](https://openreview.net/forum?id=M2Kw5EHTsC)
[![License: Apache-2.0](https://img.shields.io/badge/Code%20License-Apache--2.0%20%2B%20Third--Party-blue.svg)](licenses/THIRD_PARTY.md)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model%20Zoo-ffd21e.svg)](https://huggingface.co/JohannesTheo/robust-detection-baselines)
[![Weights & Biases](https://img.shields.io/badge/W%26B-Benchmark%20Logs-FFBE00.svg)](https://wandb.ai/theodoridis/robust-detection-baselines)

Official codebase for the paper **"Robustness and Out-of-Distribution Generalization in Object Detection and Instance Segmentation Models"** [TMLR 2026].

[Overview](#overview) · [Model Zoo](#model-zoo) · [Installation](#installation) · [Datasets](#datasets) · [Usage](#usage) · [Features](#features) · [License & Attribution](#license--attribution) · [Citation](#citation)

---

## Overview

This repository provides improved and aligned baselines for object detection and instance segmentation. Each model is trained on MS-COCO and evaluated on MS-COCO val2017, SAMA-COCO, COCO-ReM. In addition, each model is evaluated on 4 robustness and ood benchmarks: NAO, COCO-O, COCO-C, and OCS-COCO (including Boundary-IoU and TIDE error breakdowns).

The core package, `robdet`, extends MMDetection 3, supports Detectron2 evaluation, and integrates many external methods not included in MMDetection 3 or other popular libraries such as `timm`. For a complete feature list see [Features](#features).

> [!NOTE]
> All models, experiments, and core code were ported and implemented manually. Codebase cleanup, documentation, and license/attribution compilation for the public release were assisted by an LLM and reviewed by the authors.

---

## Model Zoo

- **[Weights & Biases](https://wandb.ai/theodoridis/robust-detection-baselines):** All 298 training and evaluation runs (public logs, curves, and full metric breakdowns).
- **[Hugging Face](https://huggingface.co/JohannesTheo/robust-detection-baselines):** Pretrained `.safetensors` checkpoints (76 Backbone & Framework models live; Scale & Ablations following).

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

*All scores follow the main paper tables under the shortest-edge 800 resize protocol (`1333×800`, logged as `val.se_800`, 0–100 scale): AP<sup>b</sup>/AP<sup>m</sup>/AP<sup>o</sup> = bbox / mask / boundary AP; NAO w/o = without OOD images; ER = effective robustness; OCS-obj = OCS-COCO stylized objects (feature space).*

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
