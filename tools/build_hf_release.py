#!/usr/bin/env python3
"""Build and (optionally) upload the Hugging Face .safetensors release from archived runs.

Note: This release utility was generated with Google Antigravity and reviewed by the authors.

Streams directly from ``<runs_dir>/<run_name>/<run_name>.tar`` (or extracted run directories),
verifies last-epoch ``metrics_<E>.json`` against ``main_results.csv``, converts checkpoints via
``tools/export_safetensors.py``, embeds unified metadata, and generates ``manifest.json``,
``LICENSE``, and the Hugging Face ``README.md`` Model Card.

Examples:
    # 1. Dry-run across archive dirs to verify all 76 archives + Check 0 before converting:
    python tools/build_hf_release.py \\
        --runs-dirs /path/to/main_runs /path/to/ablation_runs \\
        --results-csv /path/to/main_results.csv \\
        --complexities-json /path/to/all_model_complexities.json \\
        --wandb-urls /path/to/wandb_urls.json \\
        --out-dir /path/to/hf_export \\
        --dry-run

    # 2. Smoke-test 2 models first:
    python tools/build_hf_release.py \\
        --runs-dirs /path/to/main_runs /path/to/ablation_runs \\
        --results-csv /path/to/main_results.csv \\
        --complexities-json /path/to/all_model_complexities.json \\
        --wandb-urls /path/to/wandb_urls.json \\
        --out-dir /path/to/hf_smoke \\
        --runs mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x \\
               ddq_detr_5s_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x

    # 3. Upload exported directory to Hugging Face Hub:
    python tools/build_hf_release.py --upload --out-dir /path/to/hf_smoke
"""

import argparse
import csv
from dataclasses import dataclass
import json
import re
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from configs.weights_registry import BACKBONE_WEIGHTS
from export_safetensors import convert_single, fmt_mb, sha256_file
from generate_model_zoo import (
    GITHUB_REPO,
    PAPER_URL,
    build_model_licenses_md,
    generate_hf_card,
    update_github_model_zoo,
)

# ---------------------------------------------------------------------------
# 1. Curated Paper Study Definitions (aligned with paper tables)
# ---------------------------------------------------------------------------

BACKBONE_EXPLORATION: List[Tuple[str, str, str]] = [
    ("mask_rcnn_transnext_t_fpn_tx_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TransNeXt-T", "SL"),
    ("mask_rcnn_dat++_t_fpn_tc_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "DAT-T++", "SL"),
    ("mask_rcnn_biformer_s_sbn_fpn_bi_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "BiFormer-S", "SL"),
    ("mask_rcnn_intern_image_t_fpn_hf_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "InternImage-T", "SL"),
    ("mask_rcnn_moganet_s_sbn_fpn_wl_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "MogaNet-S", "SL"),
    ("mask_rcnn_smt_s_sbn_fpn_smt_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "SMT-S", "SL"),
    ("mask_rcnn_ms_vssm_t_fpn_yh_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "MSVMamba-T", "SL"),
    ("mask_rcnn_vssm_t_fpn_mm_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "VMamba-T", "SL"),
    ("mask_rcnn_cswin_t_fpn_ms_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "CSWin-T", "SL"),
    ("mask_rcnn_fan_small_12_p4_hybrid_sbn_fpn_nv_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "FAN-S-Hybrid", "SL"),
    ("mask_rcnn_hornet_t_gf_fpn_tc_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HorNet-T", "SL"),
    ("mask_rcnn_vit_comer_s_sbn_fpn_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViT-CoMer-S", "SL"),
    ("mask_rcnn_dinat_t_fpn_sl_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "DiNAT-T", "SL"),
    ("mask_rcnn_pvt_v2_b2_fpn_pvt_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "PVT-v2-B2", "SL"),
    ("mask_rcnn_uniformer_s_sbn_fpn_uf_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "UniFormer-S", "SL"),
    ("mask_rcnn_maxvit_t_w28_sbn_fpn_tf_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "MaxViT-T", "SL"),
    ("mask_rcnn_trvdet_s_08_LLRD_sfp_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TrVDet-S (EVA-02)", "MIM+"),
    ("mask_rcnn_caformer_s18_fpn_sa_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_2", "CAFormer-S18", "SL"),
    ("mask_rcnn_mpvit_s_sbn_fpn_ek_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "MPViT-S", "SL"),
    ("mask_rcnn_convformer_s18_fpn_sa_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_2", "ConvFormer-S18", "SL"),
    ("mask_rcnn_nat_t_fpn_sl_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "NAT-T", "SL"),
    ("mask_rcnn_mvit_v2_t_fpn_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "MViT-v2-T", "SL"),
    ("mask_rcnn_deit_adapter_s_sbn_fpn_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViT-Adapter-S", "SL"),
    ("mask_rcnn_gc_vit_t_fpn_nv_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "GC-ViT-T", "SL"),
    ("mask_rcnn_convnext_v2_t_fpn_mm_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ConvNeXt-v2-T", "FCMAE"),
    ("mask_rcnn_focalnet_t_p4_lrf_fpn_ms_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "FocalNet-T", "SL"),
    ("mask_rcnn_hieradet_t_08_LLRD_fpn_fb_mae_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HieraDet-T", "MAE+SL"),
    ("mask_rcnn_slack_t_p4_w7_sbn_fpn_vg_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "SLaK-T", "SL"),
    ("mask_rcnn_vrwkv_adapter_s_sbn_fpn_ogvl_in1k_ms_coco_0_0_0_lsj_p256_swin_mm_3x_amp", "VRWKV-Adapter-S", "SL"),
    ("mask_rcnn_vitdet_s_d3_09_LLRD_sfp_fb_in1k_d3_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S (DeiT III)", "SL"),
    ("mask_rcnn_visformer_s_v2_sbn_fpn_vf_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_1", "VisFormer-v2-S", "SL"),
    ("mask_rcnn_mamba_out_t_fpn_yu_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "MambaOut-T", "SL"),
    ("mask_rcnn_vildet_s_sfp_nx_in1k_ms_coco_0_0_0_lsj_p1024_swin_mm_3x_amp", "ViLDet-S (xLSTM)", "SL"),
    ("mask_rcnn_vitdet_s_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S", "SL"),
    ("mask_rcnn_convnext_t_p4_w7_fpn_mm_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ConvNeXt-T", "SL"),
    ("mask_rcnn_r50_dcnv2_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ResNet-50 + DCNv2", "SL"),
    ("mask_rcnn_swin_v2_t_p4_w8_fpn_ms_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "Swin-v2-T", "SL"),
    ("mask_rcnn_swin_t_p4_w7_fpn_ms_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Swin-T", "SL"),
    ("mask_rcnn_poolformer_v2_s36_fpn_sa_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_1", "PoolFormer-v2-S36", "SL"),
    ("mask_rcnn_robust_resnet_uidw_sbn_fpn_4s_uv_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Robust-ResNet", "SL"),
    ("mask_rcnn_vim_s_sfp_vl_ft_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp_1", "Vim-S", "SL"),
    ("mask_rcnn_poolformer_s24_fpn_sa_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp_1", "PoolFormer-S24", "SL"),
    ("mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "ResNet-50", "SL"),
    ("mask_rcnn_pvt_s_fpn_pvt_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "PVT-S", "SL"),
]

FRAMEWORK_EXPLORATION: List[Tuple[str, str]] = [
    ("ddq_detr_5s_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "DDQ-DETR"),
    ("align_detr_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x", "Align-DETR"),
    ("co_detr_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x", "Co-DETR"),
    ("deta_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x", "DETA"),
    ("dino_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x_amp", "DINO"),
    ("adamixer_300q_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_adamix_mm_3x", "AdaMixer"),
    ("queryinst_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "QueryInst"),
    ("htc_r50_sbn_fpn_tv2_in1k_ms_coco_stuffthings_0_0_0_lsj_swin_mm_3x_amp", "HTC"),
    ("cascade_mask_rcnn_v2_sbn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "Cascade M. R-CNN v2"),
    ("cascade_mask_rcnn_v2s_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Cascade M. R-CNN v2s"),
    ("diffusiondet_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "DiffusionDet"),
    ("deformable_detr++_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p256_swin_mm_3x", "Deformable DETR++"),
    ("cascade_mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Cascade Mask R-CNN"),
    ("atss_r50_sbn_fpn_unihead_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "ATSS + UniHead"),
    ("vfnet_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "VarifocalNet"),
    ("atss_r50_sbn_fpn_dyhead_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "ATSS + DyHead"),
    ("efficientdet_d5_r50_sbn_bifpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "EfficientDet-D5"),
    ("mask2former_r50_sbn_pd_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "Mask2Former"),
    ("sparse_rcnn_300p_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "Sparse R-CNN"),
    ("atss_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "ATSS"),
    ("fcos_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "FCOS"),
    ("mask_rcnn_v2_sbn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "Mask R-CNN v2"),
    ("dynamic_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Dynamic R-CNN"),
    ("mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "Mask R-CNN"),
    ("reppoints_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "RepPoints"),
    ("mask_scoring_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Mask Scoring R-CNN"),
    ("point_rend_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "PointRend"),
    ("foveabox_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "FoveaBox"),
    ("faster_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Faster R-CNN"),
    ("retinanet_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "RetinaNet"),
    ("dab_detr_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "DAB-DETR"),
    ("solo_v2_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "SOLO v2"),
    ("conditional_detr_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "Conditional DETR"),
]

# Appendix Scale Exploration table order (28 Mask R-CNN models, grouped by backbone family)
SCALE_EXPLORATION: List[Tuple[str, str, str]] = [
    ("mask_rcnn_vitdet_l_sfp_fb_mae_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-L", "MAE"),
    ("mask_rcnn_vitdet_b_sfp_fb_mae_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-B", "MAE"),
    ("mask_rcnn_vitdet_s_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S", "SL"),
    ("mask_rcnn_mvit_v2_l_fpn_fb_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "MViT-v2-L", "IN21K"),
    ("mask_rcnn_mvit_v2_b_fpn_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "MViT-v2-B", "SL"),
    ("mask_rcnn_mvit_v2_t_fpn_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "MViT-v2-T", "SL"),
    ("mask_rcnn_transnext_b_fpn_tx_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TransNeXt-B", "SL"),
    ("mask_rcnn_transnext_t_fpn_tx_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TransNeXt-T", "SL"),
    ("mask_rcnn_convnext_v2_l_fpn_mm_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ConvNeXt-v2-L", "FCMAE"),
    ("mask_rcnn_convnext_v2_b_fpn_mm_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ConvNeXt-v2-B", "FCMAE"),
    ("mask_rcnn_convnext_v2_t_fpn_mm_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ConvNeXt-v2-T", "FCMAE"),
    ("mask_rcnn_smt_l_sbn_fpn_smt_in22k_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "SMT-L", "IN21K"),
    ("mask_rcnn_smt_s_sbn_fpn_smt_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "SMT-S", "SL"),
    ("mask_rcnn_biformer_b_sbn_fpn_bi_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "BiFormer-B", "SL"),
    ("mask_rcnn_biformer_s_sbn_fpn_bi_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "BiFormer-S", "SL"),
    ("mask_rcnn_vssm_b_fpn_mm_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "VMamba-B", "SL"),
    ("mask_rcnn_vssm_t_fpn_mm_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "VMamba-T", "SL"),
    ("mask_rcnn_intern_image_b_fpn_hf_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "InternImage-B", "SL"),
    ("mask_rcnn_intern_image_t_fpn_hf_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "InternImage-T", "SL"),
    ("mask_rcnn_cswin_b_fpn_ms_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "CSWin-B", "SL"),
    ("mask_rcnn_cswin_t_fpn_ms_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "CSWin-T", "SL"),
    ("mask_rcnn_caformer_b36_fpn_sa_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x_amp", "CAFormer-B36", "SL"),
    ("mask_rcnn_caformer_s18_fpn_sa_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_2", "CAFormer-S18", "SL"),
    ("mask_rcnn_maxvit_s_w28_sbn_fpn_tf_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "MaxViT-S", "SL"),
    ("mask_rcnn_maxvit_t_w28_sbn_fpn_tf_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "MaxViT-T", "SL"),
    ("mask_rcnn_r152_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "ResNet-152", "SL"),
    ("mask_rcnn_r101_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "ResNet-101", "SL"),
    ("mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "ResNet-50", "SL"),
]

# 5x5 Backbone x Framework grid (1x LSJ) + 3x Align-DETR + TransNeXt-B, grouped by backbone
BACKBONE_X_FRAMEWORK: List[Tuple[str, str, str, str]] = [
    ("align_detr_transnext_b_cm_tx_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x", "TransNeXt-B", "Align-DETR", "3x"),
    ("align_detr_transnext_b_cm_tx_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "TransNeXt-B", "Align-DETR", "1x"),
    ("ddq_detr_5ds_transnext_b_cm_tx_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "TransNeXt-B", "DDQ-DETR", "1x"),
    ("deta_transnext_b_cm_tx_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "TransNeXt-B", "DETA", "1x"),
    ("mask_rcnn_transnext_b_fpn_tx_in1k_ms_coco_0_0_0_lsj_swin_mm_1x_amp", "TransNeXt-B", "Mask R-CNN", "1x"),
    ("diffusiondet_transnext_b_fpn_tx_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "TransNeXt-B", "DiffusionDet", "1x"),
    ("align_detr_5ds_caformer_b36_cm_sa_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "CAFormer-B36", "Align-DETR", "1x"),
    ("ddq_detr_5ds_caformer_b36_cm_sa_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "CAFormer-B36", "DDQ-DETR", "1x"),
    ("deta_caformer_b36_cm_sa_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "CAFormer-B36", "DETA", "1x"),
    ("diffusiondet_caformer_b36_fpn_sa_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "CAFormer-B36", "DiffusionDet", "1x"),
    ("mask_rcnn_caformer_b36_fpn_sa_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x_amp", "CAFormer-B36", "Mask R-CNN", "1x"),
    ("align_detr_5ds_cswin_b_cm_ms_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "CSWin-B", "Align-DETR", "1x"),
    ("ddq_detr_5ds_cswin_b_cm_ms_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "CSWin-B", "DDQ-DETR", "1x"),
    ("deta_cswin_b_cm_ms_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "CSWin-B", "DETA", "1x"),
    ("mask_rcnn_cswin_b_fpn_ms_in1k_ms_coco_0_0_0_lsj_swin_mm_1x_amp", "CSWin-B", "Mask R-CNN", "1x"),
    ("diffusiondet_cswin_b_fpn_ms_in1k_ms_coco_0_0_0_lsj_swin_mm_1x", "CSWin-B", "DiffusionDet", "1x"),
    ("ddq_detr_5ds_biformer_s_sbn_cm_bi_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "BiFormer-S", "DDQ-DETR", "1x"),
    ("align_detr_5ds_biformer_s_sbn_cm_bi_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "BiFormer-S", "Align-DETR", "1x"),
    ("deta_biformer_s_sbn_cm_bi_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "BiFormer-S", "DETA", "1x"),
    ("mask_rcnn_biformer_s_sbn_fpn_bi_in1k_ms_coco_0_0_0_lsj_swin_mm_1x_amp", "BiFormer-S", "Mask R-CNN", "1x"),
    ("diffusiondet_biformer_s_sbn_fpn_bi_in1k_ms_coco_0_0_0_lsj_swin_mm_1x", "BiFormer-S", "DiffusionDet", "1x"),
    ("ddq_detr_5ds_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_1x", "ResNet-50", "DDQ-DETR", "1x"),
    ("align_detr_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "ResNet-50", "Align-DETR", "1x"),
    ("deta_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_1x", "ResNet-50", "DETA", "1x"),
    ("diffusiondet_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_1x", "ResNet-50", "DiffusionDet", "1x"),
    ("mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_1x", "ResNet-50", "Mask R-CNN", "1x"),
]

# --- Round 3: 7 Curated Ablation Studies ---

HYPERPARAMETER_SEARCH: List[str] = [
    "mask_rcnn_r50_fpn_tv2_in1k_ms_coco_0_0_0_hflip_rcnn_mm_3x_1",
    "mask_rcnn_r50_fpn_tv2_in1k_ms_coco_0_0_0_lsj_rcnn_mm_3x_1",
    "mask_rcnn_r50_fpn_tv2_in1k_ms_coco_0_0_0_lsj_rcnn_mm_3x_amp_1",
    "mask_rcnn_r50_fpn_tv2_in1k_ms_coco_0_0_0_ms_detr_rcnn_mm_3x_1",
    "mask_rcnn_r50_fpn_tv2_in1k_ms_coco_0_0_0_ms_mm_rcnn_mm_3x_1",
    "mask_rcnn_r50_fbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x",
    "mask_rcnn_r50_fpn_random_ms_coco_0_0_0_lsj_swin_mm_3x",
    "mask_rcnn_r50_fpn_tv1_in1k_ms_coco_0_0_0_lsj_swin_mm_3x",
    "mask_rcnn_r50_fpn_tv2_in1k_ms_coco_0_0_0_hflip_swin_mm_3x",
    "mask_rcnn_r50_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x",
    "mask_rcnn_r50_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp",
    "mask_rcnn_r50_fpn_tv2_in1k_ms_coco_0_0_0_ms_detr_swin_mm_3x",
    "mask_rcnn_r50_fpn_tv2_in1k_ms_coco_0_0_0_ms_mm_swin_mm_3x",
    "mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x",
    "mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp",
    "mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_1_0_0_lsj_swin_mm_3x",
    "mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_2_0_0_lsj_swin_mm_3x",
    "mask_rcnn_r50_fpn_tv1_in1k_ms_coco_0_0_0_hflip_rcnn_tv_2x",
    "mask_rcnn_r50_fpn_tv1_in1k_ms_coco_0_0_0_ms_d2_rcnn_d2_3x",
    "mask_rcnn_r50_fpn_tv1_in1k_ms_coco_0_0_0_ms_mm_rcnn_mm_3x",
    "mask_rcnn_r50_fpn_tv2_in1k_ms_coco_1_0_1_ms_mm_rcnn_mm_3x",
    "mask_rcnn_r50_fbn_fpn_tv1_in1k_ms_coco_0_0_0_lsj_rcnn_mm_3x",
    "mask_rcnn_r50_fbn_fpn_tv1_in1k_ms_coco_0_0_0_lsj_swin_mm_3x",
    "mask_rcnn_r50_fpn_random_ms_coco_0_0_0_lsj_rcnn_mm_3x",
    "mask_rcnn_r50_fpn_tv1_in1k_ms_coco_0_0_0_hflip_rcnn_mm_3x",
    "mask_rcnn_r50_fpn_tv1_in1k_ms_coco_0_0_0_hflip_swin_mm_3x",
    "mask_rcnn_r50_fpn_tv1_in1k_ms_coco_0_0_0_lsj_rcnn_mm_3x",
    "mask_rcnn_r50_fpn_tv1_in1k_ms_coco_0_0_0_ms_detr_rcnn_mm_3x",
    "mask_rcnn_r50_fpn_tv1_in1k_ms_coco_0_0_0_ms_detr_swin_mm_3x",
    "mask_rcnn_r50_fpn_tv1_in1k_ms_coco_0_0_0_ms_mm_swin_mm_3x",
    "mask_rcnn_r50_sbn_fpn_random_ms_coco_0_0_0_lsj_swin_mm_3x",
    "mask_rcnn_r50_sbn_fpn_tv1_in1k_ms_coco_0_0_0_lsj_rcnn_mm_3x",
    "mask_rcnn_r50_sbn_fpn_tv1_in1k_ms_coco_0_0_0_lsj_swin_mm_3x",
    "mask_rcnn_r50_sbn_fpn_tv1_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp",
    "mask_rcnn_r50_sbn_fpn_tv1_in1k_ms_coco_1_0_0_lsj_rcnn_mm_3x",
    "mask_rcnn_r50_sbn_fpn_tv1_in1k_ms_coco_1_0_0_lsj_swin_mm_3x",
    "mask_rcnn_r50_sbn_fpn_tv1_in1k_ms_coco_2_0_0_lsj_rcnn_mm_3x",
    "mask_rcnn_r50_sbn_fpn_tv1_in1k_ms_coco_2_0_0_lsj_swin_mm_3x",
]

NOISE_EXPLORATION: List[Tuple[str, str, str]] = [
    (f"mask_rcnn_biformer_s_sbn_fpn_bi_in1k_ms_coco_{s}_{s}_{s}_lsj_swin_mm_3x_amp", "Mask R-CNN + BiFormer-S", f"{s}_{s}_{s}")
    for s in range(5)
] + [
    (f"mask_rcnn_cswin_t_fpn_ms_in1k_ms_coco_{s}_{s}_{s}_lsj_swin_mm_3x_amp", "Mask R-CNN + CSWin-T", f"{s}_{s}_{s}")
    for s in range(5)
] + [
    (f"mask_rcnn_fan_small_12_p4_hybrid_sbn_fpn_nv_in1k_ms_coco_{s}_{s}_{s}_lsj_swin_mm_3x_amp", "Mask R-CNN + FAN-S-Hybrid", f"{s}_{s}_{s}")
    for s in range(5)
] + [
    (f"mask_rcnn_slack_t_p4_w7_sbn_fpn_vg_in1k_ms_coco_{s}_{s}_{s}_lsj_swin_mm_3x_amp", "Mask R-CNN + SLaK-T", f"{s}_{s}_{s}")
    for s in range(5)
] + [
    (f"mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_{s}_{s}_{s}_lsj_swin_mm_3x", "Mask R-CNN + ResNet-50", f"{s}_{s}_{s}")
    for s in range(5)
] + [
    (f"align_detr_r50_sbn_cm_tv2_in1k_ms_coco_{s}_{s}_{s}_lsj_p512_swin_mm_3x", "Align-DETR + ResNet-50", f"{s}_{s}_{s}")
    for s in range(5)
] + [
    (f"deta_r50_sbn_cm_tv2_in1k_ms_coco_{s}_{s}_{s}_lsj_p512_swin_mm_3x", "DETA + ResNet-50", f"{s}_{s}_{s}")
    for s in range(5)
]

BN_EXPLORATION: List[Tuple[str, str, str]] = [
    ("mask_rcnn_biformer_s_sbn_fpn_bi_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "BiFormer-S", "SyncBN"),
    ("mask_rcnn_biformer_s_fpn_bi_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "BiFormer-S", "BN"),
    ("mask_rcnn_smt_s_sbn_fpn_smt_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "SMT-S", "SyncBN"),
    ("mask_rcnn_smt_s_fpn_smt_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "SMT-S", "BN"),
    ("mask_rcnn_uniformer_s_sbn_fpn_uf_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "UniFormer-S", "SyncBN"),
    ("mask_rcnn_uniformer_s_fpn_uf_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "UniFormer-S", "BN"),
    ("mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "ResNet-50", "SyncBN"),
    ("mask_rcnn_r50_fbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "ResNet-50", "FrozenBN"),
    ("mask_rcnn_r50_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "ResNet-50", "BN"),
]

WINDOW_EXPLORATION: List[Tuple[str, str, str]] = [
    ("mask_rcnn_hornet_t_gf_fpn_tc_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HorNet-T", "Global Filter (GF)"),
    ("mask_rcnn_hornet_t_7x7_fpn_tc_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HorNet-T", "7×7 Conv"),
    ("mask_rcnn_maxvit_t_w32_sbn_fpn_tf_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "MaxViT-T", "Window 32"),
    ("mask_rcnn_maxvit_t_w28_sbn_fpn_tf_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "MaxViT-T", "Window 28"),
    ("mask_rcnn_maxvit_t_w7_sbn_fpn_tf_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "MaxViT-T", "Window 7"),
    ("mask_rcnn_focalnet_t_p4_lrf_fpn_ms_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "FocalNet-T", "Large RF (LRF)"),
    ("mask_rcnn_focalnet_t_p4_srf_fpn_ms_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "FocalNet-T", "Small RF (SRF)"),
    ("mask_rcnn_swin_v2_t_p4_w16_fpn_ms_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "Swin-v2-T", "Window 16"),
    ("mask_rcnn_swin_v2_t_p4_w8_fpn_ms_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "Swin-v2-T", "Window 8"),
]

QUERY_ABLATION: List[Tuple[str, str, str]] = [
    ("ddq_detr_5s_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "DDQ-DETR", "5s · 900q (default)"),
    ("ddq_detr_5ds_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x", "DDQ-DETR", "5ds · 900q (DETA-style)"),
    ("align_detr_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x", "Align-DETR", "4s · 900q (default)"),
    ("align_detr_5ds_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x", "Align-DETR", "5ds · 900q (DETA-style)"),
    ("deta_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x", "DETA", "5ds · 900q (default)"),
    ("dino_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x_amp", "DINO", "4s · 900q (default)"),
    ("dino_5ds_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x", "DINO", "5ds · 900q (DETA-style)"),
    ("co_detr_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x", "Co-DETR", "4s · 900q (default)"),
    ("co_detr_5ds_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x_1", "Co-DETR", "5ds · 900q (DETA-style)"),
    ("adamixer_300q_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_adamix_mm_3x", "AdaMixer", "4s · 300q (default)"),
    ("adamixer_5ds_900q_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_adamix_mm_3x", "AdaMixer", "5ds · 900q (DETA-style)"),
    ("deformable_detr++_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p256_swin_mm_3x", "Deformable DETR++", "4s · 300q (default)"),
    ("deformable_detr++_5ds_900q_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x", "Deformable DETR++", "5ds · 900q (DETA-style)"),
    ("diffusiondet_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "DiffusionDet", "4s · 500p (default)"),
    ("diffusiondet_5ds_900p_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x", "DiffusionDet", "5ds · 900p (DETA-style)"),
]

NECK_EXPLORATION: List[Tuple[str, str, str]] = [
    ("mask_rcnn_trvdet_s_sfp_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TrVDet-S (EVA-02)", "SFP"),
    ("mask_rcnn_trvdet_s_sfp_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp_1", "TrVDet-S (EVA-02)", "SFP (_1)"),
    ("mask_rcnn_trvdet_s_fpn_4s_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TrVDet-S (EVA-02)", "FPN-4s"),
    ("mask_rcnn_vitdet_s_d3_sfp_fb_in1k_d3_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S (DeiT III)", "SFP"),
    ("mask_rcnn_vitdet_s_d3_sfp_fb_in1k_d3_ms_coco_0_0_0_lsj_swin_mm_3x_amp_1", "ViTDet-S (DeiT III)", "SFP (_1)"),
    ("mask_rcnn_vitdet_s_d3_fpn_4s_fb_in1k_d3_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S (DeiT III)", "FPN-4s"),
    ("mask_rcnn_vitdet_s_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S", "SFP"),
    ("mask_rcnn_vitdet_s_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp_1", "ViTDet-S", "SFP (_1)"),
    ("mask_rcnn_vitdet_s_fpn_4s_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S", "FPN-4s"),
    ("mask_rcnn_vim_s_sfp_vl_ft_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Vim-S", "SFP"),
    ("mask_rcnn_vim_s_sfp_vl_ft_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp_1", "Vim-S", "SFP (_1)"),
    ("mask_rcnn_vim_s_fpn_4s_vl_ft_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Vim-S", "FPN-4s"),
    ("mask_rcnn_robust_resnet_uidw_sbn_fp_fpn_uv_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Robust-ResNet", "FP-FPN"),
    ("mask_rcnn_robust_resnet_uidw_sbn_fpn_4s_uv_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Robust-ResNet", "FPN-4s"),
    ("mask_rcnn_robust_resnet_uidw_sbn_fpn_lm_uv_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Robust-ResNet", "FPN-lm"),
    ("mask_rcnn_robust_resnet_uidw_sbn_fpn_uv_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Robust-ResNet", "FPN"),
    ("mask_rcnn_robust_resnet_uidw_sbn_sfp_uv_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Robust-ResNet", "SFP"),
]

# DropPath & LLRD micro-ablations (49 ablation runs + 7 Round-1 defaults = 56 unique models).
# Split into 3 paper-aligned sub-tables rendered together in model_zoo/micro_ablations.md
# (exact LLRD and DropPath values are parsed directly from each model config).
MICRO_DROPPATH: List[Tuple[str, str]] = [
    # TransNeXt-T (DP 0.0 -> 0.5, default 0.4)
    ("mask_rcnn_transnext_t_00_DP_fpn_tx_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TransNeXt-T"),
    ("mask_rcnn_transnext_t_01_DP_fpn_tx_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TransNeXt-T"),
    ("mask_rcnn_transnext_t_02_DP_fpn_tx_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TransNeXt-T"),
    ("mask_rcnn_transnext_t_03_DP_fpn_tx_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TransNeXt-T"),
    ("mask_rcnn_transnext_t_fpn_tx_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TransNeXt-T"),
    ("mask_rcnn_transnext_t_05_DP_fpn_tx_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TransNeXt-T"),
    # HieraDet-T (LLRD 0.8, DP 0.0 -> 0.4, default 0.1)
    ("mask_rcnn_hieradet_t_08_LLRD_00_DP_fpn_fb_mae_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HieraDet-T"),
    ("mask_rcnn_hieradet_t_08_LLRD_fpn_fb_mae_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HieraDet-T"),
    ("mask_rcnn_hieradet_t_08_LLRD_02_DP_fpn_fb_mae_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HieraDet-T"),
    ("mask_rcnn_hieradet_t_08_LLRD_03_DP_fpn_fb_mae_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HieraDet-T"),
    ("mask_rcnn_hieradet_t_08_LLRD_04_DP_fpn_fb_mae_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HieraDet-T"),
    # CAFormer-S18 (DP 0.0 -> 0.4, default 0.1)
    ("mask_rcnn_caformer_s18_00_DP_fpn_sa_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "CAFormer-S18"),
    ("mask_rcnn_caformer_s18_fpn_sa_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_2", "CAFormer-S18"),
    ("mask_rcnn_caformer_s18_02_DP_fpn_sa_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "CAFormer-S18"),
    ("mask_rcnn_caformer_s18_03_DP_fpn_sa_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "CAFormer-S18"),
    ("mask_rcnn_caformer_s18_04_DP_fpn_sa_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "CAFormer-S18"),
    # TrVDet-S (EVA-02) (LLRD 0.8, DP 0.0 -> 0.4, default 0.1)
    ("mask_rcnn_trvdet_s_08_LLRD_00_DP_sfp_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TrVDet-S (EVA-02)"),
    ("mask_rcnn_trvdet_s_08_LLRD_sfp_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TrVDet-S (EVA-02)"),
    ("mask_rcnn_trvdet_s_08_LLRD_02_DP_sfp_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TrVDet-S (EVA-02)"),
    ("mask_rcnn_trvdet_s_08_LLRD_03_DP_sfp_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TrVDet-S (EVA-02)"),
    ("mask_rcnn_trvdet_s_08_LLRD_04_DP_sfp_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TrVDet-S (EVA-02)"),
    # ViTDet-S (LLRD 0.9, DP 0.0 -> 0.4, default 0.1)
    ("mask_rcnn_vitdet_s_09_LLRD_00_DP_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S"),
    ("mask_rcnn_vitdet_s_09_LLRD_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S"),
    ("mask_rcnn_vitdet_s_09_LLRD_02_DP_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S"),
    ("mask_rcnn_vitdet_s_09_LLRD_03_DP_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S"),
    ("mask_rcnn_vitdet_s_09_LLRD_04_DP_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S"),
    # Robust-ResNet (DP 0.0 -> 0.4, default 0.1)
    ("mask_rcnn_robust_resnet_uidw_sbn_00_DP_fpn_4s_uv_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Robust-ResNet"),
    ("mask_rcnn_robust_resnet_uidw_sbn_fpn_4s_uv_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Robust-ResNet"),
    ("mask_rcnn_robust_resnet_uidw_sbn_02_DP_fpn_4s_uv_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Robust-ResNet"),
    ("mask_rcnn_robust_resnet_uidw_sbn_03_DP_fpn_4s_uv_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Robust-ResNet"),
    ("mask_rcnn_robust_resnet_uidw_sbn_04_DP_fpn_4s_uv_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Robust-ResNet"),
]

MICRO_LLRD: List[Tuple[str, str]] = [
    # TrVDet-S (EVA-02) (LLRD 0.6 -> 0.9, off)
    ("mask_rcnn_trvdet_s_06_LLRD_sfp_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TrVDet-S (EVA-02)"),
    ("mask_rcnn_trvdet_s_07_LLRD_sfp_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TrVDet-S (EVA-02)"),
    ("mask_rcnn_trvdet_s_08_LLRD_sfp_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TrVDet-S (EVA-02)"),
    ("mask_rcnn_trvdet_s_09_LLRD_sfp_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TrVDet-S (EVA-02)"),
    ("mask_rcnn_trvdet_s_no_LLRD_sfp_ba_eva02_mae_in21k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "TrVDet-S (EVA-02)"),
    # ViTDet-S (DeiT III) (LLRD 0.6 -> 0.9, off)
    ("mask_rcnn_vitdet_s_d3_06_LLRD_sfp_fb_in1k_d3_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S (DeiT III)"),
    ("mask_rcnn_vitdet_s_d3_07_LLRD_sfp_fb_in1k_d3_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S (DeiT III)"),
    ("mask_rcnn_vitdet_s_d3_08_LLRD_sfp_fb_in1k_d3_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S (DeiT III)"),
    ("mask_rcnn_vitdet_s_d3_09_LLRD_sfp_fb_in1k_d3_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S (DeiT III)"),
    ("mask_rcnn_vitdet_s_d3_no_LLRD_sfp_fb_in1k_d3_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S (DeiT III)"),
    # HieraDet-T (LLRD 0.6 -> 0.9, off)
    ("mask_rcnn_hieradet_t_06_LLRD_fpn_fb_mae_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HieraDet-T"),
    ("mask_rcnn_hieradet_t_07_LLRD_fpn_fb_mae_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HieraDet-T"),
    ("mask_rcnn_hieradet_t_08_LLRD_fpn_fb_mae_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HieraDet-T"),
    ("mask_rcnn_hieradet_t_09_LLRD_fpn_fb_mae_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HieraDet-T"),
    ("mask_rcnn_hieradet_t_no_LLRD_fpn_fb_mae_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HieraDet-T"),
    # ViTDet-S (LLRD 0.6 -> 0.9, off)
    ("mask_rcnn_vitdet_s_06_LLRD_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S"),
    ("mask_rcnn_vitdet_s_07_LLRD_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S"),
    ("mask_rcnn_vitdet_s_08_LLRD_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S"),
    ("mask_rcnn_vitdet_s_09_LLRD_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S"),
    ("mask_rcnn_vitdet_s_no_LLRD_sfp_fb_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ViTDet-S"),
]

MICRO_LLRD_CONTROLS: List[Tuple[str, str]] = [
    ("mask_rcnn_hornet_t_gf_fpn_tc_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HorNet-T"),
    ("mask_rcnn_hornet_t_gf_no_LLRD_fpn_tc_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "HorNet-T"),
    ("mask_rcnn_convnext_v2_t_fpn_mm_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ConvNeXt-v2-T"),
    ("mask_rcnn_convnext_v2_t_no_LLRD_fpn_mm_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ConvNeXt-v2-T"),
    ("mask_rcnn_vrwkv_adapter_s_sbn_fpn_ogvl_in1k_ms_coco_0_0_0_lsj_p256_swin_mm_3x_amp", "VRWKV-Adapter-S"),
    ("mask_rcnn_vrwkv_adapter_s_sbn_no_LLRD_fpn_ogvl_in1k_ms_coco_0_0_0_lsj_p256_swin_mm_3x_amp", "VRWKV-Adapter-S"),
    ("mask_rcnn_convnext_t_p4_w7_fpn_mm_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ConvNeXt-T"),
    ("mask_rcnn_convnext_t_p4_w7_no_LLRD_fpn_mm_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "ConvNeXt-T"),
]

MICRO_SUBSTUDIES = ("droppath_ablation", "llrd_ablation", "llrd_control_pairs")

# Additional exploratory / auxiliary models (not included in paper tables; brings total to 276 = 275+)
ADDITIONAL_MODELS: List[Tuple[str, str, str]] = [
    ("deta_4s_r50_sbn_cm_tv2_in1k_ms_coco_0_0_0_lsj_p512_swin_mm_3x", "DETA (4-scale) + ResNet-50", "4s variant (vs. 5ds default)"),
    ("mask_rcnn_transnext_t_srx2_fpn_tx_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Mask R-CNN + TransNeXt-T (srx2)", "2× spatial reduction"),
    ("mask_rcnn_transnext_b_fpn_tx_in1k_ms_coco_0_0_0_hflip_swin_mm_3x_amp", "Mask R-CNN + TransNeXt-B", "HFlip (vs. LSJ)"),
    ("cascade_mask_rcnn_v2_ln_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Cascade Mask R-CNN v2 (LN) + ResNet-50", "LayerNorm head (vs. SyncBN)"),
    ("mask_rcnn_vildet_s_sfp_nx_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Mask R-CNN + ViLDet-S (xLSTM)", "LSJ without p1024 (no COCO-C)"),
    ("mask_rcnn_v2_ln_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "Mask R-CNN v2 (LN) + ResNet-50", "LayerNorm head (vs. SyncBN)"),
    ("mask_rcnn_vim_s_sfp_vl_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp_1", "Mask R-CNN + Vim-S (vl_in1k, _1)", "Non-FT Vim-S weights"),
    ("mask_rcnn_r50lnaa_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Mask R-CNN + ResNet-50 (LN after act)", "Diagnostic norm test (no COCO-C)"),
    ("mask_rcnn_r50f_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Mask R-CNN + ResNet-50 (unfrozen)", "frozen_stages=-1"),
    ("mask_rcnn_r50lnba_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Mask R-CNN + ResNet-50 (LN before act)", "Diagnostic norm test (no COCO-C)"),
    ("mask_rcnn_vim_s_sfp_vl_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Mask R-CNN + Vim-S (vl_in1k)", "Non-FT Vim-S weights"),
    ("mask_rcnn_r50w_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Mask R-CNN + ResNet-50 (no BN WD)", "bn decay_mult=0"),
    ("mask_rcnn_r50na_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_amp", "Mask R-CNN + ResNet-50 (before act)", "Diagnostic test (no COCO-C)"),
    ("sparse_rcnn_r50_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "Sparse R-CNN (100p, BN) + ResNet-50", "100p non-SBN (no COCO-C/OCS)"),
    ("solo_v2_r50_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x", "SOLO v2 (BN) + ResNet-50", "Non-SBN variant"),
    ("mask_rcnn_identityformer_s36_fpn_sa_in1k_ms_coco_0_0_0_lsj_swin_mm_3x_1", "Mask R-CNN + IdentityFormer-S36", "MetaFormer identity-mixer baseline"),
    ("mask_rcnn_r50_fpn_tv1_in1k_ms_coco_0_0_0_ms_d2_rcnn_d2_1x", "Mask R-CNN + ResNet-50 (D2 1x)", "1x Detectron2 SGD schedule"),
    ("mask_rcnn_r50_fpn_tv1_in1k_ms_coco_0_0_0_hflip_rcnn_mm_1x", "Mask R-CNN + ResNet-50 (MM 1x)", "1x MMDetection SGD schedule"),
]

ALL_STUDIES = (
    "backbone_exploration",
    "framework_exploration",
    "scale_exploration",
    "backbone_x_framework",
    "hyperparameter_search",
    "noise_exploration",
    "bn_exploration",
    "window_exploration",
    "query_ablation",
    "neck_exploration",
    "micro_ablations",
    "additional_models",
)

CSV_METRICS: Dict[str, List[Tuple[str, str, float]]] = {
    "ms_coco": [
        ("bbox_ap", "val.se_800.val.ms-coco.bbox.AP", 100.0),
        ("segm_ap", "val.se_800.val.ms-coco.segm.AP", 100.0),
        ("boundary_ap", "val.se_800.val.ms-coco.boundary.AP", 100.0),
    ],
    "sama_coco": [
        ("bbox_ap", "val.se_800.val.sama-coco.bbox.AP", 100.0),
        ("segm_ap", "val.se_800.val.sama-coco.segm.AP", 100.0),
        ("boundary_ap", "val.se_800.val.sama-coco.boundary.AP", 100.0),
    ],
    "coco_rem": [
        ("bbox_ap", "val.se_800.val.coco-rem.bbox.AP", 100.0),
        ("segm_ap", "val.se_800.val.coco-rem.segm.AP", 100.0),
        ("boundary_ap", "val.se_800.val.coco-rem.boundary.AP", 100.0),
    ],
    "nao": [
        ("bbox_ap", "val.se_800.val.nao.bbox.AP", 100.0),
        ("wo_bbox_ap", "val.se_800.val.nao-wo.bbox.AP", 100.0),
    ],
    "coco_o": [
        ("avg_bbox_ap", "val.se_800.val.coco-o.avg.bbox.AP", 100.0),
        ("er", "val.se_800.val.coco-o.ER", 1.0),
        ("weather", "val.se_800.val.coco-o.weather.bbox.AP", 100.0),
        ("painting", "val.se_800.val.coco-o.painting.bbox.AP", 100.0),
        ("handmake", "val.se_800.val.coco-o.handmake.bbox.AP", 100.0),
        ("cartoon", "val.se_800.val.coco-o.cartoon.bbox.AP", 100.0),
        ("tattoo", "val.se_800.val.coco-o.tattoo.bbox.AP", 100.0),
        ("sketch", "val.se_800.val.coco-o.sketch.bbox.AP", 100.0),
    ],
    "coco_c": [
        ("bbox_mpc", "val.se_800.val.coco-c.mPC.ms-coco.bbox.AP", 100.0),
        ("bbox_rpc", "val.se_800.val.coco-c.rPC.ms-coco.bbox.AP", 100.0),
        ("segm_mpc", "val.se_800.val.coco-c.mPC.ms-coco.segm.AP", 100.0),
        ("segm_rpc", "val.se_800.val.coco-c.rPC.ms-coco.segm.AP", 100.0),
        ("boundary_mpc", "val.se_800.val.coco-c.mPC.ms-coco.boundary.AP", 100.0),
        ("boundary_rpc", "val.se_800.val.coco-c.rPC.ms-coco.boundary.AP", 100.0),
    ],
    "ocs_coco": [
        ("full_mpc", "val.se_800.val.ocs-coco.stylized_coco.feature_space.mPC.ms-coco.bbox.AP", 100.0),
        ("full_rpc", "val.se_800.val.ocs-coco.stylized_coco.feature_space.rPC.ms-coco.bbox.AP", 100.0),
        ("obj_mpc", "val.se_800.val.ocs-coco.stylized_coco_objects.feature_space.mPC.ms-coco.bbox.AP", 100.0),
        ("obj_rpc", "val.se_800.val.ocs-coco.stylized_coco_objects.feature_space.rPC.ms-coco.bbox.AP", 100.0),
        ("bg_mpc", "val.se_800.val.ocs-coco.stylized_coco_background.feature_space.mPC.ms-coco.bbox.AP", 100.0),
        ("bg_rpc", "val.se_800.val.ocs-coco.stylized_coco_background.feature_space.rPC.ms-coco.bbox.AP", 100.0),
    ],
}

DATASET_TERMS = (
    "Pretrained on ImageNet (non-commercial research/educational terms); "
    "fine-tuned on MS-COCO (CC-BY-4.0 annotations, Flickr image terms)."
)


def _format_hyperparam_label(run_name: str) -> str:
    """Build a concise human-readable label for a ResNet-50 hyperparameter/baseline recipe."""
    norm = "SyncBN" if "_sbn_" in run_name else ("FrozenBN" if "_fbn_" in run_name else "BN")
    init = "Random" if "_random_" in run_name else ("TV2" if "_tv2_" in run_name else "TV1")
    aug = next(
        (lbl for tok, lbl in (("_lsj_", "LSJ"), ("_ms_detr_", "MS-DETR"), ("_ms_d2_", "MS-D2"), ("_ms_mm_", "MS-MM"), ("_hflip_", "HFlip")) if tok in run_name),
        "LSJ",
    )
    sched = next(
        (lbl for tok, lbl in (("swin_mm_3x", "AdamW 3x"), ("rcnn_tv_2x", "SGD 2x (TV)"), ("rcnn_d2_3x", "SGD 3x (D2)"), ("rcnn_mm_3x", "SGD 3x")) if tok in run_name),
        "3x",
    )
    parts = [norm, init, aug, sched]
    if run_name.endswith("_amp") or "_amp_" in run_name:
        parts.append("AMP")
    m = re.search(r"_ms_coco_(\d+_\d+_\d+)_", run_name)
    if m and m.group(1) != "0_0_0":
        parts.append(f"seed {m.group(1)}")
    return " · ".join(parts)


def build_study_catalog(studies: List[str]) -> Dict[str, Dict[str, Any]]:
    """Build ordered run specs from the selected paper studies."""
    catalog: Dict[str, Dict[str, Any]] = {}

    def _add(
        run_name: str,
        study: str,
        order_idx: int,
        display: str,
        init: Optional[str] = None,
        study_cols: Optional[List[str]] = None,
        extra: Optional[Dict[str, str]] = None,
    ) -> None:
        if run_name not in catalog:
            catalog[run_name] = {
                "canonical_study": study,
                "paper_studies": [study],
                "study_order": {study: order_idx},
                "display_names": {study: display},
                "study_labels": {},
                "init": init,
            }
        else:
            if study not in catalog[run_name]["paper_studies"]:
                catalog[run_name]["paper_studies"].append(study)
            catalog[run_name]["study_order"][study] = order_idx
            catalog[run_name]["display_names"][study] = display
            if init and not catalog[run_name]["init"]:
                catalog[run_name]["init"] = init
        if study_cols is not None:
            catalog[run_name]["study_labels"][study] = study_cols
        if extra:
            catalog[run_name].update(extra)

    if "backbone_exploration" in studies:
        for i, (rn, disp, init) in enumerate(BACKBONE_EXPLORATION, 1):
            _add(rn, "backbone_exploration", i, disp, init=init)
    if "framework_exploration" in studies:
        for i, (rn, disp) in enumerate(FRAMEWORK_EXPLORATION, 1):
            _add(rn, "framework_exploration", i, disp)
    if "scale_exploration" in studies:
        for i, (rn, disp, init) in enumerate(SCALE_EXPLORATION, 1):
            _add(rn, "scale_exploration", i, disp, init=init)
    if "backbone_x_framework" in studies:
        for i, (rn, bb_disp, fw_disp, sched_lbl) in enumerate(BACKBONE_X_FRAMEWORK, 1):
            _add(
                rn,
                "backbone_x_framework",
                i,
                f"{fw_disp} + {bb_disp}",
                init="SL",
                extra={"backbone_display": bb_disp, "framework_display": fw_disp, "schedule_label": sched_lbl},
            )
    if "hyperparameter_search" in studies:
        for i, rn in enumerate(HYPERPARAMETER_SEARCH, 1):
            lbl = _format_hyperparam_label(rn)
            _add(rn, "hyperparameter_search", i, lbl, study_cols=[lbl])
    if "noise_exploration" in studies:
        for i, (rn, model_disp, seed_lbl) in enumerate(NOISE_EXPLORATION, 1):
            _add(rn, "noise_exploration", i, f"{model_disp} ({seed_lbl})", study_cols=[model_disp, seed_lbl])
    if "bn_exploration" in studies:
        for i, (rn, bb_disp, norm_lbl) in enumerate(BN_EXPLORATION, 1):
            _add(rn, "bn_exploration", i, f"{bb_disp} ({norm_lbl})", study_cols=[bb_disp, norm_lbl])
    if "window_exploration" in studies:
        for i, (rn, bb_disp, win_lbl) in enumerate(WINDOW_EXPLORATION, 1):
            _add(rn, "window_exploration", i, f"{bb_disp} ({win_lbl})", study_cols=[bb_disp, win_lbl])
    if "query_ablation" in studies:
        for i, (rn, fw_disp, setting_lbl) in enumerate(QUERY_ABLATION, 1):
            _add(rn, "query_ablation", i, f"{fw_disp} ({setting_lbl})", study_cols=[fw_disp, setting_lbl])
    if "neck_exploration" in studies:
        for i, (rn, bb_disp, neck_lbl) in enumerate(NECK_EXPLORATION, 1):
            _add(rn, "neck_exploration", i, f"{bb_disp} ({neck_lbl})", study_cols=[bb_disp, neck_lbl])
    if "micro_ablations" in studies:
        for sub_key, sub_rows in (
            ("droppath_ablation", MICRO_DROPPATH),
            ("llrd_ablation", MICRO_LLRD),
            ("llrd_control_pairs", MICRO_LLRD_CONTROLS),
        ):
            for i, (rn, bb_disp) in enumerate(sub_rows, 1):
                _add(rn, sub_key, i, bb_disp, study_cols=[bb_disp])
    if "additional_models" in studies:
        for i, (rn, disp, note) in enumerate(ADDITIONAL_MODELS, 1):
            _add(rn, "additional_models", i, disp, study_cols=[disp, note])
    return catalog


# ---------------------------------------------------------------------------
# 2. Config Resolution, Complexity Lookup & 3-Layer Licensing
# ---------------------------------------------------------------------------

def _extract_cfg_vars(path: Path, seen: Optional[set] = None) -> Dict[str, str]:
    """Extract model metadata strings from a lazy config, following relative base imports."""
    seen = seen if seen is not None else set()
    resolved = path.resolve()
    if resolved in seen or not resolved.is_file():
        return {}
    seen.add(resolved)
    src = resolved.read_text(encoding="utf-8", errors="ignore")
    vals: Dict[str, str] = {}
    for m in re.finditer(r"from\s+(\.[.\w]*)\s+import\s+", src):
        mod = m.group(1)
        dots = len(mod) - len(mod.lstrip("."))
        rest = mod.lstrip(".")
        base_dir = resolved.parent
        for _ in range(dots - 1):
            base_dir = base_dir.parent
        target = base_dir.joinpath(*rest.split(".")).with_suffix(".py") if rest else base_dir / "__init__.py"
        vals.update(_extract_cfg_vars(target, seen))
    pat = re.compile(r"^\s*(model_framework_name|model_backbone_name|model_neck_name)\s*=\s*['\"]([^'\"]+)['\"]", re.M)
    vals.update(pat.findall(src))
    return vals


def build_model_config_index(configs_root: Path) -> Tuple[Dict[Tuple[str, str, str], List[str]], Dict[str, str]]:
    """Scan ``configs/models/**/*.py`` and index by ``(framework, backbone, neck)`` and stem."""
    by_triple: Dict[Tuple[str, str, str], List[str]] = {}
    by_stem: Dict[str, str] = {}
    models_dir = configs_root / "models"
    for p in sorted(models_dir.rglob("*.py")):
        if p.name.startswith("_"):
            continue
        rel = str(p.relative_to(models_dir))
        by_stem[p.stem] = rel
        vals = _extract_cfg_vars(p)
        triple = (
            vals.get("model_framework_name", ""),
            vals.get("model_backbone_name", ""),
            vals.get("model_neck_name", ""),
        )
        if all(triple):
            by_triple.setdefault(triple, []).append(rel)
    return by_triple, by_stem


def resolve_config(
    run_name: str,
    csv_row: Dict[str, str],
    model_index: Tuple[Dict[Tuple[str, str, str], List[str]], Dict[str, str]],
    configs_root: Path = REPO_ROOT / "configs",
) -> Dict[str, Any]:
    """Resolve modular ``train.py`` config arguments for ``run_name``."""
    by_triple, by_stem = model_index
    triple = (csv_row.get("framework", ""), csv_row.get("backbone", ""), csv_row.get("neck", ""))
    cands = by_triple.get(triple, [])
    model_cfg: Optional[str] = None
    if len(cands) == 1:
        model_cfg = cands[0]
    elif len(cands) > 1:
        matched = [c for c in cands if Path(c).stem in run_name]
        if len(matched) == 1:
            model_cfg = matched[0]
    if model_cfg is None:
        stems = [rel for stem, rel in by_stem.items() if run_name.startswith(stem + "_")]
        if stems:
            model_cfg = max(stems, key=lambda r: len(Path(r).stem))
    if model_cfg is None or not (configs_root / "models" / model_cfg).is_file():
        raise FileNotFoundError(f"Could not resolve model config for '{run_name}' (triple={triple})")

    sched = f"{csv_row.get('schedule', 'swin_mm_3x')}.py"
    train_pipe = f"train_{csv_row.get('train_pipeline', 'lsj')}.py"
    return {
        "model": model_cfg,
        "dataset": "ms_coco_stuffthings.py" if "stuffthings" in run_name else "ms_coco.py",
        "dataloader": "dataloader.py",
        "train_pipeline": train_pipe if (configs_root / "pipelines" / train_pipe).is_file() else "train_lsj.py",
        "test_pipeline": "test_se_800.py",
        "schedule": sched if (configs_root / "schedules" / sched).is_file() else "swin_mm_3x.py",
        "amp": run_name.endswith("_amp") or "_amp_" in run_name,
        "eval_seeds": [0, 1, 2] if "diffusiondet" in run_name.lower() else None,
    }


def _extract_reg_params(path: Path, seen: Optional[set] = None) -> Dict[str, Optional[float]]:
    """Extract effective ``drop_path_rate`` and ``llrd`` from a model config (following base imports)."""
    seen = seen if seen is not None else set()
    resolved = path.resolve()
    if resolved in seen or not resolved.is_file():
        return {}
    seen.add(resolved)
    src = resolved.read_text(encoding="utf-8", errors="ignore")
    vals: Dict[str, Optional[float]] = {}
    for m in re.finditer(r"from\s+(\.[.\w]*)\s+import\s+", src):
        mod = m.group(1)
        dots = len(mod) - len(mod.lstrip("."))
        rest = mod.lstrip(".")
        base_dir = resolved.parent
        for _ in range(dots - 1):
            base_dir = base_dir.parent
        target = base_dir.joinpath(*rest.split(".")).with_suffix(".py") if rest else base_dir / "__init__.py"
        vals.update(_extract_reg_params(target, seen))
    dp = re.findall(r"drop_path_rate\s*=\s*([\d.]+)", src)
    if dp:
        vals["drop_path_rate"] = float(dp[-1])
    if re.search(r"constructor\s*=\s*None", src):
        vals["llrd"] = None
    lr = re.findall(r"(?:layer_)?decay_rate\s*=\s*([\d.]+)", src)
    if lr:
        vals["llrd"] = float(lr[-1])
    if "no_LLRD" in path.stem:
        vals["llrd"] = None
    return vals


def lookup_complexity(csv_row: Dict[str, str], complexities: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return full multi-resolution complexity metadata (params, MACs, activations, runtimes, GPU)."""
    if not complexities:
        return None
    fw = csv_row["framework"]
    bb = re.sub(r"_(?:no|\d+)_(?:LLRD|DP)", "", csv_row["backbone"])
    key = f"{fw}_{bb}_{csv_row['neck']}"
    if key == "deformable_detr++_5ds_900_r50_sbn_cm":
        key = "deformable_detr++_5ds_900q_r50_sbn_cm"

    group = fw
    for prefix in ("align_detr", "co_detr", "deformable_detr"):
        if prefix in group:
            group = prefix
            break
    else:
        if any(p in group for p in ("ddq", "deta", "adamixer", "efficientdet", "dino", "diffusiondet")):
            group = group.split("_")[0]
    if "fpn_unihead" in key or "fpn_dyhead" in key:
        group = key.split("_")[-1]
    group = group.replace("_sbn", "").replace("++", "").replace("+", "").replace("_300p", "")

    entry_map = complexities.get(group, {}).get(key)
    if not entry_map:
        return None
    paper_size = "896x896" if ("maxvit" in key and "896x896" in entry_map) else "1024x1024"
    primary = entry_map[paper_size]
    params_dict = primary.get("params", {})
    bb_params = params_dict.get("backbone") if "backbone" in params_dict else params_dict.get("model.backbone")

    by_size: Dict[str, Dict[str, Any]] = {}
    for sz, entry in sorted(entry_map.items()):
        rt = entry.get("runtimes", {})
        val_rt = rt.get("val", {})
        train_rt = rt.get("train", {})
        by_size[sz] = {
            "macs_g": round(entry["complexity"]["macs"]["model"] / 1e9, 4),
            "activations_m": round(entry["complexity"]["activations"]["model"] / 1e6, 4),
            "val_ms": round(val_rt["mean"] * 1000.0, 2) if "mean" in val_rt else None,
            "train_ms": round(train_rt["mean"] * 1000.0, 2) if "mean" in train_rt else None,
            "benchmark_gpu": val_rt.get("gpu") or train_rt.get("gpu"),
        }

    return {
        "params_m": round(primary["params"]["model"] / 1e6, 4),
        "backbone_params_m": round(bb_params / 1e6, 4) if bb_params is not None else None,
        "paper_input_size": paper_size,
        "by_input_size": by_size,
    }


def infer_licensing(run_name: str) -> Dict[str, Any]:
    """Return 3-layer licensing metadata (code, pretrained weights, effective checkpoint license)."""
    low = run_name.lower()
    code_lic = "Apache-2.0"
    weights_init_lic = "Apache-2.0 / MIT"
    eff_lic = "Apache-2.0"
    restricted = False

    if "fan_" in low:
        code_lic = weights_init_lic = eff_lic = "NVIDIA Source Code License-NC"
        restricted = True
    elif "gc_vit" in low:
        code_lic = "NVIDIA Source Code License-NC"
        weights_init_lic = "CC-BY-NC-SA-4.0 / NVIDIA NC"
        eff_lic = "NVIDIA Source Code License-NC / CC-BY-NC-SA-4.0"
        restricted = True
    elif "mpvit" in low:
        code_lic = weights_init_lic = eff_lic = "Dual GPL-3.0 / Commercial"
        restricted = True
    elif "diffusiondet" in low:
        code_lic = eff_lic = "CC-BY-NC-4.0"
        weights_init_lic = "BSD-3-Clause (TorchVision)" if "_r50_" in low else "Apache-2.0 / MIT"
        restricted = True
    elif "solo_v2" in low:
        code_lic = eff_lic = "Academic 2-Clause BSD (Non-Commercial)"
        weights_init_lic = "BSD-3-Clause (TorchVision)"
        restricted = True
    elif "convnext_v2" in low:
        code_lic = "MIT"
        weights_init_lic = eff_lic = "CC-BY-NC-4.0"
        restricted = True
    elif "hieradet" in low or "fb_mae" in low:
        code_lic = "Apache-2.0"
        weights_init_lic = eff_lic = "CC-BY-NC-4.0"
        restricted = True

    is_random = "_random_" in low
    if is_random:
        weights_init_lic = "None (random init)"
    ds_terms = (
        "Trained from scratch on MS-COCO (CC-BY-4.0 annotations, Flickr image terms)."
        if is_random else DATASET_TERMS
    )

    return {
        "weights_license": eff_lic,
        "code_license": code_lic,
        "pretrained_weights_license": weights_init_lic,
        "commercial_use_restricted": restricted,
        "dataset_terms": ds_terms,
    }


# ---------------------------------------------------------------------------
# 3. Unified Record & Safetensors Metadata Builder
# ---------------------------------------------------------------------------

def build_record(
    run_name: str,
    spec: Dict[str, Any],
    csv_row: Dict[str, str],
    cfg: Dict[str, Any],
    complexities: Optional[Dict[str, Any]] = None,
    wandb_urls: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build the canonical manifest record for ``run_name`` (prior to filling file sha256/size)."""
    canon = spec["canonical_study"]
    default_exp = (
        "scale_exploration" if canon == "backbone_x_framework"
        else ("micro_ablations" if canon in MICRO_SUBSTUDIES else canon)
    )
    wandb_exp = (csv_row.get("experiment") or "").strip() or default_exp
    complexity = lookup_complexity(csv_row, complexities)

    metrics: Dict[str, Dict[str, Optional[float]]] = {}
    for bench, specs in CSV_METRICS.items():
        metrics[bench] = {
            mkey: (round(float(raw) * scale, 4) if (raw != "" and raw.lower() != "nan") else None)
            for mkey, col, scale in specs
            for raw in (csv_row.get(col, ""),)
        }
    if metrics["ms_coco"].get("bbox_ap") is None:
        raise RuntimeError(f"Missing ms-coco bbox AP in results CSV for '{run_name}'")

    study_labels = {k: list(v) for k, v in spec.get("study_labels", {}).items()}
    reg_params: Dict[str, Optional[float]] = {}
    if any(s in spec["paper_studies"] for s in MICRO_SUBSTUDIES):
        reg_params = _extract_reg_params(REPO_ROOT / "configs" / "models" / cfg["model"])
        llrd_val = reg_params.get("llrd")
        dp_val = reg_params.get("drop_path_rate")
        llrd_str = f"{llrd_val:g}" if llrd_val is not None else "off"
        dp_str = f"{dp_val:g}" if dp_val is not None else "—"
        if "droppath_ablation" in study_labels:
            study_labels["droppath_ablation"] = [study_labels["droppath_ablation"][0], dp_str, llrd_str]
        for s in ("llrd_ablation", "llrd_control_pairs"):
            if s in study_labels:
                study_labels[s] = [study_labels[s][0], llrd_str, dp_str]

    meta_dict: Dict[str, Any] = {
        "run_name": run_name,
        "experiment": wandb_exp,
        "paper_studies": spec["paper_studies"],
        "study_order": spec["study_order"],
        "display_names": spec["display_names"],
        "init": spec.get("init") or "SL",
        "wandb_url": (wandb_urls or {}).get(run_name),
        "framework": csv_row.get("framework", ""),
        "backbone": csv_row.get("backbone", ""),
        "neck": csv_row.get("neck", ""),
        "optimizer": csv_row.get("optimizer", ""),
        "iter": int(float(csv_row["iter"])) if csv_row.get("iter") else None,
        "seen_images": int(float(csv_row["seen_images"])) if csv_row.get("seen_images") else None,
    }
    if study_labels:
        meta_dict["study_labels"] = study_labels
    if reg_params:
        meta_dict["llrd"] = reg_params.get("llrd")
        meta_dict["drop_path_rate"] = reg_params.get("drop_path_rate")
    for extra_key in ("backbone_display", "framework_display", "schedule_label"):
        if spec.get(extra_key):
            meta_dict[extra_key] = spec[extra_key]

    return {
        "filename": f"checkpoints/{wandb_exp}/{run_name}.safetensors",
        "config": cfg,
        "metadata": meta_dict,
        "complexity": complexity,
        "licensing": infer_licensing(run_name),
        "metrics": metrics,
    }


def record_to_safetensors_meta(record: Dict[str, Any]) -> Dict[str, str]:
    """Flatten a canonical record into string-only ``.safetensors`` ``__metadata__``."""
    cfg = record["config"]
    meta = record["metadata"]
    comp = record.get("complexity")
    train_env = record.get("training_env")
    lic = record["licensing"]
    metrics = record["metrics"]

    amp_flag = " --amp" if cfg["amp"] else ""
    seed_flag = " --fixed-val-seed 0" if cfg["eval_seeds"] else ""
    eval_cmd = (
        f"train.py --val-only --model {cfg['model']} --dataset {cfg['dataset']} "
        f"--dataloader {cfg['dataloader']} --train-pipeline {cfg['train_pipeline']} "
        f"--test-pipeline {cfg['test_pipeline']} --schedule {cfg['schedule']} "
        f"--model-weights hf://{meta['run_name']}{amp_flag}{seed_flag}"
    )
    train_cmd = None
    if cfg.get("backbone_weights") and cfg.get("seed") is not None:
        bw_arg = "random" if cfg["backbone_weights"].endswith(".random") else cfg["backbone_weights"]
        train_cmd = (
            f"train.py --model {cfg['model']} --model-backbone-weights {bw_arg} "
            f"--dataset {cfg['dataset']} --dataloader {cfg['dataloader']} "
            f"--train-pipeline {cfg['train_pipeline']} --test-pipeline {cfg['test_pipeline']} "
            f"--schedule {cfg['schedule']} --seed {cfg['seed']} "
            f"--sampler-seed {cfg['sampler_seed']} --data-seed {cfg['data_seed']}{amp_flag}"
        )

    def _fmt2(val: Optional[float]) -> Optional[str]:
        return f"{val:.2f}" if val is not None else None

    train_gpus = None
    if train_env and train_env.get("gpus"):
        gpu_list = ", ".join(train_env["gpus"])
        train_gpus = f"{train_env['num_gpus']}x {gpu_list}" if train_env.get("num_gpus") else gpu_list

    paper_macs = comp["by_input_size"][comp["paper_input_size"]]["macs_g"] if comp else None
    flat: Dict[str, Any] = {
        "schema_version": "2",
        "run_name": meta["run_name"],
        "epoch": meta.get("epoch"),
        "experiment": meta["experiment"],
        "paper_studies": ",".join(meta["paper_studies"]),
        "framework": meta["framework"],
        "backbone": meta["backbone"],
        "neck": meta["neck"],
        "model_config": cfg["model"],
        "backbone_weights": cfg.get("backbone_weights"),
        "schedule": cfg["schedule"],
        "train_pipeline": cfg["train_pipeline"],
        "test_pipeline": cfg["test_pipeline"],
        "amp": str(cfg["amp"]),
        "python": train_env.get("python") if train_env else None,
        "pytorch": train_env.get("pytorch") if train_env else None,
        "torchvision": train_env.get("torchvision") if train_env else None,
        "cuda": train_env.get("cuda") if train_env else None,
        "cudnn": train_env.get("cudnn") if train_env else None,
        "train_gpus": train_gpus,
        "params_m": f"{comp['params_m']:.2f}" if comp else None,
        "macs_g": f"{paper_macs:.1f}" if paper_macs is not None else None,
        "weights_license": lic["weights_license"],
        "code_license": lic["code_license"],
        "pretrained_weights_license": lic["pretrained_weights_license"],
        "ms_coco_bbox_ap": _fmt2(metrics["ms_coco"].get("bbox_ap")),
        "ms_coco_segm_ap": _fmt2(metrics["ms_coco"].get("segm_ap")),
        "nao_bbox_ap": _fmt2(metrics["nao"].get("bbox_ap")),
        "coco_o_bbox_ap": _fmt2(metrics["coco_o"].get("avg_bbox_ap")),
        "coco_c_bbox_mpc": _fmt2(metrics["coco_c"].get("bbox_mpc")),
        "ocs_obj_mpc": _fmt2(metrics["ocs_coco"].get("obj_mpc")),
        "wandb_url": meta.get("wandb_url"),
        "repo_url": GITHUB_REPO,
        "paper_url": PAPER_URL,
        "train_command_template": train_cmd,
        "eval_command_template": eval_cmd,
        "config_json": json.dumps(cfg, separators=(",", ":")),
        "metadata_json": json.dumps(meta, separators=(",", ":")),
        "complexity_json": json.dumps(comp, separators=(",", ":")) if comp is not None else None,
        "training_env_json": json.dumps(train_env, separators=(",", ":")) if train_env is not None else None,
        "licensing_json": json.dumps(lic, separators=(",", ":")),
        "metrics_json": json.dumps(metrics, separators=(",", ":")),
    }
    return {k: str(v) for k, v in flat.items() if v is not None}


# ---------------------------------------------------------------------------
# 4. Safe Tar Extraction & Check 0 (metrics_<E>.json vs W&B CSV)
# ---------------------------------------------------------------------------

def find_run_source(run_name: str, runs_dirs: List[Path]) -> Optional[Path]:
    """Locate ``<dir>/<run_name>/<run_name>.tar`` (or extracted ``<dir>/<run_name>``) across dirs."""
    for base in runs_dirs:
        run_dir = base / run_name
        tar_path = run_dir / f"{run_name}.tar"
        if tar_path.is_file():
            return tar_path
        if run_dir.is_dir() and any(run_dir.glob("epoch_*.pth")):
            return run_dir
    return None


def _safe_extract(tar: tarfile.TarFile, member: tarfile.TarInfo, dest_dir: Path) -> Path:
    dest_root = dest_dir.resolve()
    target = (dest_root / member.name).resolve()
    if dest_root not in target.parents:
        raise ValueError(f"Unsafe tar member path outside destination: {member.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    src = tar.extractfile(member)
    if src is None:
        raise IOError(f"Failed to read tar member: {member.name}")
    with src, target.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    return target


def _parse_training_log(log_text: str) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Parse ``(training_env, train_cfg)`` from an MMEngine training log (skips val-only logs)."""
    if not re.search(r"(?:Epoch|Iter)\(train\)", log_text):
        return None
    parts = log_text.split("INFO - Config:", 1)
    header = parts[0]
    cfg_block = (
        re.split(r"\n\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}\s+-\s+mmengine\s+-", parts[1], maxsplit=1)[0]
        if len(parts) == 2 else ""
    )

    gpus = list(dict.fromkeys(re.findall(r"^\s*GPU\s+[\d,]+:\s*(.+?)\s*$", header, re.M)))
    ngpu = re.search(r"^\s*GPU number:\s*(\d+)", header, re.M)
    py = re.search(r"^\s*Python:\s*(\S+)", header, re.M)
    pt = re.search(r"^\s*PyTorch:\s*(\S+)", header, re.M)
    tv = re.search(r"^\s*TorchVision:\s*(\S+)", header, re.M)
    cuda = re.search(r"^\s*(?:-\s*)?CUDA Runtime\s+(\S+)", header, re.M)
    cudnn = re.search(r"^\s*(?:-\s*)?CuDNN\s+(\S+)", header, re.M)
    mme = re.search(r"^\s*MMEngine:\s*(\S+)", header, re.M)
    det = re.search(r"^\s*deterministic:\s*(True|False)", header, re.M)
    tf32 = re.search(r"^\s*cuda_matmul_allow_tf32:\s*(True|False)", header, re.M)
    if not gpus and not pt:
        return None

    env = {
        "gpus": gpus,
        "num_gpus": int(ngpu.group(1)) if ngpu else None,
        "python": py.group(1) if py else None,
        "pytorch": pt.group(1) if pt else None,
        "torchvision": tv.group(1) if tv else None,
        "cuda": cuda.group(1) if cuda else None,
        "cudnn": cudnn.group(1) if cudnn else None,
        "mmengine": mme.group(1) if mme else None,
        "deterministic": (det.group(1) == "True") if det else None,
        "allow_tf32": (tf32.group(1) == "True") if tf32 else None,
    }

    bw = re.search(r"^model_backbone_weights\s*=\s*['\"]([^'\"]+)['\"]", cfg_block, re.M)
    sd = re.search(r"^seed\s*=\s*(\d+)", cfg_block, re.M)
    ssd = re.search(r"^sampler_seed\s*=\s*(\d+)", cfg_block, re.M)
    dsd = re.search(r"^data_seed\s*=\s*(\d+)", cfg_block, re.M)
    train_cfg = {
        "backbone_weights": bw.group(1) if bw else None,
        "seed": int(sd.group(1)) if sd else None,
        "sampler_seed": int(ssd.group(1)) if ssd else None,
        "data_seed": int(dsd.group(1)) if dsd else None,
    }
    return env, train_cfg


def _merge_training_logs(
    parsed_logs: List[Tuple[Dict[str, Any], Dict[str, Any]]],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], List[str]]:
    """Merge chronological training log headers and flag any config conflicts across resumed segments."""
    if not parsed_logs:
        return None, {}, []
    merged_env = dict(parsed_logs[0][0])
    merged_cfg = dict(parsed_logs[0][1])
    conflicts: List[str] = []
    all_gpus: List[str] = []
    for env, tcfg in parsed_logs:
        for g in env.get("gpus", []):
            if g not in all_gpus:
                all_gpus.append(g)
        for k in ("num_gpus", "python", "pytorch", "torchvision", "cuda", "cudnn", "mmengine", "deterministic", "allow_tf32"):
            if merged_env.get(k) is None and env.get(k) is not None:
                merged_env[k] = env[k]
        for k in ("backbone_weights", "seed", "sampler_seed", "data_seed"):
            val = tcfg.get(k)
            if val is None:
                continue
            if merged_cfg.get(k) is None:
                merged_cfg[k] = val
            elif merged_cfg[k] != val:
                conflicts.append(f"Conflicting {k} across resumed training logs: {merged_cfg[k]!r} vs {val!r}")
    merged_env["gpus"] = all_gpus
    return {k: v for k, v in merged_env.items() if v is not None}, merged_cfg, conflicts


def _validate_training_meta(
    run_name: str,
    train_env: Optional[Dict[str, Any]],
    train_cfg: Dict[str, Any],
    conflicts: List[str],
) -> List[str]:
    """Validate ground-truth training log fields against ``BACKBONE_WEIGHTS`` and ``run_name``."""
    issues = list(conflicts)
    if train_env is None:
        issues.append("No training log (containing Epoch(train)/Iter(train)) found in archive")
        return issues

    bw = train_cfg.get("backbone_weights")
    if not bw:
        issues.append("Missing model_backbone_weights in training log Config dump")
    else:
        if bw not in BACKBONE_WEIGHTS and not bw.endswith(".random"):
            issues.append(f"backbone_weights '{bw}' not found in configs/weights_registry.py BACKBONE_WEIGHTS")
        suffix = bw.split(".")[-1]
        if f"_{suffix}_" not in run_name:
            issues.append(f"backbone_weights suffix '{suffix}' (from '{bw}') not found in run_name '{run_name}'")

    seeds = (train_cfg.get("seed"), train_cfg.get("sampler_seed"), train_cfg.get("data_seed"))
    if any(s is None for s in seeds):
        issues.append(f"Incomplete training seeds in training log Config dump: {seeds}")
    else:
        seed_tag = f"_{seeds[0]}_{seeds[1]}_{seeds[2]}_"
        if seed_tag not in run_name:
            issues.append(f"Training seeds '{seed_tag.strip('_')}' from log do not match run_name '{run_name}'")

    return issues


@dataclass
class RunArtifacts:
    """Files and training-log metadata extracted from one run archive or directory."""
    epoch: int
    ckpt_path: Optional[Path]
    metrics_path: Optional[Path]
    training_env: Optional[Dict[str, Any]]
    training_cfg: Dict[str, Any]
    log_conflicts: List[str]


def extract_last_epoch(
    source: Path,
    run_name: str,
    tmp_dir: Path,
    metrics_only: bool = False,
) -> RunArtifacts:
    """Extract highest ``epoch_<E>.pth``, matching ``metrics_<E>.json``, and training log metadata."""
    if source.is_dir():
        epochs = {int(m.group(1)): p for p in source.glob("epoch_*.pth") if (m := re.fullmatch(r"epoch_(\d+)\.pth", p.name))}
        if not epochs:
            raise FileNotFoundError(f"No epoch_*.pth found in {source}")
        last_ep = max(epochs)
        metrics_p = source / "metrics" / f"metrics_{last_ep}.json"
        if not metrics_p.is_file():
            metrics_p = source / "metrics" / "metrics_0.json"
        parsed_logs = []
        for lp in sorted(source.glob("*/*.log")):
            parsed = _parse_training_log(lp.read_text(encoding="utf-8", errors="ignore"))
            if parsed:
                parsed_logs.append(parsed)
        t_env, t_cfg, conflicts = _merge_training_logs(parsed_logs)
        return RunArtifacts(
            epoch=last_ep,
            ckpt_path=None if metrics_only else epochs[last_ep],
            metrics_path=metrics_p if metrics_p.is_file() else None,
            training_env=t_env,
            training_cfg=t_cfg,
            log_conflicts=conflicts,
        )

    with tarfile.open(source, "r") as tar:
        members = [m for m in tar.getmembers() if m.isfile()]
        prefix = f"{run_name}/" if any(m.name.startswith(f"{run_name}/") for m in members) else ""
        epochs: Dict[int, tarfile.TarInfo] = {}
        metrics_by_ep: Dict[int, tarfile.TarInfo] = {}
        log_members: List[Tuple[str, tarfile.TarInfo]] = []
        for m in members:
            rel = m.name[len(prefix):] if prefix and m.name.startswith(prefix) else m.name
            parts = Path(rel).parts
            if len(parts) == 1 and (em := re.fullmatch(r"epoch_(\d+)\.pth", parts[0])):
                epochs[int(em.group(1))] = m
            elif len(parts) == 2 and parts[0] == "metrics" and (mm := re.fullmatch(r"metrics_(\d+)\.json", parts[1])):
                metrics_by_ep[int(mm.group(1))] = m
            elif len(parts) == 2 and parts[1].endswith(".log"):
                log_members.append((rel, m))

        if not epochs:
            raise FileNotFoundError(f"No epoch_*.pth found in {source}")
        last_ep = max(epochs)
        ckpt_path = None if metrics_only else _safe_extract(tar, epochs[last_ep], tmp_dir)
        metrics_member = metrics_by_ep.get(last_ep) or metrics_by_ep.get(0)
        metrics_path = _safe_extract(tar, metrics_member, tmp_dir) if metrics_member is not None else None

        parsed_logs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        for _, lm in sorted(log_members, key=lambda kv: kv[0]):
            src = tar.extractfile(lm)
            if src is not None:
                parsed = _parse_training_log(src.read().decode("utf-8", errors="ignore"))
                if parsed:
                    parsed_logs.append(parsed)
        t_env, t_cfg, conflicts = _merge_training_logs(parsed_logs)
        return RunArtifacts(
            epoch=last_ep,
            ckpt_path=ckpt_path,
            metrics_path=metrics_path,
            training_env=t_env,
            training_cfg=t_cfg,
            log_conflicts=conflicts,
        )


def _flatten_numeric(obj: Any, prefix: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_flatten_numeric(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def verify_metrics_vs_csv(metrics_path: Path, csv_row: Dict[str, str], tol: float = 1e-4) -> Tuple[int, float]:
    """Check 0: verify stored ``metrics_<E>.json`` matches W&B CSV across all shared ``val.se_800.*`` cols."""
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    val_block = data.get("se_800", {}).get("val", {})
    stored_flat = _flatten_numeric(val_block)
    prefix = "val.se_800.val."

    compared, max_diff = 0, 0.0
    for col, raw in csv_row.items():
        if not col.startswith(prefix) or raw == "":
            continue
        rel = col[len(prefix):]
        if rel not in stored_flat:
            continue
        try:
            v_csv = float(raw)
        except ValueError:
            continue
        leaf = rel.rsplit(".", 1)[-1]
        scale = 1.0 if (leaf == "ER" or (".tide." in rel and not leaf.startswith("r"))) else 100.0
        diff = abs(stored_flat[rel] - v_csv) * scale
        compared += 1
        if diff > max_diff:
            max_diff = diff

    if compared == 0:
        raise RuntimeError(f"Check 0 found 0 overlapping val.se_800 columns in {metrics_path}")
    if max_diff > tol:
        raise RuntimeError(f"Check 0 FAILED ({compared} cols, max_diff={max_diff:.6f} > {tol}) for {metrics_path.name}")
    return compared, max_diff


# ---------------------------------------------------------------------------
# 5. Export Orchestration & Hugging Face Upload
# ---------------------------------------------------------------------------

def _save_manifest(manifest: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def stage_hf_docs(out_dir: Path, manifest: Dict[str, Any]) -> None:
    """Write ``LICENSE``, copy upstream non-permissive license files, and generate ``README.md``."""
    (out_dir / "LICENSE").write_text(build_model_licenses_md(), encoding="utf-8")
    lic_dst = out_dir / "licenses"
    lic_dst.mkdir(parents=True, exist_ok=True)
    for p in sorted((REPO_ROOT / "licenses").iterdir()):
        if p.is_file() and p.name != "THIRD_PARTY.md":
            shutil.copy2(p, lic_dst / p.name)
    generate_hf_card(manifest, out_dir / "README.md")


def upload_export(out_dir: Path, repo_id: str, dry_run: bool = False) -> None:
    """Upload an exported directory to Hugging Face Hub via ``HfApi.upload_large_folder``."""
    if not out_dir.is_dir():
        raise FileNotFoundError(f"Export directory not found: {out_dir}")
    files = sorted(
        p for p in out_dir.rglob("*")
        if p.is_file() and ".cache" not in p.relative_to(out_dir).parts
    )
    total_bytes = sum(p.stat().st_size for p in files)
    print(f"Upload target: https://huggingface.co/{repo_id}")
    print(f"Source dir:    {out_dir} ({len(files)} file(s), {fmt_mb(total_bytes)})")
    if dry_run:
        for p in files[:25]:
            print(f"  [DRY-RUN] {p.relative_to(out_dir)}")
        if len(files) > 25:
            print(f"  ... ({len(files) - 25} more)")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.upload_large_folder(repo_id=repo_id, folder_path=str(out_dir), repo_type="model")
    print("Upload complete.")


def _reuse_existing_safetensors(run_name: str, out_path: Path, record: Dict[str, Any]) -> None:
    """Populate file stats + validated training metadata from an already-converted ``.safetensors``."""
    from safetensors import safe_open

    with safe_open(str(out_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())
        meta = dict(f.metadata() or {})
    record["metadata"]["epoch"] = int(meta["epoch"]) if meta.get("epoch", "").isdigit() else meta.get("epoch")
    saved_cfg = json.loads(meta["config_json"]) if meta.get("config_json") else {}
    saved_env = json.loads(meta["training_env_json"]) if meta.get("training_env_json") else None
    for k in ("backbone_weights", "seed", "sampler_seed", "data_seed"):
        if k in saved_cfg:
            record["config"][k] = saved_cfg[k]
    if saved_env is not None:
        record["training_env"] = saved_env
    issues = _validate_training_meta(run_name, saved_env, record["config"], [])
    if issues:
        raise RuntimeError(f"Validation failed on reused '{run_name}' (re-run with --overwrite): {issues}")
    record.update({"sha256": sha256_file(out_path), "size_bytes": out_path.stat().st_size, "num_tensors": len(keys)})
    print(f"  Reused existing ({fmt_mb(record['size_bytes'])}, {len(keys)} tensors)")


def run_build(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).expanduser().resolve()
    runs_dirs = [Path(d).expanduser().resolve() for d in args.runs_dirs]
    with Path(args.results_csv).expanduser().resolve().open("r", encoding="utf-8") as f:
        csv_rows = {r["run_name"].strip(): r for r in csv.DictReader(f)}

    complexities = (
        json.loads(Path(args.complexities_json).expanduser().resolve().read_text(encoding="utf-8"))
        if args.complexities_json else None
    )
    wandb_urls = (
        json.loads(Path(args.wandb_urls).expanduser().resolve().read_text(encoding="utf-8"))
        if args.wandb_urls else None
    )

    catalog = build_study_catalog(args.studies)
    if args.runs:
        unknown = [r for r in args.runs if r not in catalog]
        if unknown:
            raise SystemExit(f"ERROR: Requested --runs not in selected studies: {unknown}")
        catalog = {r: catalog[r] for r in args.runs}

    missing_csv = [r for r in catalog if r not in csv_rows]
    if missing_csv:
        raise SystemExit(f"ERROR: {len(missing_csv)} catalog run(s) missing from results CSV: {missing_csv}")

    model_index = build_model_config_index(REPO_ROOT / "configs")
    manifest_path = out_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"repo_id": args.repo_id, "schema_version": 2, "models": {}}
    )
    manifest["repo_id"] = args.repo_id

    missing: List[str] = []
    warnings_summary: List[Tuple[str, str]] = []
    ema_runs: List[str] = []
    for idx, (run_name, spec) in enumerate(catalog.items(), 1):
        row = csv_rows[run_name]
        cfg = resolve_config(run_name, row, model_index)
        record = build_record(run_name, spec, row, cfg, complexities=complexities, wandb_urls=wandb_urls)
        source = find_run_source(run_name, runs_dirs)
        if source is None:
            missing.append(run_name)
            print(f"[{idx}/{len(catalog)}] MISSING archive: {run_name}")
            continue

        out_path = out_dir / record["filename"]
        print(f"\n[{idx}/{len(catalog)}] {run_name} -> {record['filename']}")

        if not args.dry_run and out_path.is_file() and not args.overwrite:
            _reuse_existing_safetensors(run_name, out_path, record)
            manifest["models"][run_name] = record
            _save_manifest(manifest, manifest_path)
            continue

        with tempfile.TemporaryDirectory(prefix="robdet_hf_") as tmp:
            art = extract_last_epoch(source, run_name, Path(tmp), metrics_only=args.dry_run)
            record["metadata"]["epoch"] = art.epoch
            for k in ("backbone_weights", "seed", "sampler_seed", "data_seed"):
                if art.training_cfg.get(k) is not None:
                    record["config"][k] = art.training_cfg[k]
            if art.training_env is not None:
                record["training_env"] = art.training_env
                gpus_str = ", ".join(art.training_env.get("gpus", [])) or "unknown"
                print(
                    f"  Train env: {art.training_env.get('num_gpus', '?')}x {gpus_str} | "
                    f"PyTorch {art.training_env.get('pytorch', '?')} | "
                    f"weights={art.training_cfg.get('backbone_weights')} | "
                    f"seeds=({art.training_cfg.get('seed')},{art.training_cfg.get('sampler_seed')},{art.training_cfg.get('data_seed')})"
                )

            issues = _validate_training_meta(run_name, art.training_env, art.training_cfg, art.log_conflicts)
            if art.metrics_path is None:
                issues.append(f"Check 0: no metrics_{art.epoch}.json (or metrics_0.json) inside {source.name}")
            else:
                try:
                    n_cols, max_diff = verify_metrics_vs_csv(art.metrics_path, row)
                    print(f"  Check 0 MATCH (epoch={art.epoch}, cols={n_cols}, max_diff={max_diff:.2e})")
                    csv_ep = int(float(row["epoch"])) if row.get("epoch") else None
                    if csv_ep is not None and csv_ep != art.epoch:
                        print(f"    [NOTE] W&B CSV epoch={csv_ep} != archive last epoch={art.epoch}, but all {n_cols} metrics match -> W&B epoch sync quirk only.")
                except RuntimeError as exc:
                    issues.append(str(exc))

            if issues:
                for msg in issues:
                    print(f"  [{'WARNING' if args.dry_run else 'ERROR'}] {msg}")
                    warnings_summary.append((run_name, msg))
                if not args.dry_run:
                    raise RuntimeError(f"Strict validation failed for '{run_name}': {'; '.join(issues)}")

            if args.dry_run:
                continue

            st_meta = record_to_safetensors_meta(record)
            info = convert_single(
                ckpt_path=art.ckpt_path,
                out_path=out_path,
                extra_meta=st_meta,
                verify=not args.no_verify,
                allow_pickle=True,
            )
            if info.get("has_ema"):
                ema_runs.append(run_name)
            record.update({
                "sha256": info["sha256"],
                "size_bytes": info["size_bytes"],
                "num_tensors": info["num_tensors"],
            })
            manifest["models"][run_name] = record
            _save_manifest(manifest, manifest_path)

    print(f"\nDone: {len(catalog) - len(missing)}/{len(catalog)} processed, {len(missing)} missing, {len(warnings_summary)} warning(s).")
    if ema_runs:
        print(f"[NOTE] {len(ema_runs)} run(s) also had ema_state_dict (exported state_dict): {ema_runs}")
    if warnings_summary:
        print("Warnings:")
        for rn, msg in warnings_summary:
            print(f"  - {rn}: {msg}")
    if missing:
        print("Missing:", missing)
        raise SystemExit(1)

    if not args.dry_run:
        stage_hf_docs(out_dir, manifest)
        print(f"Staged HF Model Card & LICENSE in {out_dir}")
        if args.sync_repo:
            _save_manifest(manifest, REPO_ROOT / "robdet" / "hub" / "manifest.json")
            update_github_model_zoo(manifest, REPO_ROOT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and upload the Hugging Face Model Zoo release.")
    parser.add_argument("--runs-dirs", nargs="+", default=[], help="One or more directories containing <run>/<run>.tar.")
    parser.add_argument("--results-csv", type=str, default=None, help="Path to main_results.csv (or main_results_with_tide.csv).")
    parser.add_argument("--complexities-json", type=str, default=None, help="Optional all_model_complexities.json.")
    parser.add_argument("--wandb-urls", type=str, default=None, help="Optional wandb_urls.json mapping run_name -> URL.")
    parser.add_argument("--out-dir", type=str, required=True, help="Output / export directory for HF staging.")
    parser.add_argument(
        "--studies", nargs="+", default=list(ALL_STUDIES),
        choices=list(ALL_STUDIES),
        help="Paper studies to export (default: all 12 studies = 276 unique models).",
    )
    parser.add_argument("--runs", nargs="+", default=None, help="Optional subset of run_names (e.g., for smoke testing).")
    parser.add_argument("--repo-id", type=str, default="JohannesTheo/robust-detection-baselines", help="HF repo ID.")
    parser.add_argument("--overwrite", action="store_true", help="Re-convert existing .safetensors files.")
    parser.add_argument("--no-verify", action="store_true", help="Skip bit-exact round-trip verification.")
    parser.add_argument("--sync-repo", action="store_true", help="Also sync robdet/hub/manifest.json and GitHub Model Zoo links.")
    parser.add_argument("--upload", action="store_true", help="Upload --out-dir to Hugging Face Hub.")
    parser.add_argument("--dry-run", action="store_true", help="Verify archives + Check 0 (or upload list) without writing/uploading.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.upload:
        upload_export(Path(args.out_dir).expanduser().resolve(), args.repo_id, dry_run=args.dry_run)
        return
    if not args.runs_dirs or not args.results_csv:
        raise SystemExit("ERROR: Specify --runs-dirs and --results-csv (or --upload).")
    run_build(args)


if __name__ == "__main__":
    main()
