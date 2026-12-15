#!/usr/bin/env python3
"""Generate the Hugging Face Model Card (README.md), HF LICENSE, and GitHub Model Zoo tables.

Note: This release utility was generated with Google Antigravity and reviewed by the authors.

Reads a populated ``manifest.json`` so Hugging Face and GitHub stay 100% in sync.

Examples:
    # Regenerate HF README.md + LICENSE inside an export directory:
    python tools/generate_model_zoo.py --manifest /path/to/hf_export/manifest.json --hf-out /path/to/hf_export

    # Also update GitHub README.md and model_zoo/*.md with live Hugging Face links:
    python tools/generate_model_zoo.py --manifest robdet/hub/manifest.json --update-github
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
GITHUB_REPO = "https://github.com/JohannesTheo/robust-detection-baselines"
PAPER_URL = "https://openreview.net/forum?id=M2Kw5EHTsC"
WANDB_PROJECT_URL = "https://wandb.ai/theodoridis/robust-detection-baselines"

METRIC_COLS: List[Tuple[str, str, str]] = [
    ("ms_coco", "bbox_ap", "MS-COCO<br>AP<sup>b</sup>"),
    ("ms_coco", "segm_ap", "MS-COCO<br>AP<sup>m</sup>"),
    ("ms_coco", "boundary_ap", "MS-COCO<br>AP<sup>o</sup>"),
    ("nao", "bbox_ap", "NAO<br>AP<sup>b</sup>"),
    ("nao", "wo_bbox_ap", "NAO<br>w/o"),
    ("coco_o", "avg_bbox_ap", "COCO-O<br>AP<sup>b</sup>"),
    ("coco_o", "er", "COCO-O<br>ER"),
    ("coco_c", "bbox_mpc", "COCO-C<br>mPC"),
    ("coco_c", "bbox_rpc", "COCO-C<br>rPC"),
    ("ocs_coco", "obj_mpc", "OCS-obj<br>mPC"),
    ("ocs_coco", "obj_rpc", "OCS-obj<br>rPC"),
]


def _get_metric(entry: Dict[str, Any], bench: str, key: str) -> Optional[float]:
    return (entry.get("metrics", {}).get(bench) or {}).get(key)


def build_model_licenses_md() -> str:
    """Return the 3-layer licensing summary written to the HF repository LICENSE file."""
    return f"""# Model Weights License & Attribution

Checkpoints in this repository are fine-tuned models from **{GITHUB_REPO}** (TMLR 2026: *"Robustness and Out-of-Distribution Generalization in Object Detection and Instance Segmentation Models"*).

Model weight usage is governed by **three distinct layers**:

1. **Code / architecture license** (see [`licenses/THIRD_PARTY.md`]({GITHUB_REPO}/blob/main/licenses/THIRD_PARTY.md) in the GitHub repo)
2. **Upstream pretrained initialization weight license** (fine-tuned checkpoints may be derivative works of the upstream ImageNet initialization)
3. **Training dataset terms** (applies to all checkpoints)

Every `.safetensors` file header (`__metadata__`) and `manifest.json` entry records exact per-checkpoint `code_license`, `pretrained_weights_license`, `weights_license`, and `commercial_use_restricted` fields.

## Default License (Permissive Models)

Unless listed in the restricted table below, checkpoints released here are provided under the **Apache License 2.0**, subject to the underlying training dataset terms below.

## Models with Non-Commercial, Restricted, or Copyleft Terms

| Family | Code License | Pretrained Weights License | Effective License | Local License File |
|---|---|---|---|---|
| **FAN** | NVIDIA Source Code License-NC | NVIDIA Source Code License-NC | NVIDIA Source Code License-NC | [`licenses/FAN_LICENSE`](licenses/FAN_LICENSE) |
| **GC-ViT** | NVIDIA Source Code License-NC | CC-BY-NC-SA 4.0 / NVIDIA NC | NVIDIA NC / CC-BY-NC-SA 4.0 | [`licenses/GCVIT_LICENSE`](licenses/GCVIT_LICENSE) |
| **MPViT** | Dual GPL-3.0 / Commercial | Dual GPL-3.0 / Commercial | Dual GPL-3.0 / Commercial | [`licenses/MPVIT_LICENSE.md`](licenses/MPVIT_LICENSE.md) |
| **DiffusionDet** | CC-BY-NC 4.0 | TorchVision BSD-3-Clause | CC-BY-NC 4.0 | [`licenses/DIFFUSIONDET_LICENSE`](licenses/DIFFUSIONDET_LICENSE) |
| **SOLO v2** | Academic 2-Clause BSD (NC) | TorchVision BSD-3-Clause | Academic 2-Clause BSD (NC) | [`licenses/ADELAIDET_LICENSE`](licenses/ADELAIDET_LICENSE) |
| **ConvNeXt-V2** | MIT | CC-BY-NC 4.0 ([facebookresearch/ConvNeXt-V2](https://github.com/facebookresearch/ConvNeXt-V2)) | CC-BY-NC 4.0 | — |
| **HieraDet** | Apache-2.0 | CC-BY-NC 4.0 ([facebookresearch/hiera](https://github.com/facebookresearch/hiera)) | CC-BY-NC 4.0 | — |
| **ViTDet-B / L (MAE)** | Apache-2.0 | CC-BY-NC 4.0 ([facebookresearch/mae](https://github.com/facebookresearch/mae)) | CC-BY-NC 4.0 | — |

## Training & Evaluation Dataset Terms

- **ImageNet-1K / 21K:** Subject to ImageNet non-commercial research and educational access terms.
- **MS-COCO:** Annotations are licensed under CC-BY-4.0; images are subject to Flickr Terms of Use.
"""


ABLATION_PAGES: List[Dict[str, Any]] = [
    {
        "study": "hyperparameter_search",
        "file": "hyperparams.md",
        "title": "Hyperparameter & Baseline Search",
        "hf_summary": "Hyperparameter & Baseline Search (Mask R-CNN + ResNet-50 recipes)",
        "cols": [("Variant", "---")],
        "sort_by_ap": True,
        "intro": "ResNet-50 Mask R-CNN baseline exploration comparing normalization (`BN`, `FrozenBN`, `SyncBN`), ImageNet initializations (`Random`, `TV1`, `TV2`), augmentation pipelines (`HFlip`, `MS-MM`, `MS-D2`, `MS-DETR`, `LSJ`), optimizers (`SGD`, `AdamW`), schedules, and mixed precision (`AMP`), sorted by MS-COCO bbox AP.",
        "footnote": "*All models evaluated under `val.se_800` (0–100 scale). `SyncBN · TV2 · LSJ · AdamW 3x` is the aligned Mask R-CNN ResNet-50 baseline used throughout the main studies.*",
    },
    {
        "study": "noise_exploration",
        "file": "noise.md",
        "title": "Multi-Seed Variance (Noise Exploration)",
        "hf_summary": "Multi-Seed Variance / Noise Exploration (5 seeds across 7 models)",
        "cols": [("Model", "---"), ("Seed", ":---:")],
        "sort_by_ap": False,
        "intro": "Multi-seed runs (`0_0_0` through `4_4_4` for model, sampler, and dataloader seeds) measuring training variance across 5 Mask R-CNN backbones and 3 detection frameworks.",
        "figure_md": (
            "![Multi-Seed Variance (99% Confidence Intervals)](../assets/figures/noise_CI99.png)\n\n"
            "![Mean-Centered Multi-Seed Variance (99% Confidence Intervals)](../assets/figures/noise_CI99_mean.png)\n\n"
            "*99% Student's t confidence intervals across 5 random seeds: absolute performance (top) and mean-centered (bottom). Mask R-CNN with ResNet-50 is shown twice for comparison across both groups.*"
        ),
        "footnote": "*Grouped by model across 5 independent random seeds (`0_0_0`–`4_4_4`), evaluated under `val.se_800` (0–100 scale).*",
    },
    {
        "study": "bn_exploration",
        "file": "normalization.md",
        "title": "Normalization Ablations (BN / FrozenBN / SyncBN)",
        "hf_summary": "Normalization Ablations (BN / FrozenBN / SyncBN)",
        "cols": [("Backbone", "---"), ("Norm", ":---:")],
        "sort_by_ap": False,
        "intro": "Comparison of Batch Normalization (`BN`), Frozen Batch Normalization (`FrozenBN`), and Synchronized Batch Normalization (`SyncBN`) across Mask R-CNN backbones (3x LSJ).",
        "figure_md": (
            "![Backbone Ablations — Effect of Batch Statistics](../assets/figures/backbone_ablations.png)\n\n"
            "*Leftmost panel (\"Effect of Batch Statistics\"): Frozen vs. synchronized batch normalization (for ResNet-50, FrozenBatchNorm with frozen weights is prepended). Highlighted markers indicate models used in the main study.*"
        ),
        "footnote": "*Grouped by backbone, evaluated under `val.se_800` (0–100 scale).*",
    },
    {
        "study": "window_exploration",
        "file": "window.md",
        "title": "Window Size & Receptive Field Ablations",
        "hf_summary": "Window Size & Receptive Field Ablations (HorNet, MaxViT, FocalNet, Swin-v2)",
        "cols": [("Backbone", "---"), ("Window / RF", "---")],
        "sort_by_ap": False,
        "intro": "Effect of window size and receptive-field design across HorNet-T (`7×7` vs. Global Filter), MaxViT-T (`w7`/`w28`/`w32`), FocalNet-T (`SRF`/`LRF`), and Swin-v2-T (`w8`/`w16`) with Mask R-CNN (3x LSJ).",
        "figure_md": (
            "![Backbone Ablations — Window Size and Receptive Field](../assets/figures/backbone_ablations.png)\n\n"
            "*Second panel (\"Effect of ↑ Window Size\"): Swin-v2 (`w8`, `w16`), FocalNet (`srf`, `lrf`), MaxViT (`w7`, `w28`, `w32`), and HorNet (`7×7`, `gf`) from left to right per backbone. Highlighted markers indicate models used in the main study.*"
        ),
        "footnote": "*Grouped by backbone, evaluated under `val.se_800` (0–100 scale). Params (M) and MACs (G) measured at 1024×1024 (896×896 for MaxViT-T).*",
    },
    {
        "study": "query_ablation",
        "file": "query.md",
        "title": "Query & Feature-Scale Ablations",
        "hf_summary": "Query & Feature-Scale Ablations (default vs. 5-scale / 900-query)",
        "cols": [("Framework", "---"), ("Setting", "---")],
        "sort_by_ap": True,
        "intro": "Comparison of default multi-scale / query configurations against aligned 5-scale (`5ds`) / 900-query (DETA-style) configurations across query-based detectors (ResNet-50 SyncBN, 3x LSJ), sorted by MS-COCO bbox AP as in the paper table.",
        "footnote": "*Sorted by MS-COCO bbox AP (matching the paper table), evaluated under `val.se_800` (0–100 scale).*",
    },
    {
        "study": "neck_exploration",
        "file": "neck.md",
        "title": "Neck & Feature-Pyramid Ablations",
        "hf_summary": "Neck & Feature-Pyramid Ablations (SFP vs. FPN-4s / FP-FPN / FPN-lm)",
        "cols": [("Backbone", "---"), ("Neck", "---")],
        "sort_by_ap": False,
        "intro": "Feature pyramid comparisons (`SFP` vs. `FPN-4s`, plus `FP-FPN`, `FPN-lm`, `FPN`, `SFP` for Robust-ResNet) across plain-backbone and isotropic detectors (Mask R-CNN, 3x LSJ).",
        "figure_md": (
            "![Neck Ablations — SFP vs. FPN](../assets/figures/neck_ablations.png)\n\n"
            "*SFP (left) vs. 4-stage FPN (right) across non-hierarchical backbones; highlighted markers indicate models used in the main study. Dashes indicate datasets without mask/boundary annotations. ViTDet and TrVDet results shown here are trained without LLRD.*"
        ),
        "footnote": "*Grouped by backbone, evaluated under `val.se_800` (0–100 scale).*",
    },
    {
        "study": "micro_ablations",
        "file": "micro_ablations.md",
        "title": "Training Micro-Ablations (DropPath & LLRD)",
        "hf_summary": "Training Micro-Ablations (DropPath & LLRD sweeps + control pairs)",
        "subtables": [
            {
                "study": "droppath_ablation",
                "heading": "DropPath Rate Sweep",
                "cols": [("Backbone", "---"), ("DropPath", ":---:"), ("LLRD", ":---:")],
                "sort_by_ap": False,
                "intro": "Stochastic depth (`DropPath`) sweep across the 6 Mask R-CNN backbones evaluated in the paper (`0.0`–`0.4`, plus `0.5` for TransNeXt-T), including each backbone's default configuration.",
                "figure_md": (
                    "![DropPath Rate Sweep](../assets/figures/drop_path.png)\n\n"
                    "*DropPath rate sweep for models without a reference configuration (`0.1` selected as default on MS-COCO); TransNeXt-T (reference rate `0.4`) is shown as a control.*"
                ),
            },
            {
                "study": "llrd_ablation",
                "heading": "Layer-wise Learning Rate Decay (LLRD) Sweep",
                "cols": [("Backbone", "---"), ("LLRD", ":---:"), ("DropPath", ":---:")],
                "sort_by_ap": False,
                "intro": "LLRD sweep (`0.6`, `0.7`, `0.8`, `0.9`, and `off`) across the 4 ViT backbones evaluated in the paper.",
                "figure_md": "![Layer-wise Learning Rate Decay Sweep](../assets/figures/LLRD.png)",
            },
            {
                "study": "llrd_control_pairs",
                "heading": "Additional LLRD On/Off Control Pairs",
                "cols": [("Backbone", "---"), ("LLRD", ":---:"), ("DropPath", ":---:")],
                "sort_by_ap": False,
                "intro": "Additional control comparisons toggling each backbone's default LLRD (`0.95` or `0.85`) on vs. off.",
            },
        ],
        "intro": "Separate tables for the **DropPath** rate sweep, the **LLRD** sweep shown in the paper, and additional **LLRD on/off control pairs** (Mask R-CNN, 3x LSJ). Exact `DropPath` and `LLRD` values are parsed directly from each model config.",
        "footnote": "*Evaluated under `val.se_800` (0–100 scale). `LLRD = off` disables layer-wise learning rate decay; models shared between DropPath and LLRD sweeps link to the same single checkpoint on Hugging Face.*",
    },
    {
        "study": "additional_models",
        "file": "additional.md",
        "title": "Additional Exploratory Models (Not in Paper)",
        "hf_summary": "Additional Exploratory Models (not included in paper tables)",
        "cols": [("Model", "---"), ("Note", "---")],
        "sort_by_ap": True,
        "intro": "Auxiliary and exploratory models trained alongside the main benchmark studies (contributing to the 275+ models trained in this project) that were **not included in the paper tables**. A few diagnostic runs have partial OOD evaluations (`—`).",
        "footnote": "*Not included in the paper tables; sorted by MS-COCO bbox AP (`val.se_800`, 0–100 scale). `—` indicates benchmarks not evaluated for that exploratory run.*",
    },
]
ABLATION_BY_STUDY: Dict[str, Dict[str, Any]] = {}
for _cfg in ABLATION_PAGES:
    ABLATION_BY_STUDY[_cfg["study"]] = _cfg
    for _sub in _cfg.get("subtables", ()):
        ABLATION_BY_STUDY[_sub["study"]] = _sub


def _render_ablation_sections(
    manifest: Dict[str, Any],
    ab: Dict[str, Any],
    repo_id: str,
    link_mode: str,
    heading_level: str = "##",
) -> Tuple[int, List[str]]:
    """Render one ablation page (single table or multi-table sub-sections).

    Returns ``(unique_model_count, markdown_lines)``.
    """
    subtables = ab.get("subtables")
    if not subtables:
        ents = _study_entries(manifest, ab["study"])
        if not ents:
            return 0, []
        return len(ents), [render_study_table(ents, ab["study"], repo_id=repo_id, link_mode=link_mode)]

    seen_ids = set()
    lines: List[str] = []
    for sub in subtables:
        ents = _study_entries(manifest, sub["study"])
        if not ents:
            continue
        seen_ids.update(mid for mid, _ in ents)
        if lines:
            lines.append("")
        lines.extend([
            f"{heading_level} {sub['heading']} ({len(ents)} Models)",
            "",
            sub["intro"],
            "",
        ])
        if link_mode == "github" and sub.get("figure_md"):
            lines.extend([sub["figure_md"], ""])
        lines.append(render_study_table(ents, sub["study"], repo_id=repo_id, link_mode=link_mode))
    return len(seen_ids), lines


def _study_entries(manifest: Dict[str, Any], study: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Return manifest entries belonging to ``study`` in paper table order."""
    items = [
        (model_id, entry)
        for model_id, entry in manifest.get("models", {}).items()
        if study in entry.get("metadata", {}).get("paper_studies", [])
    ]
    sort_by_ap = (
        study in ("backbone_exploration", "framework_exploration")
        or ABLATION_BY_STUDY.get(study, {}).get("sort_by_ap", False)
    )
    if sort_by_ap:
        items.sort(key=lambda kv: (_get_metric(kv[1], "ms_coco", "bbox_ap") or -1.0), reverse=True)
    else:
        items.sort(
            key=lambda kv: (
                kv[1].get("metadata", {}).get("study_order", {}).get(study, 10**9),
                -(_get_metric(kv[1], "ms_coco", "bbox_ap") or -1.0),
            )
        )
    return items


def render_study_table(
    entries: List[Tuple[str, Dict[str, Any]]],
    study: str,
    repo_id: str,
    link_mode: str = "hf",
) -> str:
    """Render a paper study markdown table.

    ``link_mode``:
        - ``"hf"``: relative ``[ckpt](checkpoints/...)`` + full GitHub config links.
        - ``"github"``: full HF ``blob/main`` checkpoint links + relative ``../configs/models/...`` links.
    """
    is_backbone = study in ("backbone_exploration", "scale_exploration")
    is_combo = study == "backbone_x_framework"
    ablation_cfg = ABLATION_BY_STUDY.get(study)
    baseline_display = "ResNet-50" if is_backbone else ("Mask R-CNN" if study == "framework_exploration" else None)

    # Best rounded 1dp value per metric column (for bolding)
    best: Dict[Tuple[str, str], Optional[float]] = {}
    for bench, key, _ in METRIC_COLS:
        vals = [round(float(v), 1) for _, e in entries if (v := _get_metric(e, bench, key)) is not None]
        best[(bench, key)] = max(vals) if vals else None

    if ablation_cfg:
        headers = ["W&B", "HF", "#"] + [c for c, _ in ablation_cfg["cols"]]
        align = [":---:", ":---:", "---:"] + [a for _, a in ablation_cfg["cols"]]
    elif is_combo:
        headers = ["W&B", "HF", "#", "Backbone", "Framework", "Sched"]
        align = [":---:", ":---:", "---:", "---", "---", ":---:"]
    else:
        headers = ["W&B", "HF", "#", "Backbone" if is_backbone else "Framework"]
        align = [":---:", ":---:", "---:", "---"]
        if is_backbone:
            headers.append("Init")
            align.append(":---:")
    for _, _, col_hdr in METRIC_COLS:
        headers.append(col_hdr)
        align.append("---:")
    headers.extend(["Params<br>(M)", "MACs<br>(G)", "Config"])
    align.extend(["---:", "---:", ":---:"])

    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(align) + "|",
    ]

    for idx, (_, entry) in enumerate(entries, 1):
        meta = entry.get("metadata", {})
        cfg = entry.get("config", {})
        display_names = meta.get("display_names", {})

        wandb_url = meta.get("wandb_url")
        wb_cell = f"[run]({wandb_url})" if wandb_url else "—"

        filename = entry["filename"]
        if link_mode == "hf":
            hf_cell = f"[ckpt]({filename})"
            cfg_cell = f"[cfg]({GITHUB_REPO}/blob/main/configs/models/{cfg['model']})"
        else:
            hf_cell = f"[ckpt](https://huggingface.co/{repo_id}/blob/main/{filename})"
            cfg_cell = f"[cfg](../configs/models/{cfg['model']})"

        if ablation_cfg:
            labels = list(meta.get("study_labels", {}).get(study) or [display_names.get(study, meta.get("run_name", ""))])
            if study == "hyperparameter_search" and meta.get("run_name") == "mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x":
                labels[0] = f"**{labels[0]}** *(Baseline)*"
            row = [wb_cell, hf_cell, str(idx)] + labels
        elif is_combo:
            bb_name = meta.get("backbone_display") or meta.get("backbone", "")
            fw_name = meta.get("framework_display") or meta.get("framework", "")
            sched_lbl = meta.get("schedule_label") or ("1x" if "1x" in cfg.get("schedule", "") else "3x")
            if sched_lbl == "3x":
                bb_name, fw_name, sched_lbl = f"**{bb_name}**", f"**{fw_name}**", "**3x**"
            row = [wb_cell, hf_cell, str(idx), bb_name, fw_name, sched_lbl]
        else:
            name = display_names.get(study) or meta.get("display_name") or meta.get("run_name", "")
            name_cell = f"**{name}** *(Baseline)*" if baseline_display and name == baseline_display else name
            row = [wb_cell, hf_cell, str(idx), name_cell]
            if is_backbone:
                row.append(meta.get("init", "SL"))

        for bench, key, _ in METRIC_COLS:
            val = _get_metric(entry, bench, key)
            if val is None:
                row.append("—")
            else:
                txt = f"{float(val):.1f}"
                if best[(bench, key)] is not None and round(float(val), 1) == best[(bench, key)]:
                    txt = f"**{txt}**"
                row.append(txt)

        comp = entry.get("complexity") or {}
        params_m = comp.get("params_m")
        paper_sz = comp.get("paper_input_size")
        macs_g = comp.get("by_input_size", {}).get(paper_sz, {}).get("macs_g") if paper_sz else None
        row.append(f"{float(params_m):.1f}" if params_m is not None else "—")
        row.append(f"{float(macs_g):.0f}" if macs_g is not None else "—")
        row.append(cfg_cell)
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def generate_hf_card(manifest: Dict[str, Any], out_path: Path) -> None:
    """Write the Hugging Face Model Card (``README.md``) with embedded full tables."""
    repo_id = manifest.get("repo_id", "JohannesTheo/robust-detection-baselines")
    total_models = len(manifest.get("models", {}))
    bb_entries = _study_entries(manifest, "backbone_exploration")
    fw_entries = _study_entries(manifest, "framework_exploration")
    sc_entries = _study_entries(manifest, "scale_exploration")
    cb_entries = _study_entries(manifest, "backbone_x_framework")

    # Pick a clean example run for the quickstart snippet
    example_id = "mask_rcnn_r50_sbn_fpn_tv2_in1k_ms_coco_0_0_0_lsj_swin_mm_3x"
    if example_id not in manifest.get("models", {}) and manifest.get("models"):
        example_id = next(iter(manifest["models"]))
    example_cfg = manifest.get("models", {}).get(example_id, {}).get("config", {})
    ex_model = example_cfg.get("model", "mask_rcnn/mask_rcnn_r50_sbn_fpn.py")
    ex_dataset = example_cfg.get("dataset", "ms_coco.py")
    ex_train = example_cfg.get("train_pipeline", "train_lsj.py")
    ex_test = example_cfg.get("test_pipeline", "test_se_800.py")
    ex_sched = example_cfg.get("schedule", "swin_mm_3x.py")
    ex_amp = " --amp" if example_cfg.get("amp") else ""

    sections: List[str] = [
        "---",
        "license: other",
        "license_name: apache-2.0-and-third-party",
        "license_link: LICENSE",
        "pipeline_tag: object-detection",
        "tags:",
        "  - object-detection",
        "  - instance-segmentation",
        "  - robustness",
        "  - out-of-distribution",
        "  - mmdetection",
        "  - safetensors",
        "  - coco",
        "datasets:",
        "  - coco",
        "---",
        "",
        "# robust-detection-baselines",
        "",
        f"Pretrained `.safetensors` checkpoints for the TMLR 2026 paper "
        f"**\"Robustness and Out-of-Distribution Generalization in Object Detection and Instance Segmentation Models\"** "
        f"({total_models} checkpoints currently hosted).",
        "",
        f"- **Paper:** [OpenReview (TMLR)]({PAPER_URL})",
        f"- **Codebase:** [GitHub (`JohannesTheo/robust-detection-baselines`)]({GITHUB_REPO})",
        f"- **Logs & Curves:** [Weights & Biases]({WANDB_PROJECT_URL})",
        "- **Machine-Readable Index:** [`manifest.json`](manifest.json)",
        "",
        "## Quickstart",
        "",
        f"Install the codebase from [GitHub]({GITHUB_REPO}#installation), then evaluate any checkpoint directly via `hf://<run_name>`:",
        "",
        "```bash",
        "torchrun --standalone --nnodes=1 --nproc-per-node=8 train.py \\",
        "    --launcher pytorch \\",
        "    --data-root /path/to/datasets \\",
        f"    --model {ex_model} \\",
        f"    --dataset {ex_dataset} \\",
        "    --dataloader dataloader.py \\",
        f"    --train-pipeline {ex_train} \\",
        f"    --test-pipeline {ex_test} \\",
        f"    --schedule {ex_sched} \\",
        "    --val-only \\",
        f"    --model-weights hf://{example_id} \\",
        f"    --extra-datasets nao coco-o{ex_amp}",
        "```",
        "",
        "Browse registered models or inspect embedded checkpoint metadata in Python:",
        "",
        "```python",
        "from robdet.hub import list_models, get_model_info",
        "",
        "print(list_models(experiment='backbone_exploration'))",
        f"info = get_model_info('{example_id}')",
        "print(info['config'], info['metrics'], info['licensing'])",
        "```",
        "",
        "Every `.safetensors` file also embeds its config, metrics, licensing, W&B URL, and eval command directly in its header (`safetensors.safe_open(path).metadata()`).",
        "",
        "## Model Zoo",
        "",
        "*All scores follow the main paper tables under the shortest-edge 800 resize protocol (`1333×800`, logged as `val.se_800`, 0–100 scale): "
        "AP<sup>b</sup>/AP<sup>m</sup>/AP<sup>o</sup> = bbox / mask / boundary AP; NAO w/o = without OOD images; ER = effective robustness; "
        "OCS-obj = OCS-COCO stylized objects (feature space). Params (M) and MACs (G) measured at 1024×1024 (896×896 for MaxViT-T). "
        "Additional benchmarks (SAMA-COCO, COCO-ReM, per-shift COCO-O, COCO-C segm/boundary, full/background OCS-COCO, and 1280×800 complexity) "
        "are included in `manifest.json` and every `.safetensors` header; full TIDE and per-IoU breakdowns are on W&B.*",
        "",
    ]

    if bb_entries:
        bb_noun = "Backbone" if len(bb_entries) == 1 else "Backbones"
        sections.extend([
            f"### Backbone Exploration ({len(bb_entries)} {bb_noun} — Mask R-CNN, 3x LSJ)",
            "",
            render_study_table(bb_entries, "backbone_exploration", repo_id=repo_id, link_mode="hf"),
            "",
            "*Init: `SL` = ImageNet supervised, `MIM+` = EVA-02 MIM + CLIP, `FCMAE` = ConvNeXt-v2 FCMAE, `MAE+SL` = Hiera MAE + ImageNet supervised.*",
            "",
        ])

    if fw_entries:
        fw_noun = "Framework" if len(fw_entries) == 1 else "Frameworks"
        sections.extend([
            f"### Framework Exploration ({len(fw_entries)} {fw_noun} — ResNet-50, 3x LSJ)",
            "",
            render_study_table(fw_entries, "framework_exploration", repo_id=repo_id, link_mode="hf"),
            "",
        ])

    if sc_entries:
        sc_noun = "Model" if len(sc_entries) == 1 else "Models"
        sections.extend([
            f"### Scale Exploration ({len(sc_entries)} {sc_noun} — Mask R-CNN, 3x LSJ)",
            "",
            render_study_table(sc_entries, "scale_exploration", repo_id=repo_id, link_mode="hf"),
            "",
            "*Grouped by backbone family (ordered as in the paper Appendix). Init: `SL` = ImageNet-1K supervised, `IN21K` = ImageNet-21K supervised, `MAE` = Masked Autoencoder, `FCMAE` = ConvNeXt-v2 FCMAE.*",
            "",
        ])

    if cb_entries:
        cb_noun = "Model" if len(cb_entries) == 1 else "Models"
        sections.extend([
            f"### Backbone × Framework Combinations ({len(cb_entries)} {cb_noun} — 5×5 Grid, 1x) + Align-DETR TransNeXt-B (3x)",
            "",
            render_study_table(cb_entries, "backbone_x_framework", repo_id=repo_id, link_mode="hf"),
            "",
            "*Grouped by backbone: 5×5 backbone × framework combinations trained with 1x LSJ, plus Align-DETR + TransNeXt-B trained with 3x LSJ.*",
            "",
        ])

    ablation_blocks = [
        (ab, *_render_ablation_sections(manifest, ab, repo_id=repo_id, link_mode="hf", heading_level="####"))
        for ab in ABLATION_PAGES
    ]
    ablation_blocks = [(ab, count, body) for ab, count, body in ablation_blocks if count]
    if ablation_blocks:
        sections.extend(["### Ablations & Additional Studies", ""])
        for ab, count, body in ablation_blocks:
            sections.extend([
                "<details>",
                f"<summary><strong>{ab['hf_summary']} ({count} models)</strong></summary>",
                "",
                *body,
                "",
                ab["footnote"],
                "",
                "</details>",
                "",
            ])

    ckpt_dirs = sorted({
        Path(e["filename"]).parent.name
        for e in manifest.get("models", {}).values()
        if "filename" in e
    })
    ckpt_tree_lines = [
        f"    {'└──' if i == len(ckpt_dirs) - 1 else '├──'} {d}/<run>.safetensors"
        for i, d in enumerate(ckpt_dirs)
    ] or ["    └── <experiment>/<run>.safetensors"]

    sections.extend([
        "## Repository Layout",
        "",
        "```text",
        "├── README.md                              # This Model Card",
        "├── LICENSE                                # 3-layer model weights license summary",
        "├── manifest.json                          # Complete machine-readable catalog (configs, metrics, complexity, SHA256, licenses)",
        "├── licenses/                              # Upstream non-permissive license texts",
        "└── checkpoints/",
        *ckpt_tree_lines,
        "```",
        "",
        "*Checkpoints are stored once under their original W&B experiment folder (e.g., `baseline_exploration/` for `Mask R-CNN + ResNet-50`, `micro_ablations/` for LLRD-tuned ViT variants) and linked from every paper table in which they appear.*",
        "",
        "## Licensing & Reproducibility Notes",
        "",
        "- **Licensing:** Permissive checkpoints are released under **Apache-2.0** (subject to ImageNet/MS-COCO dataset terms); "
        "non-commercial/copyleft checkpoints (`FAN`, `GC-ViT`, `MPViT`, `DiffusionDet`, `SOLO v2`, `ConvNeXt-V2`, `HieraDet`, `ViTDet-B/L MAE`) "
        "carry their upstream license terms in [`LICENSE`](LICENSE), `manifest.json`, and each `.safetensors` header.",
        "- **DiffusionDet evaluation:** Pass `--fixed-val-seed 0`, `1`, `2` and average across the 3 fixed proposal seeds.",
        "- **Cross-GPU precision:** Re-evaluating across different GPU architectures (e.g., A100 → RTX 4000 Ada) shows `≤ 0.03` MS-COCO AP FP32 variance.",
        "",
        "## Citation",
        "",
        "```bibtex",
        "@article{",
        "  theodoridis2026robustness,",
        "  title={Robustness and Out-of-Distribution Generalization in Object Detection and Instance Segmentation Models},",
        "  author={Johannes Theodoridis and Johannes Maucher and Andreas Schilling},",
        "  journal={Transactions on Machine Learning Research},",
        "  issn={2835-8856},",
        "  year={2026},",
        f"  url={{{PAPER_URL}}},",
        "  note={}",
        "}",
        "```",
        "",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(sections), encoding="utf-8")


def _replace_hf_column_in_markdown(md_path: Path, ckpt_url_by_wandb: Dict[str, str]) -> int:
    """Replace ``| soon |`` (or an existing ``| [ckpt](...) |``) on rows matched by unique W&B run URL."""
    hf_cell_pat = re.compile(r"\|\s*(?:soon|\[ckpt\]\([^)]+\))\s*\|")
    wb_pat = re.compile(r"\[run\]\((https://wandb\.ai/[^)]+)\)")
    lines = md_path.read_text(encoding="utf-8").splitlines()
    updated = 0
    new_lines: List[str] = []
    for line in lines:
        if line.startswith("|") and hf_cell_pat.search(line):
            m = wb_pat.search(line)
            if m and m.group(1) in ckpt_url_by_wandb:
                new_line = hf_cell_pat.sub(f"| [ckpt]({ckpt_url_by_wandb[m.group(1)]}) |", line, count=1)
                if new_line != line:
                    updated += 1
                line = new_line
        new_lines.append(line)
    md_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return updated


def _write_github_study_page(
    manifest: Dict[str, Any],
    study: str,
    title: str,
    intro: str,
    footnote: str,
    nav_links: str,
    out_path: Path,
    figure_md: Optional[str] = None,
) -> int:
    """Generate a standalone GitHub ``model_zoo/<study>.md`` page from ``manifest.json``."""
    entries = _study_entries(manifest, study)
    if not entries:
        return 0
    repo_id = manifest.get("repo_id", "JohannesTheo/robust-detection-baselines")
    table = render_study_table(entries, study, repo_id=repo_id, link_mode="github")
    parts = [
        f"# {title} ({len(entries)} Models)",
        "",
        nav_links,
        "",
        intro,
        "",
    ]
    if figure_md:
        parts.extend([figure_md, ""])
    parts.extend([
        table,
        "",
        footnote,
        "",
    ])
    content = "\n".join(parts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return len(entries)


def update_github_model_zoo(manifest: Dict[str, Any], repo_root: Path = REPO_ROOT) -> None:
    """Update GitHub README.md and model_zoo/*.md pages with live HF links."""
    repo_id = manifest.get("repo_id", "JohannesTheo/robust-detection-baselines")
    models = manifest.get("models", {})

    # Map unique per-run W&B URL -> HF blob URL (safe across 1x vs 3x / multi-seed runs sharing a config)
    ckpt_url_by_wandb: Dict[str, str] = {}
    for entry in models.values():
        wb_url = entry.get("metadata", {}).get("wandb_url")
        if wb_url:
            ckpt_url_by_wandb[wb_url] = f"https://huggingface.co/{repo_id}/blob/main/{entry['filename']}"

    for rel in ("README.md", "model_zoo/backbones.md", "model_zoo/frameworks.md"):
        p = repo_root / rel
        if p.is_file():
            n = _replace_hf_column_in_markdown(p, ckpt_url_by_wandb)
            print(f"  Updated {n} HF link(s) in {rel}")

    n_sc = _write_github_study_page(
        manifest=manifest,
        study="scale_exploration",
        title="Scale Exploration",
        intro=(
            f"All 28 scaling-ladder backbones trained with **Mask R-CNN** under aligned settings (**3x LSJ**, AdamW) "
            f"and evaluated under the shortest-edge 800 resize protocol (`1333×800`, logged as `val.se_800`), "
            f"grouped by backbone family as in the paper Appendix. Per-run logs are linked on "
            f"[Weights & Biases]({WANDB_PROJECT_URL}), and pretrained `.safetensors` checkpoints are hosted on "
            f"[Hugging Face](https://huggingface.co/{repo_id})."
        ),
        footnote=(
            "*Metrics follow the paper tables (`val.se_800`, 0–100 scale): AP<sup>b</sup>/AP<sup>m</sup>/AP<sup>o</sup> = "
            "bbox / mask / boundary AP; NAO w/o = without OOD images; ER = effective robustness; OCS-obj = OCS-COCO stylized objects (feature space). "
            "Init: `SL` = ImageNet-1K supervised, `IN21K` = ImageNet-21K supervised, `MAE` = Masked Autoencoder, `FCMAE` = ConvNeXt-v2 FCMAE. "
            "Params (M) and MACs (G) measured at 1024×1024 (896×896 for MaxViT-T).*"
        ),
        nav_links=(
            "[← Back to README](../README.md#model-zoo) · "
            "[Backbones (44)](backbones.md) · [Frameworks (33)](frameworks.md) · [Combinations (26)](combinations.md)"
        ),
        figure_md=(
            "![Backbone Scaling vs. Parameter Count](../assets/figures/mask_rcnn_scaled_params_main.png)\n\n"
            "![Backbone Scaling vs. Inference Latency](../assets/figures/mask_rcnn_scaled_latency_main.png)\n\n"
            "*Backbone scaling with Mask R-CNN vs. parameter count (top) and inference latency (bottom). MViT-v2-L and SMT-L use supervised IN21K initialization; ViTDet and ConvNeXt-v2 are pretrained with MAE and FCMAE on IN1K.*"
        ),
        out_path=repo_root / "model_zoo" / "scale.md",
    )
    if n_sc:
        print(f"  Generated model_zoo/scale.md ({n_sc} models)")

    n_cb = _write_github_study_page(
        manifest=manifest,
        study="backbone_x_framework",
        title="Backbone × Framework Combinations",
        intro=(
            f"5×5 backbone × framework combinations trained with **1x LSJ**, plus **Align-DETR + TransNeXt-B** "
            f"trained with **3x LSJ**, evaluated under the shortest-edge 800 resize protocol "
            f"(`1333×800`, logged as `val.se_800`) and grouped by backbone. Per-run logs are linked on "
            f"[Weights & Biases]({WANDB_PROJECT_URL}), and pretrained `.safetensors` checkpoints are hosted on "
            f"[Hugging Face](https://huggingface.co/{repo_id})."
        ),
        footnote=(
            "*Metrics follow the paper tables (`val.se_800`, 0–100 scale): AP<sup>b</sup>/AP<sup>m</sup>/AP<sup>o</sup> = "
            "bbox / mask / boundary AP; NAO w/o = without OOD images; ER = effective robustness; OCS-obj = OCS-COCO stylized objects (feature space). "
            "Params (M) and MACs (G) measured at 1024×1024 where profiled.*"
        ),
        nav_links=(
            "[← Back to README](../README.md#model-zoo) · "
            "[Backbones (44)](backbones.md) · [Frameworks (33)](frameworks.md) · [Scale (28)](scale.md)"
        ),
        figure_md=(
            "![Backbone × Framework Combinations](../assets/figures/scaled_frameworks_2.png)\n\n"
            "*Compositional effect of the 5×5 backbone × framework combinations trained with a 1x (12-epoch) schedule (the 3x Align-DETR + TransNeXt-B run in the table below is not plotted).*"
        ),
        out_path=repo_root / "model_zoo" / "combinations.md",
    )
    if n_cb:
        print(f"  Generated model_zoo/combinations.md ({n_cb} models)")

    for ab in ABLATION_PAGES:
        count, body = _render_ablation_sections(manifest, ab, repo_id=repo_id, link_mode="github", heading_level="##")
        if not count:
            continue
        out_path = repo_root / "model_zoo" / ab["file"]
        nav_links = (
            "[← Back to README](../README.md#model-zoo) · "
            "[Backbones (44)](backbones.md) · [Frameworks (33)](frameworks.md) · "
            "[Scale (28)](scale.md) · [Combinations (26)](combinations.md)"
        )
        intro = (
            f"{ab['intro']} Per-run logs are linked on "
            f"[Weights & Biases]({WANDB_PROJECT_URL}), and pretrained `.safetensors` checkpoints are hosted on "
            f"[Hugging Face](https://huggingface.co/{repo_id})."
        )
        parts = [
            f"# {ab['title']} ({count} Models)",
            "",
            nav_links,
            "",
            intro,
            "",
        ]
        if ab.get("figure_md"):
            parts.extend([ab["figure_md"], ""])
        parts.extend([
            *body,
            "",
            ab["footnote"],
            "",
        ])
        content = "\n".join(parts)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(content, encoding="utf-8")
        print(f"  Generated model_zoo/{ab['file']} ({count} models)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HF Model Card, LICENSE, and update GitHub Model Zoo links.")
    parser.add_argument("--manifest", type=str, required=True, help="Path to populated manifest.json.")
    parser.add_argument("--hf-out", type=str, default=None, help="HF export dir where README.md and LICENSE are written.")
    parser.add_argument("--update-github", action="store_true", help="Update GitHub README.md & model_zoo/*.md links.")
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).expanduser().resolve().read_text(encoding="utf-8"))

    if args.hf_out:
        hf_dir = Path(args.hf_out).expanduser().resolve()
        generate_hf_card(manifest, hf_dir / "README.md")
        (hf_dir / "LICENSE").write_text(build_model_licenses_md(), encoding="utf-8")
        print(f"Wrote {hf_dir / 'README.md'} and {hf_dir / 'LICENSE'}")

    if args.update_github:
        update_github_model_zoo(manifest, REPO_ROOT)


if __name__ == "__main__":
    main()
