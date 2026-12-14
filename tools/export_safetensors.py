#!/usr/bin/env python3
"""Inspect, convert (.pth -> .safetensors), and bit-exact verify robdet checkpoints.

Note: This utility was generated with Google Antigravity and reviewed by the authors.

Examples:
    # Inspect a .pth or .safetensors checkpoint:
    python tools/export_safetensors.py --inspect /path/to/epoch_36.pth

    # Convert a .pth checkpoint to .safetensors with bit-exact round-trip verification:
    python tools/export_safetensors.py --ckpt /path/to/epoch_36.pth --out /tmp/model.safetensors
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def fmt_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def load_pth_checkpoint(path: Path, allow_pickle: bool = False) -> Dict[str, Any]:
    """Load a .pth checkpoint on CPU using robdet's safe globals when weights_only=True."""
    import torch
    import robdet.engine.runner.checkpoint  # noqa: F401  (registers safe globals)

    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=not allow_pickle)
    except Exception as exc:
        if not allow_pickle:
            raise RuntimeError(
                f"Failed to load '{path}' with weights_only=True: {exc}\n"
                "Re-run with --allow-pickle if this is a trusted local training checkpoint."
            ) from exc
        raise

    if not isinstance(ckpt, dict):
        raise TypeError(f"Expected dict checkpoint in '{path}', got {type(ckpt)}")
    return ckpt


def extract_state_dict(
    ckpt: Dict[str, Any],
    state_dict_key: str = "state_dict",
    strip_prefix: Optional[str] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Extract tensor state_dict from a checkpoint dict, returning (tensors, dropped_keys)."""
    import torch

    if state_dict_key in ckpt and isinstance(ckpt[state_dict_key], dict):
        raw = ckpt[state_dict_key]
    elif state_dict_key == "state_dict":
        if "model" in ckpt and isinstance(ckpt["model"], dict):
            raw = ckpt["model"]
        elif "model_state" in ckpt and isinstance(ckpt["model_state"], dict):
            raw = ckpt["model_state"]
        elif all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            raw = ckpt
        else:
            raise KeyError(f"No '{state_dict_key}' found. Top-level keys: {list(ckpt.keys())}")
    else:
        raise KeyError(f"Key '{state_dict_key}' not found. Top-level keys: {list(ckpt.keys())}")

    tensors: Dict[str, torch.Tensor] = {}
    dropped: List[str] = []
    for k, v in raw.items():
        if not isinstance(v, torch.Tensor):
            dropped.append(f"{k} ({type(v).__name__})")
            continue
        if state_dict_key == "ema_state_dict" and k == "steps":
            dropped.append("steps (EMA counter)")
            continue
        new_k = k[len(strip_prefix):] if (strip_prefix and k.startswith(strip_prefix)) else k
        tensors[new_k] = v
    return tensors, dropped


def prepare_for_safetensors(tensors: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Detach to CPU and clone any non-contiguous or shared-storage tensors."""
    seen_ptrs = set()
    cloned: List[str] = []
    out = {}
    for k, t in tensors.items():
        t_cpu = t.detach().cpu()
        needs_clone = not t_cpu.is_contiguous()
        if t_cpu.numel() > 0:
            storage = t_cpu.untyped_storage()
            ptr_key = (storage.data_ptr(), storage.nbytes())
            if ptr_key in seen_ptrs:
                needs_clone = True
            else:
                seen_ptrs.add(ptr_key)
        if needs_clone:
            t_cpu = t_cpu.clone().contiguous()
            cloned.append(k)
        out[k] = t_cpu
    return out, cloned


def verify_roundtrip(orig_tensors: Dict[str, Any], safetensors_path: Path) -> None:
    """Reload a saved .safetensors file and assert bit-exact equality for every tensor."""
    import torch
    from safetensors.torch import load_file

    reloaded = load_file(str(safetensors_path), device="cpu")
    if set(orig_tensors.keys()) != set(reloaded.keys()):
        raise AssertionError("Key mismatch after safetensors round-trip!")

    for k, t_orig in orig_tensors.items():
        t_new = reloaded[k]
        if t_orig.shape != t_new.shape or t_orig.dtype != t_new.dtype:
            raise AssertionError(
                f"Shape/dtype mismatch for '{k}': "
                f"{t_orig.shape}/{t_orig.dtype} vs {t_new.shape}/{t_new.dtype}"
            )
        t_cpu = t_orig.detach().cpu()
        if not torch.equal(t_cpu, t_new):
            # Handle identical NaN positions (torch.equal returns False for NaN == NaN)
            if t_cpu.is_floating_point() and torch.isnan(t_cpu).any():
                nan_ok = torch.equal(torch.isnan(t_cpu), torch.isnan(t_new))
                val_ok = torch.equal(t_cpu[~torch.isnan(t_cpu)], t_new[~torch.isnan(t_cpu)])
                if nan_ok and val_ok:
                    continue
            raise AssertionError(f"Bit-exact value mismatch for '{k}'!")


def inspect_checkpoint(path: Path, allow_pickle: bool = False) -> None:
    """Print a concise inspection summary for a .pth or .safetensors file."""
    import torch

    print(f"=== Inspecting: {path} ({fmt_mb(path.stat().st_size)}) ===")
    if path.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            dtypes = Counter(str(f.get_tensor(k).dtype) for k in f.keys())
            num_tensors = len(f.keys())
            meta = dict(f.metadata() or {})
        print(f"Tensors:  {num_tensors} | Dtypes: {dict(dtypes)}")
        print(f"Metadata: {json.dumps(meta, indent=2)}")
        return

    ckpt = load_pth_checkpoint(path, allow_pickle=allow_pickle)
    print(f"Top-level keys: {list(ckpt.keys())}")
    tensors, dropped = extract_state_dict(ckpt)
    dtypes = Counter(str(t.dtype) for t in tensors.values())
    _, shared_or_nc = prepare_for_safetensors(tensors)
    nan_keys = [k for k, t in tensors.items() if t.is_floating_point() and not torch.isfinite(t).all()]
    print(f"state_dict:     {len(tensors)} tensors | Dtypes: {dict(dtypes)}")
    if dropped:
        print(f"Dropped keys:   {dropped}")
    print(f"Cloned needed:  {len(shared_or_nc)} | Non-finite: {len(nan_keys)}")
    if isinstance(ckpt.get("ema_state_dict"), dict):
        print(f"[EMA DETECTED]  ema_state_dict has {len(ckpt['ema_state_dict'])} entries.")


def convert_single(
    ckpt_path: Path,
    out_path: Path,
    state_dict_key: str = "state_dict",
    strip_prefix: Optional[str] = None,
    extra_meta: Optional[Dict[str, str]] = None,
    verify: bool = True,
    allow_pickle: bool = False,
) -> Dict[str, Any]:
    """Convert one .pth checkpoint to .safetensors with optional bit-exact verification."""
    import torch
    from safetensors.torch import save_file

    ckpt = load_pth_checkpoint(ckpt_path, allow_pickle=allow_pickle)
    has_ema = isinstance(ckpt.get("ema_state_dict"), dict)
    if has_ema:
        print(f"  [WARNING] '{ckpt_path.name}' also contains 'ema_state_dict'; exporting '{state_dict_key}'.")

    tensors, dropped = extract_state_dict(ckpt, state_dict_key=state_dict_key, strip_prefix=strip_prefix)
    if dropped:
        print(f"  Dropped non-model entries: {dropped}")

    non_finite = [k for k, t in tensors.items() if t.is_floating_point() and not torch.isfinite(t).all()]
    if non_finite:
        print(f"  [WARNING] {len(non_finite)} tensor(s) contain NaN/Inf: {non_finite[:5]}")

    clean_tensors, cloned = prepare_for_safetensors(tensors)
    if cloned:
        print(f"  Cloned {len(cloned)} shared-storage/non-contiguous tensor(s)")

    # String-only safetensors header metadata
    meta: Dict[str, str] = {
        "format": "robdet-safetensors-v1",
        "source_file": ckpt_path.name,
        "state_dict_key": state_dict_key,
    }
    if isinstance(ckpt.get("meta"), dict):
        for mk in ("epoch", "iter", "mmengine_version"):
            if ckpt["meta"].get(mk) is not None:
                meta[mk] = str(ckpt["meta"][mk])
    if extra_meta:
        meta.update({str(k): str(v) for k, v in extra_meta.items() if v is not None})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    try:
        save_file(clean_tensors, str(tmp_path), metadata=meta)
        tmp_path.replace(out_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    if verify:
        verify_roundtrip(clean_tensors, out_path)

    src_bytes = ckpt_path.stat().st_size
    dst_bytes = out_path.stat().st_size
    digest = sha256_file(out_path)
    ratio = src_bytes / dst_bytes if dst_bytes > 0 else 0.0
    print(
        f"  Saved:  {out_path}\n"
        f"  Size:   {fmt_mb(src_bytes)} -> {fmt_mb(dst_bytes)} ({ratio:.2f}x smaller) | "
        f"{len(clean_tensors)} tensors | verified={verify}\n"
        f"  SHA256: {digest}"
    )

    return {
        "source": str(ckpt_path),
        "output": str(out_path),
        "size_bytes": dst_bytes,
        "source_size_bytes": src_bytes,
        "num_tensors": len(clean_tensors),
        "sha256": digest,
        "meta": meta,
        "has_ema": has_ema,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect and convert (.pth -> .safetensors) robdet checkpoints."
    )
    parser.add_argument("--inspect", type=str, default=None, help="Inspect a .pth or .safetensors file and exit.")
    parser.add_argument("--ckpt", type=str, default=None, help="Input .pth checkpoint path.")
    parser.add_argument("--out", type=str, default=None, help="Output .safetensors path.")
    parser.add_argument("--state-dict-key", type=str, default="state_dict", help="Dict key to export (default: state_dict).")
    parser.add_argument("--strip-prefix", type=str, default=None, help="Optional key prefix to strip (e.g. 'module.').")
    parser.add_argument("--meta", action="append", default=[], help="Extra metadata as key=value (repeatable).")
    parser.add_argument("--no-verify", action="store_true", help="Skip bit-exact round-trip verification.")
    parser.add_argument("--allow-pickle", action="store_true", help="Allow weights_only=False for legacy .pth files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.inspect:
        inspect_checkpoint(Path(args.inspect).expanduser().resolve(), allow_pickle=args.allow_pickle)
        return

    if not args.ckpt:
        raise SystemExit("ERROR: Specify --inspect <path> or --ckpt <path>. Run with -h for help.")

    ckpt_path = Path(args.ckpt).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve() if args.out else ckpt_path.with_suffix(".safetensors")
    extra_meta: Dict[str, str] = {}
    for item in args.meta:
        if "=" not in item:
            raise SystemExit(f"ERROR: --meta entries must be key=value, got: {item}")
        k, v = item.split("=", 1)
        extra_meta[k.strip()] = v.strip()

    convert_single(
        ckpt_path=ckpt_path,
        out_path=out_path,
        state_dict_key=args.state_dict_key,
        strip_prefix=args.strip_prefix,
        extra_meta=extra_meta,
        verify=not args.no_verify,
        allow_pickle=args.allow_pickle,
    )


if __name__ == "__main__":
    main()
