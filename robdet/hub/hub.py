import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_HF_REPO = "JohannesTheo/robust-detection-baselines"
MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"


def load_manifest() -> Dict[str, Any]:
    """Load ``robdet/hub/manifest.json``."""
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Hub manifest not found: {MANIFEST_PATH}")
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def list_models(
    experiment: Optional[str] = None,
    framework: Optional[str] = None,
    backbone: Optional[str] = None,
    contains: Optional[str] = None,
) -> List[str]:
    """List registered model IDs, with optional metadata filters."""
    models = load_manifest().get("models", {})
    out: List[str] = []
    for model_id, entry in models.items():
        meta = entry.get("metadata", {})
        matches_exp = (
            meta.get("experiment") == experiment
            or experiment in (meta.get("paper_studies") or [])
        )
        if experiment is not None and not matches_exp:
            continue
        if framework is not None and meta.get("framework") != framework:
            continue
        if backbone is not None and meta.get("backbone") != backbone:
            continue
        if contains is not None and contains.lower() not in model_id.lower():
            continue
        out.append(model_id)
    return sorted(out)


def get_model_info(model_id: str) -> Dict[str, Any]:
    """Return the manifest entry for a registered model ID."""
    manifest = load_manifest()
    models = manifest.get("models", {})
    if model_id not in models:
        raise KeyError(
            f"Model '{model_id}' not found in hub manifest ({len(models)} registered). "
            "Use robdet.hub.list_models() to inspect available models."
        )
    entry = dict(models[model_id])
    entry.setdefault("repo_id", manifest.get("repo_id", DEFAULT_HF_REPO))
    return entry


def parse_hf_uri(uri: str) -> Tuple[str, str, Optional[str]]:
    """Parse an ``hf://`` URI into ``(repo_id, filename, revision)``.

    Supported formats:
        - ``hf://<model_id>`` (resolved via ``robdet/hub/manifest.json``)
        - ``hf://<owner>/<repo>/<path/to/file.safetensors>``
        - ``hf://<owner>/<repo>@<revision>/<path/to/file.safetensors>``
    """
    if not uri.startswith("hf://"):
        raise ValueError(f"Expected URI starting with 'hf://', got: {uri}")

    body = uri[len("hf://"):].strip("/")
    parts = body.split("/") if body else []
    if len(parts) == 1:
        info = get_model_info(parts[0])
        return info["repo_id"], info["filename"], info.get("revision")

    if len(parts) < 3:
        raise ValueError(
            f"Invalid Hugging Face URI '{uri}'. Expected "
            "'hf://<owner>/<repo>/<filepath>' or 'hf://<model_id>'."
        )

    owner, repo_part = parts[0], parts[1]
    filename = "/".join(parts[2:])
    repo_name, revision = repo_part.split("@", 1) if "@" in repo_part else (repo_part, None)
    return f"{owner}/{repo_name}", filename, revision
