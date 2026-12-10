"""Private-first, idempotent Hugging Face Hub publisher for quantized Theta releases.

Safety invariants:
- ``private=True`` is ALWAYS the default. Publishing publicly requires passing an explicit
  ``--public`` CLI flag or ``private=False`` keyword argument.
- Every required WeightSpacePipeline file, model card, and quantization manifest is validated
  locally before any network call.
- ``--dry-run`` performs full local validation and prints the upload plan without ever touching
  the network.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from specs import DEFAULT_HF_NAMESPACE, OFFICIAL_BACKBONES, RELEASE_VARIANTS, hf_repo_id

REQUIRED_RELEASE_FILES: tuple[str, ...] = (
    "config.json",
    "model/config.json",
    "model/model.safetensors",
    "preprocessing/lape_config.json",
    "preprocessing/lape_index.json",
    "preprocessing/lape.safetensors",
    "README.md",
    "quantization_manifest.json",
)

JSON_FILES_TO_PARSE: tuple[str, ...] = (
    "config.json",
    "model/config.json",
    "preprocessing/lape_config.json",
    "quantization_manifest.json",
)

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


@dataclass
class ValidationReport:
    release_dir: Path
    ok: bool
    missing_files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    file_count: int = 0
    total_bytes: int = 0
    sharded_weights: bool = False
    frontmatter: dict[str, Any] = field(default_factory=dict)


def _has_valid_model_weights(release_dir: Path) -> tuple[bool, bool]:
    """Return ``(present, is_sharded)`` for ``model/model.safetensors`` or sharded safetensors."""
    single = release_dir / "model" / "model.safetensors"
    if single.is_file() and single.stat().st_size > 0:
        return True, False
    index_file = release_dir / "model" / "model.safetensors.index.json"
    if index_file.is_file() and index_file.stat().st_size > 0:
        shards = list((release_dir / "model").glob("model-*-of-*.safetensors"))
        if shards and all(s.stat().st_size > 0 for s in shards):
            return True, True
    return False, False


def validate_release_dir(release_dir: str | Path, *, strict: bool = False) -> ValidationReport:
    """Validate that a local release directory contains all required WeightSpacePipeline artifacts."""
    root = Path(release_dir)
    report = ValidationReport(release_dir=root, ok=False)

    if not root.is_dir():
        report.errors.append(f"Release directory does not exist: {root}")
        if strict:
            raise FileNotFoundError(report.errors[0])
        return report

    for rel in REQUIRED_RELEASE_FILES:
        if rel == "model/model.safetensors":
            has_weights, is_sharded = _has_valid_model_weights(root)
            report.sharded_weights = is_sharded
            if not has_weights:
                report.missing_files.append(rel)
            continue
        p = root / rel
        if not p.is_file():
            report.missing_files.append(rel)
        elif p.stat().st_size == 0:
            report.errors.append(f"Required file is empty: {rel}")

    for rel in JSON_FILES_TO_PARSE:
        p = root / rel
        if p.is_file() and p.stat().st_size > 0:
            try:
                json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                report.errors.append(f"Invalid JSON in {rel}: {exc}")

    readme_path = root / "README.md"
    if readme_path.is_file() and readme_path.stat().st_size > 0:
        text = readme_path.read_text(encoding="utf-8")
        match = _FRONTMATTER_RE.match(text)
        if match is None:
            report.errors.append("README.md is missing YAML frontmatter delimited by '---'.")
        else:
            try:
                fm = yaml.safe_load(match.group(1))
                if not isinstance(fm, dict):
                    report.errors.append("README.md YAML frontmatter must parse to a mapping.")
                else:
                    report.frontmatter = fm
                    for req_key in ("license", "base_model", "library_name"):
                        if req_key not in fm:
                            report.errors.append(f"README.md frontmatter missing required key: {req_key!r}")
            except yaml.YAMLError as exc:
                report.errors.append(f"Invalid YAML frontmatter in README.md: {exc}")

    all_files = [p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    report.file_count = len(all_files)
    report.total_bytes = sum(p.stat().st_size for p in all_files)
    report.ok = (not report.missing_files) and (not report.errors)

    if strict and not report.ok:
        details = []
        if report.missing_files:
            details.append(f"missing={report.missing_files}")
        if report.errors:
            details.append(f"errors={report.errors}")
        raise ValueError(f"Release validation failed for {root}: {'; '.join(details)}")
    return report


def verify_hub_roundtrip(
    repo_id: str,
    *,
    token: str | None = None,
    load_pipeline: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    """Verify uploaded Hugging Face Hub repo via fresh ``hf_hub_download`` (and optional pipeline load)."""
    from huggingface_hub import hf_hub_download

    checked_files = (
        "config.json",
        "model/config.json",
        "preprocessing/lape_config.json",
        "README.md",
        "quantization_manifest.json",
    )
    downloaded: dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix="theta_hub_verify_") as tmpdir:
        for idx, rel in enumerate(checked_files, start=1):
            local = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=rel,
                    cache_dir=tmpdir,
                    token=token,
                )
            )
            downloaded[rel] = local.stat().st_size
            print(f"progress {idx}/{len(checked_files)} verify {rel}", flush=True)

        pipeline_loaded = False
        if load_pipeline:
            from theta import WeightSpacePipeline

            pipe = WeightSpacePipeline.from_pretrained(repo_id, cache_dir=tmpdir, token=token)
            if device != "cpu":
                pipe.to(device)
            pipeline_loaded = True

    return {
        "repo_id": repo_id,
        "verified_files": downloaded,
        "pipeline_loaded": pipeline_loaded,
    }


def publish_release(
    release_dir: str | Path,
    backbone: str,
    variant: str,
    *,
    namespace: str = DEFAULT_HF_NAMESPACE,
    private: bool = True,
    dry_run: bool = False,
    verify: bool = True,
    verify_load_pipeline: bool = False,
    commit_message: str | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Validate and upload a quantized Theta release directory to Hugging Face Hub.

    Defaults to ``private=True``. Never contacts the network when ``dry_run=True``.
    """
    repo_id = hf_repo_id(backbone, variant, namespace=namespace)
    report = validate_release_dir(release_dir, strict=True)

    plan: dict[str, Any] = {
        "repo_id": repo_id,
        "release_dir": str(report.release_dir),
        "private": bool(private),
        "dry_run": bool(dry_run),
        "file_count": report.file_count,
        "total_bytes": report.total_bytes,
        "sharded_weights": report.sharded_weights,
        "uploaded": False,
        "roundtrip": None,
    }

    if dry_run:
        print(
            f"[DRY-RUN] Validated {report.release_dir} -> {repo_id} "
            f"(private={private}, files={report.file_count}, bytes={report.total_bytes:,})",
            flush=True,
        )
        return plan

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )
    msg = commit_message or f"Upload {backbone}-{variant} quantized Theta release"
    commit_info = api.upload_folder(
        folder_path=str(report.release_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=msg,
        ignore_patterns=["*.tmp", "__pycache__", "__pycache__/*", ".DS_Store"],
    )
    plan["uploaded"] = True
    plan["commit_url"] = getattr(commit_info, "commit_url", None)

    if verify:
        plan["roundtrip"] = verify_hub_roundtrip(
            repo_id,
            token=token,
            load_pipeline=verify_load_pipeline,
        )
    return plan


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Publish a validated quantized Theta checkpoint to Hugging Face Hub (private by default)."
    )
    p.add_argument("--release-dir", required=True, help="Local directory containing the WeightSpacePipeline release.")
    p.add_argument("--backbone", required=True, choices=tuple(OFFICIAL_BACKBONES))
    p.add_argument("--variant", required=True, choices=RELEASE_VARIANTS)
    p.add_argument("--namespace", default=DEFAULT_HF_NAMESPACE)
    p.add_argument(
        "--public",
        action="store_true",
        default=False,
        help="Explicitly create/publish as a PUBLIC repo. Default is private=True.",
    )
    p.add_argument("--dry-run", action="store_true", help="Validate locally and print plan without network calls.")
    p.add_argument("--no-verify", action="store_true", help="Skip post-upload Hub round-trip check.")
    p.add_argument(
        "--verify-load-pipeline",
        action="store_true",
        help="Also run WeightSpacePipeline.from_pretrained(repo_id) during post-upload verification.",
    )
    p.add_argument("--commit-message", default=None)
    p.add_argument("--token", default=None)
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    result = publish_release(
        release_dir=args.release_dir,
        backbone=args.backbone,
        variant=args.variant,
        namespace=args.namespace,
        private=not args.public,
        dry_run=args.dry_run,
        verify=not args.no_verify,
        verify_load_pipeline=args.verify_load_pipeline,
        commit_message=args.commit_message,
        token=args.token,
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
