"""CPU-only verification tests for hf_release.eval and hf_release.cards.

Tests:
1. Exact LAPEStore key coverage (0 missing) for all 7 official evaluation networks
   — including ``WinKawaks/vit-small-patch16-224`` mapped via ``ThetaStateDictAdapter`` —
   plus ``SmallCNN`` against the cached ``weightspacelabs/theta-3B`` ``LAPEStore``.
2. Core evaluation math helpers (weight R² / rel-L2, masked 128-d pooled embeddings,
   bidirectional ViT key mapping, latent LR resolution).
3. Model card YAML frontmatter compliance and full markdown rendering from mock
   manifest / eval / latent_opt / kernel-bench JSONs.
4. Publisher ``--dry-run`` validation, missing-file detection, and ``private=True`` default.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from unittest import mock

import pytest
import torch
import yaml
from theta.lape import LAPEStore, layer_string

from cards.generator import (
    HF_ALLOWED_BASE_MODEL_RELATIONS,
    build_frontmatter,
    generate_model_card,
    write_model_card,
)
from cards.publish import (
    REQUIRED_RELEASE_FILES,
    _parse_args as publish_parse_args,
    publish_release,
    validate_release_dir,
)
from eval.latent_opt import OFFICIAL_10_SEEDS, SmallCNN, resolve_latent_lr
from eval.reconstruction import (
    EVAL_NETWORK_NAMES,
    EVAL_NETWORK_SPECS,
    ThetaStateDictAdapter,
    compute_embedding_preservation,
    compute_pooled_embedding,
    compute_weight_metrics,
    from_theta_vit_key,
    load_eval_network,
    to_theta_vit_key,
)
from eval.smoothness import (
    DEFAULT_NOISE_LEVELS,
    compute_smoothness_auc,
    perturb_latent_window,
)
from specs import EVAL_EXCLUSION_PATTERNS, OFFICIAL_BACKBONES, RELEASE_VARIANTS, hf_repo_id


def _find_cached_theta3b_preprocessing() -> Path:
    hub_cache = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))
    snaps_root = hub_cache / "models--weightspacelabs--theta-3B" / "snapshots"
    if not snaps_root.is_dir():
        pytest.skip(f"Cached weightspacelabs/theta-3B snapshots not found at {snaps_root}")
    for snap in sorted(snaps_root.iterdir(), reverse=True):
        prep = snap / "preprocessing"
        if (prep / "lape_index.json").is_file() and (prep / "lape.safetensors").is_file():
            return prep
    pytest.skip(f"No theta-3B preprocessing/lape_index.json found under {snaps_root}")


@pytest.fixture(scope="module")
def theta3b_lape_store() -> LAPEStore:
    return LAPEStore(_find_cached_theta3b_preprocessing())


# ---------------------------------------------------------------------------
# 1. Exact LAPEStore Key Coverage for ALL 7 Eval Networks + SmallCNN
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "net_name,expected_float_keys",
    [
        ("resnet18_cifar10", 102),
        ("resnet18_cifar100", 102),
        ("vit_s_cifar10", 152),
        ("resnet18_imagenet", 102),
        ("resnet50_imagenet", 267),
        ("vit_s_imagenet", 152),
        ("gpt2_lm1b", 76),
    ],
)
def test_lape_coverage_all_7_eval_networks(
    theta3b_lape_store: LAPEStore,
    net_name: str,
    expected_float_keys: int,
) -> None:
    model, adapter = load_eval_network(net_name)
    encode_target = adapter if adapter is not None else model
    sd = encode_target.state_dict()
    float_strings = [
        layer_string(k, tuple(v.shape))
        for k, v in sd.items()
        if torch.is_tensor(v) and v.is_floating_point() and v.numel()
    ]
    assert len(float_strings) == expected_float_keys, (
        f"{net_name}: expected {expected_float_keys} float keys, got {len(float_strings)}"
    )
    hits = theta3b_lape_store.lookup(float_strings)
    missing = [s for s in float_strings if s not in hits]
    assert missing == [], f"{net_name}: {len(missing)} missing LAPE keys, e.g. {missing[:5]}"


def test_vit_s_imagenet_and_gpt2_tied_weight_adapter(
    theta3b_lape_store: LAPEStore,
) -> None:
    """Verify official timm ViT-S direct LAPE coverage, GPT-2 tied-weight dedup, and legacy ViT key mapping."""
    vit_model, vit_adapter = load_eval_network("vit_s_imagenet")
    assert vit_adapter is None
    vit_sd = vit_model.state_dict()
    vit_strs = [layer_string(k, tuple(v.shape)) for k, v in vit_sd.items() if v.is_floating_point()]
    assert len(vit_strs) == 152
    assert len(theta3b_lape_store.lookup(vit_strs)) == 152

    gpt2_model, gpt2_adapter = load_eval_network("gpt2_lm1b")
    assert isinstance(gpt2_adapter, ThetaStateDictAdapter)
    theta_sd = gpt2_adapter.state_dict()
    assert "lm_head.weight" not in theta_sd
    assert "transformer.wte.weight" in theta_sd
    assert len(theta_sd) == 76
    assert sum(v.numel() for v in theta_sd.values() if v.is_floating_point()) == 7_753_856

    restored_sd = gpt2_adapter.to_wrapped_state_dict(theta_sd)
    orig_sd = gpt2_model.state_dict()
    assert set(restored_sd.keys()) == set(orig_sd.keys())
    assert torch.equal(restored_sd["lm_head.weight"], restored_sd["transformer.wte.weight"])
    for k, orig_t in orig_sd.items():
        assert torch.equal(restored_sd[k], orig_t), f"Mismatch on key {k}"

    # Verify legacy HF ViT key mapping helpers remain bijective and idempotent.
    sample_v5 = "vit.layers.7.attention.q_proj.weight"
    sample_v4 = "vit.encoder.layer.7.attention.attention.query.weight"
    assert to_theta_vit_key(sample_v5) == sample_v4
    assert to_theta_vit_key(sample_v4) == sample_v4  # idempotent
    assert from_theta_vit_key(sample_v4) == sample_v5
    assert from_theta_vit_key(sample_v5) == sample_v5


def test_smoothness_helpers_and_official_10_seeds() -> None:
    assert OFFICIAL_10_SEEDS == tuple(range(2000, 2010))
    assert len(DEFAULT_NOISE_LEVELS) == 21
    assert DEFAULT_NOISE_LEVELS[0] == pytest.approx(0.0)
    assert DEFAULT_NOISE_LEVELS[-1] == pytest.approx(0.4)

    z0 = torch.ones((4, 128))
    eps = torch.full((4, 128), 2.0)
    assert torch.allclose(perturb_latent_window(z0, eps, 0.0, 0.95), z0)
    assert torch.allclose(perturb_latent_window(z0, eps, 1.0, 0.95), 0.95 * eps)
    assert compute_smoothness_auc([0.0, 0.2, 0.4], [100.0, 50.0, 0.0]) == pytest.approx(50.0)


def test_smallcnn_lape_coverage(theta3b_lape_store: LAPEStore) -> None:
    net = SmallCNN()
    float_strings = [
        layer_string(k, tuple(v.shape))
        for k, v in net.state_dict().items()
        if v.is_floating_point() and v.numel()
    ]
    assert len(float_strings) == 8
    hits = theta3b_lape_store.lookup(float_strings)
    assert len(hits) == 8


# ---------------------------------------------------------------------------
# 2. Eval Helper Unit Tests
# ---------------------------------------------------------------------------


def test_weight_metrics_and_embedding_pooling() -> None:
    orig = {"a": torch.tensor([[1.0, 2.0], [3.0, 4.0]]), "step": torch.tensor(5, dtype=torch.int64)}
    exact = compute_weight_metrics(orig, orig)
    assert exact["weight_r2"] == pytest.approx(1.0)
    assert exact["weight_rel_l2"] == pytest.approx(0.0)
    assert exact["num_float_params"] == 4

    noisy = {"a": orig["a"] + 0.1, "step": orig["step"]}
    pert = compute_weight_metrics(orig, noisy)
    assert 0.95 < pert["weight_r2"] < 1.0
    assert pert["weight_rel_l2"] > 0.0

    # Masked 128-d pooled embedding excludes padded tokens
    from theta import EncodedModel
    from theta.windowing import Window

    z_w0 = torch.cat([torch.ones(3, 128), torch.full((5, 128), 999.0)], dim=0)
    mask_w0 = torch.zeros(8, 256, dtype=torch.bool)
    mask_w0[:3, :] = True
    w0 = Window(tokens=torch.zeros(8, 256), mask=mask_w0, pos=torch.zeros(8, 3, dtype=torch.int32))
    enc = EncodedModel(latents=[z_w0], state_dict={})
    pooled, n_valid = compute_pooled_embedding(enc, [w0])
    assert n_valid == 3
    assert pooled.shape == (128,)
    assert torch.allclose(pooled, torch.ones(128))

    pres = compute_embedding_preservation(pooled, torch.ones(128))
    assert pres["embedding_cosine_sim_128d"] == pytest.approx(1.0, abs=1e-6)
    assert pres["embedding_rel_l2_vs_fp32"] == pytest.approx(0.0, abs=1e-6)


def test_resolve_latent_lr() -> None:
    assert resolve_latent_lr("theta-3B") == pytest.approx(0.02)
    assert resolve_latent_lr("theta-1B") == pytest.approx(0.03)
    assert resolve_latent_lr("theta-200M") == pytest.approx(0.03)
    assert resolve_latent_lr("theta-3B", explicit_lr=0.015) == pytest.approx(0.015)


# ---------------------------------------------------------------------------
# 3. Model Card YAML Frontmatter & Rendering Tests
# ---------------------------------------------------------------------------


def _mock_eval_json() -> dict:
    nets = {}
    mock_vals = {
        "resnet18_cifar10": (86.3, 82.9, 84.3, 0.9612, 0.9994),
        "resnet18_cifar100": (69.6, 60.1, 65.2, 0.9124, 0.9991),
        "vit_s_cifar10": (85.1, 73.1, 81.6, 0.9531, 0.9993),
        "resnet18_imagenet": (69.7, 52.1, 62.2, 0.9410, 0.9990),
        "resnet50_imagenet": (76.3, 60.2, 67.1, 0.9588, 0.9992),
        "vit_s_imagenet": (79.4, 0.8, 30.4, 0.9455, 0.9989),
        "gpt2_lm1b": (4.75, 6.51, 5.77, 0.9640, 0.9995),
    }
    for name in EVAL_NETWORK_NAMES:
        orig, s0, ref, r2, cos = mock_vals[name]
        spec = EVAL_NETWORK_SPECS[name]
        nets[name] = {
            "display_name": spec.display_name,
            "task_type": spec.task_type,
            "metric_name": spec.metric_name,
            "original_metric": orig,
            "step0_metric": s0,
            "refined_metric": ref,
            "refined_weight_r2": r2,
            "embedding_cosine_sim_128d": cos,
        }
    return {
        "schema_version": "theta-hf-eval-v1",
        "summary": {
            "vision_avg_original_top1": 77.73,
            "vision_avg_step0_top1": 54.87,
            "vision_avg_refined_top1": 65.13,
            "gpt2_lm1b_original_nll": 4.75,
            "gpt2_lm1b_step0_nll": 6.51,
            "gpt2_lm1b_refined_nll": 5.77,
            "mean_embedding_cosine_sim_128d": 0.9992,
            "peak_vram_gib": 7.82,
        },
        "networks": nets,
    }


def _mock_latent_opt_json() -> dict:
    return {
        "schema_version": "theta-hf-latent-opt-v1",
        "metadata": {
            "seeds": [2001, 2002, 2003],
            "target_acc": 66.0,
            "shell_steps": 1500,
            "adam_lr": 0.003,
            "latent_lr": 0.02,
        },
        "summary": {
            "adam_median_steps": 7920.0,
            "adam_mean_ms_per_step": 1.15,
            "latent_median_steps": 3100.0,
            "latent_mean_ms_per_step": 18.4,
            "latent_peak_vram_gib": 6.45,
            "median_speedup_over_adam": 2.5548,
        },
    }


def _mock_bench_json() -> dict:
    return {
        "gpu_name": "NVIDIA GeForce RTX 4090",
        "modes": [
            {"mode": "eager", "workload": "encode+decode", "ms_per_window": 48.2, "windows_per_sec": 20.75, "peak_vram_gib": 7.90},
            {"mode": "torch.compile", "workload": "encode+decode", "ms_per_window": 36.5, "windows_per_sec": 27.40, "peak_vram_gib": 7.95},
            {"mode": "theta_kernels", "workload": "encode+decode", "ms_per_window": 21.8, "windows_per_sec": 45.87, "peak_vram_gib": 6.80},
        ],
    }


def _mock_manifest() -> dict:
    return {
        "backbone": "theta-3B",
        "variant": "fp8",
        "fp32_model_bytes": 13_069_345_312,
        "quantized_model_bytes": 3_448_000_000,
        "compression_ratio": 3.79,
        "total_params": 3_267_324_544,
        "quantized_params": 3_170_893_824,
        "quantized_fraction": 0.970486,
        "quantized_module_count": 112,
        "modules_to_not_convert": [f"ignored.{i}" for i in range(27)],
        "calibration": {
            "num_models": 12,
            "num_windows": 256,
            "sources": ["google/vit-base-patch16-224", "facebook/convnext-tiny-224"],
        },
    }


@pytest.mark.parametrize("variant", RELEASE_VARIANTS)
def test_frontmatter_compliance_all_variants(variant: str) -> None:
    fm = build_frontmatter("theta-3B", variant)
    assert fm["license"] == "mit"
    assert fm["base_model"] == OFFICIAL_BACKBONES["theta-3B"]
    assert fm["library_name"] == "pytorch"
    assert fm["pipeline_tag"] == "other"
    assert "theta" in fm["tags"]
    assert "wsl-theta" in fm["tags"]
    if variant == "bf16":
        assert "base_model_relation" not in fm
    else:
        assert fm["base_model_relation"] == "quantized"
        assert fm["base_model_relation"] in HF_ALLOWED_BASE_MODEL_RELATIONS
        assert "quantized" in fm["tags"]


@pytest.fixture
def scratch_dir() -> Path:
    base = "/tmp" if Path("/tmp").is_dir() and os.access("/tmp", os.W_OK) else None
    with tempfile.TemporaryDirectory(prefix="theta_eval_test_", dir=base) as d:
        yield Path(d)


def test_model_card_full_markdown_rendering(scratch_dir: Path) -> None:
    card_text = generate_model_card(
        "theta-3B",
        "fp8",
        manifest=_mock_manifest(),
        eval_results=_mock_eval_json(),
        latent_opt_results=_mock_latent_opt_json(),
        smoothness_results={
            "metadata": {"variant": "fp8"},
            "summary": {
                "latent_rms_sigma": 0.9487,
                "top1_at_0.00": 65.59,
                "top1_at_0.10": 62.60,
                "top1_at_0.20": 46.63,
                "top1_at_0.30": 9.31,
                "top1_at_0.40": 0.53,
                "normalized_auc": 38.04,
            },
        },
        bench_results=_mock_bench_json(),
    )
    match = re.match(r"^---\n(.*?)\n---\n", card_text, re.DOTALL)
    assert match is not None, "Model card missing YAML frontmatter"
    parsed_fm = yaml.safe_load(match.group(1))
    assert parsed_fm["base_model"] == "weightspacelabs/theta-3B"
    assert parsed_fm["base_model_relation"] == "quantized"
    assert parsed_fm["license"] == "mit"

    repo_id = hf_repo_id("theta-3B", "fp8")
    for expected in (
        f"# {repo_id}",
        "3.79×",
        "ResNet-18, CIFAR-10 (unseen)",
        "ViT-S, ImageNet",
        "GPT-2 (6L×128), LM1B (unseen)",
        "Vision Average (6 nets)",
        "0.99920",
        "2.55×",
        "KL Latent-Space Smoothness Under Noise (Blog §5.5)",
        "38.04%",
        "NVIDIA GeForce RTX 4090",
        "`theta_kernels`",
        "WeightSpacePipeline.from_pretrained",
        "accelerate_theta",
        "@article{wsl2026theta",
        "MIT License",
    ):
        assert expected in card_text, f"Expected snippet {expected!r} missing from model card"

    for excl in EVAL_EXCLUSION_PATTERNS:
        assert excl in card_text, f"Held-out exclusion pattern {excl!r} not documented in model card"

    out_path = write_model_card(scratch_dir / "README.md", "theta-3B", "fp8", manifest=_mock_manifest())
    assert out_path.is_file()


# ---------------------------------------------------------------------------
# 4. Publisher Dry-Run, Missing-File Validation, and private=True Default
# ---------------------------------------------------------------------------


def _make_valid_release_dir(root: Path, *, sharded: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "model").mkdir(exist_ok=True)
    (root / "preprocessing").mkdir(exist_ok=True)

    (root / "config.json").write_text(json.dumps({"_class_name": "WeightSpacePipeline"}), encoding="utf-8")
    (root / "model" / "config.json").write_text(json.dumps({"model_type": "theta"}), encoding="utf-8")
    if sharded:
        (root / "model" / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors"}}),
            encoding="utf-8",
        )
        (root / "model" / "model-00001-of-00002.safetensors").write_bytes(b"SHARD1")
    else:
        (root / "model" / "model.safetensors").write_bytes(b"MOCK_WEIGHTS")
    (root / "preprocessing" / "lape_config.json").write_text(json.dumps({"dim": 512}), encoding="utf-8")
    (root / "preprocessing" / "lape_index.json").write_text(json.dumps(["name: a, shape: (1,)"]), encoding="utf-8")
    (root / "preprocessing" / "lape.safetensors").write_bytes(b"MOCK_LAPE")
    (root / "quantization_manifest.json").write_text(json.dumps(_mock_manifest()), encoding="utf-8")
    write_model_card(root / "README.md", "theta-3B", "fp8", manifest=_mock_manifest())
    return root


def test_publisher_dry_run_valid_and_private_default(scratch_dir: Path) -> None:
    rel_dir = _make_valid_release_dir(scratch_dir / "release_fp8")
    report = validate_release_dir(rel_dir, strict=True)
    assert report.ok
    assert report.missing_files == []
    assert report.errors == []
    assert report.file_count == 8

    # Dry run must enforce private=True by default and never import/call HfApi.
    with mock.patch("huggingface_hub.HfApi") as mock_api:
        plan = publish_release(rel_dir, "theta-3B", "fp8", dry_run=True)
        mock_api.assert_not_called()

    assert plan["repo_id"] == "dansolombrino/theta-3B-fp8"
    assert plan["private"] is True
    assert plan["dry_run"] is True
    assert plan["uploaded"] is False


def test_publisher_accepts_sharded_weights(scratch_dir: Path) -> None:
    rel_dir = _make_valid_release_dir(scratch_dir / "release_sharded", sharded=True)
    report = validate_release_dir(rel_dir, strict=True)
    assert report.ok
    assert report.sharded_weights is True


@pytest.mark.parametrize("missing_rel", REQUIRED_RELEASE_FILES)
def test_publisher_catches_every_missing_required_file(scratch_dir: Path, missing_rel: str) -> None:
    rel_dir = _make_valid_release_dir(scratch_dir / f"missing_{missing_rel.replace('/', '_')}")
    (rel_dir / missing_rel).unlink()

    report = validate_release_dir(rel_dir, strict=False)
    assert not report.ok
    assert missing_rel in report.missing_files

    with pytest.raises(ValueError, match="Release validation failed"):
        publish_release(rel_dir, "theta-3B", "fp8", dry_run=True)


def test_publisher_cli_defaults_to_private() -> None:
    with mock.patch(
        "sys.argv",
        ["publish.py", "--release-dir", "/tmp/x", "--backbone", "theta-3B", "--variant", "fp8", "--dry-run"],
    ):
        args = publish_parse_args()
        assert args.public is False
        assert (not args.public) is True

    with mock.patch(
        "sys.argv",
        ["publish.py", "--release-dir", "/tmp/x", "--backbone", "theta-3B", "--variant", "fp8", "--public"],
    ):
        args = publish_parse_args()
        assert args.public is True
