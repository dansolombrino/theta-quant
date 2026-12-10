"""CPU-only end-to-end tests for Theta quantization & Hugging Face checkpoint export.

Tests ALL 5 production release variants (``bf16``, ``fp8``, ``int8-w8a8``,
``w4a16-autoround``, ``nvfp4``) using a tiny synthetic ``ThetaModel(ThetaConfig(d_model=256, num_layers=1))``
where ``d_model=256`` is an exact multiple of 128.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_file
from theta.configuration import ThetaConfig
from theta.lape import LAPE_CONFIG
from theta.modeling import ThetaModel
from theta.pipeline_weight_space import WeightSpacePipeline
from torchao.quantization import Int8Tensor

from quantize.cli import main as cli_main
from quantize.exporters import (
    _build_synthetic_calibration_windows,
    _collect_linear_input_max_abs,
    _prepare_calibration,
    apply_smoothquant_migration,
    export_bf16,
    export_fp8,
    export_int8_w8a8,
    export_nvfp4,
    export_w4a16_autoround,
)
from quantize.packaging import (
    ROOT_PIPELINE_CONFIG,
    save_theta_pipeline_repo,
    verify_reloaded_pipeline,
)
from specs import audit_theta_quant_scope, get_modules_to_not_convert


def _make_tiny_theta(seed: int = 0, *, nonzero_adaln: bool = False) -> ThetaModel:
    torch.manual_seed(seed)
    model = ThetaModel(ThetaConfig(d_model=256, num_layers=1)).eval()
    if nonzero_adaln:
        # Exercise non-trivial DiT adaLN-Zero weights & biases (normally zero-initialized)
        gen = torch.Generator(device="cpu").manual_seed(seed + 77)
        with torch.no_grad():
            for blk in model.autoencoder.decoder.transformer.transformer:
                if blk.adaln is not None:
                    blk.adaln.linear.weight.copy_(
                        torch.randn(blk.adaln.linear.weight.shape, generator=gen) * 0.05
                    )
                    blk.adaln.linear.bias.copy_(
                        torch.randn(blk.adaln.linear.bias.shape, generator=gen) * 0.05
                    )
    return model


def _make_test_net() -> tuple[nn.Module, dict[str, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(42)
    net = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 8))
    with torch.no_grad():
        for p in net.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.1)
    lape = {
        k: torch.randn(512, generator=gen, dtype=torch.float32) * 0.05
        for k in net.state_dict()
    }
    return net, lape


def _read_safetensors_meta(model_dir: Path) -> tuple[dict[str, tuple[tuple[int, ...], str]], dict[str, str]]:
    shards = sorted(model_dir.glob("model*.safetensors"))
    assert shards, f"No safetensors shards found in {model_dir}"
    tensors: dict[str, tuple[tuple[int, ...], str]] = {}
    meta: dict[str, str] = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt") as f:
            meta.update(f.metadata() or {})
            for k in f.keys():
                sl = f.get_slice(k)
                tensors[k] = (tuple(sl.get_shape()), str(sl.get_dtype()))
    return tensors, meta


@pytest.fixture(scope="module")
def fp32_baseline(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Save an FP32 synthetic ThetaModel repo and compute reference decoded weights + disk size."""
    root = tmp_path_factory.mktemp("theta_fp32_baseline")
    model = _make_tiny_theta(seed=0, nonzero_adaln=True)
    # Create a mock official source repo with lape_config.json + lape_index.json + lape.safetensors
    src_repo = root / "mock_src_repo"
    prep = src_repo / "preprocessing"
    prep.mkdir(parents=True)
    (prep / "lape_config.json").write_text(json.dumps(LAPE_CONFIG, indent=2) + "\n")
    (prep / "lape_index.json").write_text(json.dumps({"version": 1, "keys": {}}, indent=2) + "\n")
    save_safetensors_file({"dummy": torch.zeros(1, 512)}, str(prep / "lape.safetensors"))

    fp32_dir = root / "fp32_repo"
    manifest = save_theta_pipeline_repo(
        model,
        src_repo_path=src_repo,
        output_dir=fp32_dir,
        extra_metadata={"variant": "fp32_reference"},
    )
    pipe = WeightSpacePipeline.from_pretrained(fp32_dir)
    net, lape = _make_test_net()
    enc = pipe.encode(net, lape=lape)
    dec = pipe.decode(enc, lape=lape)
    calib_windows, _ = _build_synthetic_calibration_windows(num_windows=2, window_size=64, seed=123)
    return {
        "model": model,
        "src_repo": src_repo,
        "fp32_dir": fp32_dir,
        "fp32_bytes": manifest["disk_sizes"]["model_safetensors_bytes"],
        "net": net,
        "lape": lape,
        "ref_decoded": dec.state_dict,
        "calib_windows": calib_windows,
        "ignored": set(get_modules_to_not_convert(model)),
        "core": set(audit_theta_quant_scope(model).quantized_modules),
    }


def test_packaging_repo_layout_and_lape_copy(fp32_baseline: dict) -> None:
    """Verify root config.json, preprocessing LAPE files, and quantization_manifest.json."""
    fp32_dir = fp32_baseline["fp32_dir"]
    root_cfg = json.loads((fp32_dir / "config.json").read_text())
    assert root_cfg == ROOT_PIPELINE_CONFIG

    for fname in ("lape_config.json", "lape_index.json", "lape.safetensors"):
        assert (fp32_dir / "preprocessing" / fname).is_file(), f"Missing preprocessing/{fname}"

    manifest = json.loads((fp32_dir / "quantization_manifest.json").read_text())
    assert manifest["quant_scope"]["num_quantized_modules"] == 8
    assert manifest["quant_scope"]["num_ignored_linears"] == len(fp32_baseline["ignored"])
    assert manifest["disk_sizes"]["model_safetensors_bytes"] > 0


def test_smoothquant_exact_fp32_equivalence(fp32_baseline: dict) -> None:
    """Verify SmoothQuant folding across Encoder LayerNorm, Decoder AdaLN, and Attention V->c_proj
    preserves FP32 Encoder and Decoder outputs to floating-point precision."""
    model = _make_tiny_theta(seed=0, nonzero_adaln=True)
    calib = _prepare_calibration(
        model,
        fp32_baseline["calib_windows"],
        batch_size=2,
        device="cpu",
    )
    w0 = calib.windows[0]
    z0_before = calib.latents[0]
    with torch.inference_mode():
        dec_before = model.decode(
            z0_before.unsqueeze(0),
            w0.pos.unsqueeze(0),
            signals={k: v.unsqueeze(0) for k, v in w0.signals.items()},
            batch_size=1,
        ).float()

    core = list(audit_theta_quant_scope(model).quantized_modules)
    act_max, _ = _collect_linear_input_max_abs(model, calib, core, batch_size=2)
    sq_stats = apply_smoothquant_migration(model, act_max, alpha=0.5)
    assert sq_stats["num_folded_pairs"] == 6  # 3 per block x (1 encoder + 1 decoder)

    with torch.inference_mode():
        z0_after = model.encode([w0.tokens], [w0.pos], signals=[w0.signals], batch_size=1)[0]
        dec_after = model.decode(
            z0_after.unsqueeze(0),
            w0.pos.unsqueeze(0),
            signals={k: v.unsqueeze(0) for k, v in w0.signals.items()},
            batch_size=1,
        ).float()

    enc_err = float((z0_after.float() - z0_before.float()).abs().max().item())
    dec_err = float((dec_after - dec_before).abs().max().item())
    assert enc_err < 1e-4, f"SmoothQuant encoder equivalence error too large: {enc_err}"
    assert dec_err < 1e-4, f"SmoothQuant decoder equivalence error too large: {dec_err}"


def test_all_five_variants_end_to_end(fp32_baseline: dict, tmp_path: Path) -> None:
    """Export all 5 variants, verify configs/tensors/sizes, reload via unmodified
    WeightSpacePipeline.from_pretrained, and verify encode + decode + 2-step Adam refinement."""
    model = fp32_baseline["model"]
    src_repo = fp32_baseline["src_repo"]
    fp32_bytes = fp32_baseline["fp32_bytes"]
    net = fp32_baseline["net"]
    lape = fp32_baseline["lape"]
    ref_decoded = fp32_baseline["ref_decoded"]
    calib_windows = fp32_baseline["calib_windows"]
    core_modules = fp32_baseline["core"]
    ignored_modules = fp32_baseline["ignored"]

    sizes: dict[str, int] = {}

    # ------------------------------------------------------------------
    # 1. BF16
    # ------------------------------------------------------------------
    print("progress 1/5 test-bf16", flush=True)
    bf16_dir = tmp_path / "bf16"
    res_bf16 = export_bf16(model, bf16_dir, src_repo_path=src_repo)
    bf16_cfg = json.loads((bf16_dir / "model" / "config.json").read_text())
    assert bf16_cfg.get("dtype") == "bfloat16"
    assert not bf16_cfg.get("quantization_config")
    tensors_bf16, _ = _read_safetensors_meta(bf16_dir / "model")
    assert all(dt == "BF16" for _, dt in tensors_bf16.values())
    sizes["bf16"] = res_bf16.manifest["disk_sizes"]["model_safetensors_bytes"]
    assert sizes["bf16"] < fp32_bytes * 0.55

    rep_bf16 = verify_reloaded_pipeline(
        bf16_dir,
        device="cpu",
        check_backward=True,
        test_module=net,
        lape=lape,
        ref_decoded=ref_decoded,
        refine_steps=2,
    )
    assert rep_bf16.encode_ok and rep_bf16.decode_ok and rep_bf16.backward_ok
    assert len(rep_bf16.refine_grad_norms) == 2
    assert rep_bf16.max_abs_diff_vs_ref is not None and rep_bf16.max_abs_diff_vs_ref < 0.05

    # ------------------------------------------------------------------
    # 2. FineGrainedFP8 (128x128 block, dynamic activations)
    # ------------------------------------------------------------------
    print("progress 2/5 test-fp8", flush=True)
    fp8_dir = tmp_path / "fp8"
    res_fp8 = export_fp8(model, fp8_dir, src_repo_path=src_repo)
    fp8_cfg = json.loads((fp8_dir / "model" / "config.json").read_text())
    qcfg_fp8 = fp8_cfg["quantization_config"]
    assert qcfg_fp8["quant_method"] == "fp8"
    assert qcfg_fp8["activation_scheme"] == "dynamic"
    assert list(qcfg_fp8["weight_block_size"]) == [128, 128]
    assert set(qcfg_fp8["modules_to_not_convert"]) == ignored_modules

    tensors_fp8, _ = _read_safetensors_meta(fp8_dir / "model")
    for mod_name in core_modules:
        assert tensors_fp8[f"{mod_name}.weight"][1] == "F8_E4M3"
        assert tensors_fp8[f"{mod_name}.weight_scale_inv"][1] == "F32"
        w_shape = tensors_fp8[f"{mod_name}.weight"][0]
        s_shape = tensors_fp8[f"{mod_name}.weight_scale_inv"][0]
        assert s_shape == (w_shape[0] // 128, w_shape[1] // 128)
    for mod_name in ignored_modules:
        assert tensors_fp8[f"{mod_name}.weight"][1] == "BF16"
        assert f"{mod_name}.weight_scale_inv" not in tensors_fp8

    sizes["fp8"] = res_fp8.manifest["disk_sizes"]["model_safetensors_bytes"]
    assert sizes["fp8"] < sizes["bf16"] * 0.80

    rep_fp8 = verify_reloaded_pipeline(
        fp8_dir,
        device="cpu",
        check_backward=True,
        test_module=net,
        lape=lape,
        ref_decoded=ref_decoded,
        refine_steps=2,
    )
    assert rep_fp8.encode_ok and rep_fp8.decode_ok and rep_fp8.backward_ok
    assert rep_fp8.max_abs_diff_vs_ref is not None and rep_fp8.max_abs_diff_vs_ref < 0.05

    # ------------------------------------------------------------------
    # 3. Calibrated SmoothQuant + INT8 W8A8 (TorchAO Int8DynamicActivationInt8WeightConfig)
    # ------------------------------------------------------------------
    print("progress 3/5 test-int8-w8a8", flush=True)
    int8_dir = tmp_path / "int8-w8a8"
    res_int8 = export_int8_w8a8(
        model,
        int8_dir,
        src_repo_path=src_repo,
        calibration=calib_windows,
        alpha=0.5,
        batch_size=2,
        device="cpu",
    )
    assert res_int8.stats["smoothquant"]["pre_quant_encoder_max_abs_err"] < 1e-4
    assert res_int8.stats["smoothquant"]["pre_quant_decoder_max_abs_err"] < 1e-4

    int8_cfg = json.loads((int8_dir / "model" / "config.json").read_text())
    qcfg_int8 = int8_cfg["quantization_config"]
    assert qcfg_int8["quant_method"] == "torchao"
    assert set(qcfg_int8["modules_to_not_convert"]) == ignored_modules

    tensors_int8, meta_int8 = _read_safetensors_meta(int8_dir / "model")
    assert any(k.endswith("._weight_qdata") and dt == "I8" for k, (_, dt) in tensors_int8.items())
    assert meta_int8  # TorchAO tensor-subclass metadata present in safetensors header
    for mod_name in ignored_modules:
        assert tensors_int8[f"{mod_name}.weight"][1] == "BF16"

    sizes["int8-w8a8"] = res_int8.manifest["disk_sizes"]["model_safetensors_bytes"]
    assert sizes["int8-w8a8"] < sizes["bf16"] * 0.80

    # Verify reloaded pipeline preserves native Int8Tensor weights on core linears
    reloaded_int8 = WeightSpacePipeline.from_pretrained(int8_dir)
    sample_core = reloaded_int8.model.get_submodule(next(iter(core_modules)))
    assert isinstance(sample_core.weight, Int8Tensor)

    rep_int8 = verify_reloaded_pipeline(
        int8_dir,
        device="cpu",
        check_backward=True,
        test_module=net,
        lape=lape,
        ref_decoded=ref_decoded,
        refine_steps=2,
    )
    assert rep_int8.encode_ok and rep_int8.decode_ok and rep_int8.backward_ok
    assert rep_int8.max_abs_diff_vs_ref is not None and rep_int8.max_abs_diff_vs_ref < 0.05

    # ------------------------------------------------------------------
    # 4. Calibrated AutoRound W4A16 (group-128 -> compressed-tensors pack-quantized)
    # ------------------------------------------------------------------
    print("progress 4/5 test-w4a16-autoround", flush=True)
    w4_dir = tmp_path / "w4a16-autoround"
    res_w4 = export_w4a16_autoround(
        model,
        w4_dir,
        src_repo_path=src_repo,
        calibration=calib_windows,
        group_size=128,
        iters=16,
        batch_size=2,
        device="cpu",
    )
    assert res_w4.stats["mean_block_autoround_mse"] <= res_w4.stats["mean_block_rtn_mse"] + 1e-12

    w4_cfg = json.loads((w4_dir / "model" / "config.json").read_text())
    qcfg_w4 = w4_cfg["quantization_config"]
    assert qcfg_w4["quant_method"] == "compressed-tensors"
    assert qcfg_w4["format"] == "pack-quantized"
    assert qcfg_w4["quantization_status"] == "compressed"
    assert qcfg_w4["config_groups"]["group_0"]["weights"]["num_bits"] == 4
    assert qcfg_w4["config_groups"]["group_0"]["weights"]["group_size"] == 128
    assert set(qcfg_w4["ignore"]) == ignored_modules

    tensors_w4, _ = _read_safetensors_meta(w4_dir / "model")
    for mod_name in core_modules:
        assert tensors_w4[f"{mod_name}.weight_packed"][1] == "I32"
        assert f"{mod_name}.weight_scale" in tensors_w4
        assert f"{mod_name}.weight_shape" in tensors_w4
        assert f"{mod_name}.weight" not in tensors_w4
    for mod_name in ignored_modules:
        assert tensors_w4[f"{mod_name}.weight"][1] == "BF16"

    sizes["w4a16-autoround"] = res_w4.manifest["disk_sizes"]["model_safetensors_bytes"]
    assert sizes["w4a16-autoround"] < sizes["fp8"]

    rep_w4 = verify_reloaded_pipeline(
        w4_dir,
        device="cpu",
        check_backward=True,
        test_module=net,
        lape=lape,
        ref_decoded=ref_decoded,
        refine_steps=2,
    )
    assert rep_w4.encode_ok and rep_w4.decode_ok and rep_w4.backward_ok
    assert rep_w4.max_abs_diff_vs_ref is not None and rep_w4.max_abs_diff_vs_ref < 0.08

    # ------------------------------------------------------------------
    # 5. Calibrated Blackwell NVFP4 (block-16 FP8 scales + FP32 global scale)
    # ------------------------------------------------------------------
    print("progress 5/5 test-nvfp4", flush=True)
    nv_dir = tmp_path / "nvfp4"
    res_nv = export_nvfp4(
        model,
        nv_dir,
        src_repo_path=src_repo,
        calibration=calib_windows,
        group_size=16,
        iters=16,
        batch_size=2,
        device="cpu",
    )
    assert res_nv.stats["mean_block_autoround_mse"] <= res_nv.stats["mean_block_rtn_mse"] + 1e-12

    nv_cfg = json.loads((nv_dir / "model" / "config.json").read_text())
    qcfg_nv = nv_cfg["quantization_config"]
    assert qcfg_nv["quant_method"] == "compressed-tensors"
    assert qcfg_nv["format"] == "nvfp4-pack-quantized"
    assert qcfg_nv["quantization_status"] == "compressed"
    assert qcfg_nv["config_groups"]["group_0"]["weights"]["num_bits"] == 4
    assert qcfg_nv["config_groups"]["group_0"]["weights"]["group_size"] == 16
    assert set(qcfg_nv["ignore"]) == ignored_modules

    tensors_nv, _ = _read_safetensors_meta(nv_dir / "model")
    for mod_name in core_modules:
        assert tensors_nv[f"{mod_name}.weight_packed"][1] == "U8"
        assert tensors_nv[f"{mod_name}.weight_scale"][1] == "F8_E4M3"
        assert tensors_nv[f"{mod_name}.weight_global_scale"][1] == "F32"
        assert tensors_nv[f"{mod_name}.input_global_scale"][1] == "F32"
        assert f"{mod_name}.weight" not in tensors_nv
    for mod_name in ignored_modules:
        assert tensors_nv[f"{mod_name}.weight"][1] == "BF16"

    sizes["nvfp4"] = res_nv.manifest["disk_sizes"]["model_safetensors_bytes"]
    assert sizes["nvfp4"] < sizes["fp8"]

    rep_nv = verify_reloaded_pipeline(
        nv_dir,
        device="cpu",
        check_backward=True,
        test_module=net,
        lape=lape,
        ref_decoded=ref_decoded,
        refine_steps=2,
    )
    assert rep_nv.encode_ok and rep_nv.decode_ok and rep_nv.backward_ok
    assert rep_nv.max_abs_diff_vs_ref is not None and rep_nv.max_abs_diff_vs_ref < 0.08

    # Strict size hierarchy across all 5 variants vs FP32
    assert sizes["w4a16-autoround"] < sizes["fp8"] < sizes["bf16"] < fp32_bytes
    assert sizes["nvfp4"] < sizes["fp8"] < sizes["bf16"] < fp32_bytes
    assert sizes["int8-w8a8"] < sizes["bf16"] < fp32_bytes


def test_cli_dry_run_and_tiny_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Smoke-test unified CLI in --dry-run and --tiny-test modes on CPU."""
    dry_dir = tmp_path / "dry"
    rc = cli_main(
        [
            "--tiny-test",
            "--variant",
            "fp8",
            "--output-dir",
            str(dry_dir),
            "--device",
            "cpu",
            "--dry-run",
        ]
    )
    assert rc == 0
    assert not dry_dir.exists()
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["plan"]["num_quantized_modules"] == 8

    out_dir = tmp_path / "cli_fp8"
    rc = cli_main(
        [
            "--tiny-test",
            "--variant",
            "fp8",
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--verify",
            "--check-backward",
        ]
    )
    assert rc == 0
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "model" / "config.json").is_file()
    assert (out_dir / "quantization_manifest.json").is_file()
