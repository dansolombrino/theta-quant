"""End-to-end cross-module CPU integration tests across calibration, quantize, theta_kernels, eval, and cards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from theta.configuration import ThetaConfig
from theta.modeling import ThetaModel
from theta.pipeline_weight_space import WeightSpacePipeline

from cards.generator import generate_model_card
from cards.publish import publish_release, validate_release_dir
from quantize.exporters import export_fp8, export_int8_w8a8
from quantize.packaging import verify_reloaded_pipeline
from theta_kernels import accelerate_theta


def _make_tiny_theta() -> ThetaModel:
    torch.manual_seed(7)
    model = ThetaModel(ThetaConfig(d_model=256, num_layers=1)).eval()
    # Non-zero AdaLN weights so SmoothQuant / AdaLN paths are actually exercised
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "adaln" in name:
                p.normal_(0.0, 0.02)
    return model


def test_export_int8_reload_accelerate_and_backward(tmp_path: Path) -> None:
    model = _make_tiny_theta()
    out_dir = tmp_path / "theta-tiny-int8-w8a8"
    res = export_int8_w8a8(
        model,
        out_dir,
        src_repo_path=None,
        calibration=None,
        device="cpu",
        max_windows=2,
        batch_size=1,
        synthetic_window_size=64,
    )
    assert (out_dir / "quantization_manifest.json").is_file()

    # Reload via unmodified upstream WeightSpacePipeline
    report = verify_reloaded_pipeline(out_dir, device="cpu", check_backward=True)
    assert report.encode_ok and report.decode_ok and report.backward_ok

    # Upgrade loaded checkpoint with theta_kernels and verify encode/decode/refine backward
    pipe = WeightSpacePipeline.from_pretrained(out_dir)
    accel = accelerate_theta(pipe, mode="auto", backward_mode="int8", fuse_ops=True)
    assert accel is pipe

    net = torch.nn.Sequential(torch.nn.Linear(16, 16), torch.nn.ReLU(), torch.nn.Linear(16, 8))
    lape = {k: torch.zeros(512) for k in net.state_dict()}
    enc = pipe.encode(net, lape=lape)
    dec = pipe.decode(enc, lape=lape)
    assert set(dec.state_dict.keys()) == set(net.state_dict().keys())

    for p in pipe.model.parameters():
        p.requires_grad_(False)
    windows = pipe.prepare_state(enc.state_dict, lape=lape)
    z = torch.stack(enc.latents).detach().float().requires_grad_(True)
    pos = torch.stack([w.pos for w in windows])
    sigs = {k: torch.stack([w.signals[k] for w in windows]) for k in windows[0].signals}
    out = pipe.model.decode(z, pos, signals=sigs)
    loss = out.float().pow(2).mean()
    loss.backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().max().item() > 0.0


def test_export_fp8_reload_accelerate_card_and_dry_publish(tmp_path: Path) -> None:
    model = _make_tiny_theta()
    out_dir = tmp_path / "theta-3B-fp8"
    res = export_fp8(model, out_dir, src_repo_path=None)

    # Reload and accelerate with theta_kernels
    pipe = WeightSpacePipeline.from_pretrained(out_dir)
    accelerate_theta(pipe, mode="fp8", backward_mode="bf16", fuse_ops=True)
    net = torch.nn.Linear(16, 8)
    lape = {k: torch.zeros(512) for k in net.state_dict()}
    enc = pipe.encode(net, lape=lape)
    dec = pipe.decode(enc, lape=lape)
    assert all(torch.isfinite(v).all() for v in dec.state_dict.values())

    # Generate HF model card directly from real manifest + verify dry-run publish checks
    manifest = json.loads((out_dir / "quantization_manifest.json").read_text())
    card = generate_model_card(
        backbone="theta-3B",
        variant="fp8",
        manifest=manifest,
        namespace="dansolombrino",
    )
    (out_dir / "README.md").write_text(card)
    # Create dummy LAPE binary/index so publish validator can validate full repo layout
    (out_dir / "preprocessing" / "lape_index.json").write_text("{}\n")
    (out_dir / "preprocessing" / "lape.safetensors").write_bytes(b"stub")

    validate_release_dir(out_dir, strict=True)
    pub = publish_release(
        release_dir=out_dir,
        backbone="theta-3B",
        variant="fp8",
        namespace="dansolombrino",
        private=True,
        dry_run=True,
    )
    assert pub["repo_id"] == "dansolombrino/theta-3B-fp8"
    assert pub["private"] is True
    assert pub["dry_run"] is True
