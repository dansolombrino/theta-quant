"""CPU-only unit tests for the leak-free Theta Weight-Space Calibration Corpus."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Iterator

import pytest
import torch
from safetensors.torch import save_file
from theta import LAPEStore, ThetaConfig, ThetaModel
from theta.lape import layer_string

from calibration.corpus import (
    CALIBRATION_CATALOG,
    CORPUS_FORMAT_VERSION,
    DEFAULT_LATENT_DIM,
    DESCRIPTION_DIM,
    SIGNAL_DIM,
    TOKEN_SIZE,
    WINDOW_SIZE,
    CalibrationBatch,
    CalibrationSource,
    build_calibration_corpus,
    build_synthetic_model,
    get_default_catalog,
    iter_decoder_batches,
    iter_encoder_batches,
    load_calibration_corpus,
    load_calibration_windows,
    main as corpus_cli_main,
    prepare_state_dict_windows,
    save_calibration_corpus,
    verify_manifest,
)
from specs import EVAL_EXCLUSION_PATTERNS, check_no_eval_leakage


@pytest.fixture
def work_dir() -> Iterator[Path]:
    """Temp directory resilient to non-user-owned TMPDIR mounts."""
    base = "/tmp" if Path("/tmp").is_dir() else None
    with tempfile.TemporaryDirectory(prefix="theta-calib-test-", dir=base) as d:
        yield Path(d)


def _make_mini_lape_store(directory: Path, state_dict: dict[str, torch.Tensor]) -> LAPEStore:
    """Create a tiny valid LAPEStore on disk for fast offline unit tests."""
    directory.mkdir(parents=True, exist_ok=True)
    keys = [
        layer_string(k, tuple(v.shape))
        for k, v in state_dict.items()
        if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 0
    ]
    gen = torch.Generator(device="cpu").manual_seed(1234)
    emb = torch.randn((len(keys), SIGNAL_DIM), generator=gen, dtype=torch.float32)
    emb = (emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)).half()
    (directory / "lape_index.json").write_text(json.dumps(keys) + "\n", encoding="utf-8")
    save_file({"embeddings": emb}, str(directory / "lape.safetensors"))
    return LAPEStore(directory)


# ---------------------------------------------------------------------------
# 1. Leakage protection tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("forbidden_id", list(EVAL_EXCLUSION_PATTERNS))
def test_check_no_eval_leakage_catches_every_forbidden_pattern(forbidden_id: str) -> None:
    with pytest.raises(ValueError, match="prevent leakage"):
        check_no_eval_leakage([forbidden_id])
    # Case-insensitive and wrapped variants must also be caught.
    with pytest.raises(ValueError, match="prevent leakage"):
        check_no_eval_leakage([f"prefix/{forbidden_id.upper()}-v2"])


def test_prepare_state_dict_windows_blocks_forbidden_source_id() -> None:
    model = build_synthetic_model("mlp-gelu-ln-s0")
    sd = model.state_dict()
    for forbidden in EVAL_EXCLUSION_PATTERNS:
        with pytest.raises(ValueError, match="prevent leakage"):
            prepare_state_dict_windows(
                sd,
                source_id=forbidden,
                lape_store=None,
                allow_lape_fallback=True,
            )


def test_build_calibration_corpus_blocks_forbidden_source(work_dir: Path) -> None:
    bad_source = CalibrationSource(
        source_id="torchvision:resnet18",
        family="vision_cnn",
        loader="torchvision",
        spec="resnet18",
    )
    mini_store = _make_mini_lape_store(work_dir / "lape", build_synthetic_model("mlp-gelu-ln-s0").state_dict())
    with pytest.raises(ValueError, match="prevent leakage"):
        build_calibration_corpus(
            sources=[bad_source],
            total_windows=2,
            lape_store=mini_store,
            show_progress=False,
        )


def test_full_catalog_passes_leakage_check_and_has_family_diversity() -> None:
    catalog = get_default_catalog()
    assert len(catalog) == len(CALIBRATION_CATALOG)
    assert len(catalog) >= 20

    source_ids = [s.source_id for s in catalog]
    # Must pass official leakage check.
    check_no_eval_leakage(source_ids)
    # Unique source IDs.
    assert len(set(source_ids)) == len(source_ids)

    # Extra belt-and-suspenders assertions against held-out eval networks.
    lowered = [sid.lower() for sid in source_ids]
    for sid in lowered:
        assert "eval-zoo" not in sid
        assert "vit-small-patch16-224" not in sid
        assert "resnet18" not in sid
        assert "resnet50" not in sid
        assert "smallcnn" not in sid

    families = {s.family for s in catalog}
    assert families == {
        "vision_transformer",
        "language_transformer",
        "vision_cnn",
        "synthetic_small",
    }


# ---------------------------------------------------------------------------
# 2. Synthetic window builder: exact Theta window shapes, dtypes, and signals
# ---------------------------------------------------------------------------


def test_synthetic_window_builder_exact_theta_shapes_and_dtypes(work_dir: Path) -> None:
    synth_sources = [s for s in get_default_catalog() if s.family == "synthetic_small"]
    assert len(synth_sources) == 6

    # Build a mini LAPEStore covering the first synthetic model so we exercise both
    # real LAPEStore hits (0 fallback) and fallback resolution on unseen models.
    first_sd = build_synthetic_model(synth_sources[0].spec).state_dict()
    mini_store = _make_mini_lape_store(work_dir / "mini_lape", first_sd)

    # Strict mode succeeds on the model present in mini_store.
    windows_exact, fallback_exact = prepare_state_dict_windows(
        first_sd,
        source_id=synth_sources[0].source_id,
        lape_store=mini_store,
        allow_lape_fallback=False,
    )
    assert fallback_exact == 0
    assert len(windows_exact) >= 1

    # Strict mode rejects a model whose keys are absent from mini_store.
    second_sd = build_synthetic_model(synth_sources[3].spec).state_dict()
    with pytest.raises(ValueError, match="Missing LAPE embedding"):
        prepare_state_dict_windows(
            second_sd,
            source_id=synth_sources[3].source_id,
            lape_store=mini_store,
            allow_lape_fallback=False,
        )

    corpus = build_calibration_corpus(
        sources=synth_sources,
        total_windows=8,
        max_windows_per_model=2,
        conditioned_description_fraction=0.25,
        seed=7,
        lape_store=mini_store,
        strict_sources=True,
        show_progress=False,
    )

    assert len(corpus.windows) == len(corpus.metadata)
    assert 6 <= len(corpus.windows) <= 8

    conditioned_count = 0
    unconditional_count = 0
    for win, meta in zip(corpus.windows, corpus.metadata, strict=True):
        assert win.tokens.shape == (WINDOW_SIZE, TOKEN_SIZE)
        assert win.tokens.dtype == torch.float32
        assert torch.isfinite(win.tokens).all()

        assert win.mask.shape == (WINDOW_SIZE, TOKEN_SIZE)
        assert win.mask.dtype == torch.bool
        assert win.mask.any()

        assert win.pos.shape == (WINDOW_SIZE, 3)
        assert win.pos.dtype == torch.int32

        assert set(win.signals.keys()) == {"lape", "description"}
        lape = win.signals["lape"]
        desc = win.signals["description"]

        assert lape.shape == (WINDOW_SIZE, SIGNAL_DIM)
        assert lape.dtype == torch.float16
        assert torch.isfinite(lape).all()
        lape_norms = lape.float().norm(dim=-1)
        assert torch.allclose(lape_norms, torch.ones_like(lape_norms), atol=1e-2)

        assert desc.shape == (WINDOW_SIZE, DESCRIPTION_DIM)
        assert desc.dtype == torch.float32
        assert torch.isfinite(desc).all()

        if meta["has_description"]:
            conditioned_count += 1
            assert torch.allclose(desc[0].norm(), torch.tensor(1.0), atol=1e-5)
            assert torch.equal(desc[0], desc[-1])
        else:
            unconditional_count += 1
            assert torch.equal(desc, torch.zeros_like(desc))

    assert conditioned_count >= 1
    assert unconditional_count >= 1


# ---------------------------------------------------------------------------
# 3. Save/load round-trip & manifest integrity
# ---------------------------------------------------------------------------


def test_save_load_roundtrip_and_manifest_integrity(work_dir: Path) -> None:
    synth_sources = [s for s in get_default_catalog() if s.family == "synthetic_small"][:4]
    first_sd = build_synthetic_model(synth_sources[0].spec).state_dict()
    mini_store = _make_mini_lape_store(work_dir / "mini_lape", first_sd)

    corpus = build_calibration_corpus(
        sources=synth_sources,
        total_windows=4,
        max_windows_per_model=1,
        conditioned_description_fraction=0.5,
        seed=99,
        lape_store=mini_store,
        strict_sources=True,
        show_progress=False,
    )

    out_pt = work_dir / "calibration_windows.pt"
    out_manifest = work_dir / "manifest.json"
    saved_pt, saved_manifest = save_calibration_corpus(corpus, out_pt, out_manifest)
    assert saved_pt == out_pt
    assert saved_manifest == out_manifest
    assert out_pt.is_file()
    assert out_manifest.is_file()

    # Manifest verification passes and contains all required audit fields.
    verified = verify_manifest(out_pt, out_manifest)
    assert verified["format_version"] == CORPUS_FORMAT_VERSION
    assert verified["total_windows"] == len(corpus.windows)
    assert verified["leakage_check"]["passed"] is True
    assert len(verified["corpus_sha256"]) == 64
    assert verified["family_window_counts"] == {"synthetic_small": len(corpus.windows)}
    assert len(verified["sources"]) == len(synth_sources)
    for src_rec in verified["sources"]:
        assert len(src_rec["state_dict_sha256"]) == 64

    # Full round-trip preserves exact tensor values & dtypes.
    reloaded = load_calibration_corpus(out_pt, verify=True)
    assert len(reloaded.windows) == len(corpus.windows)
    assert reloaded.metadata == corpus.metadata
    for orig, loaded in zip(corpus.windows, reloaded.windows, strict=True):
        assert torch.equal(orig.tokens, loaded.tokens)
        assert torch.equal(orig.mask, loaded.mask)
        assert torch.equal(orig.pos, loaded.pos)
        assert torch.equal(orig.signals["lape"], loaded.signals["lape"])
        assert torch.equal(orig.signals["description"], loaded.signals["description"])

    # max_windows slicing works via load_calibration_windows.
    sliced = load_calibration_windows(out_pt, max_windows=2, verify=True)
    assert len(sliced) == 2
    assert torch.equal(sliced[0].tokens, corpus.windows[0].tokens)
    assert torch.equal(sliced[1].tokens, corpus.windows[1].tokens)

    # Tampering with the .pt file must fail SHA-256 verification.
    with out_pt.open("ab") as f:
        f.write(b"\x00")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest(out_pt, out_manifest)


# ---------------------------------------------------------------------------
# 4. Encoder / Decoder batch iterators & live ThetaModel compatibility (CPU)
# ---------------------------------------------------------------------------


def test_encoder_and_decoder_batches_compatible_with_theta_model(work_dir: Path) -> None:
    synth_sources = [s for s in get_default_catalog() if s.family == "synthetic_small"][:3]
    mini_store = _make_mini_lape_store(
        work_dir / "mini_lape", build_synthetic_model(synth_sources[0].spec).state_dict()
    )
    corpus = build_calibration_corpus(
        sources=synth_sources,
        total_windows=3,
        max_windows_per_model=1,
        conditioned_description_fraction=0.34,
        seed=11,
        lape_store=mini_store,
        strict_sources=True,
        show_progress=False,
    )

    tiny_theta = ThetaModel(ThetaConfig(d_model=128, num_layers=1)).eval()

    # Encoder iterator -> feed directly into tiny_theta.encode(...)
    enc_batches = list(iter_encoder_batches(corpus, batch_size=2))
    assert [b.batch_size for b in enc_batches] == [2, 1]
    teacher_latents: list[torch.Tensor] = []
    for batch in enc_batches:
        assert isinstance(batch, CalibrationBatch)
        assert batch.latents is None
        assert batch.tokens.shape == (batch.batch_size, WINDOW_SIZE, TOKEN_SIZE)
        assert batch.pos.shape == (batch.batch_size, WINDOW_SIZE, 3)
        assert batch.signals["lape"].shape == (batch.batch_size, WINDOW_SIZE, SIGNAL_DIM)
        assert batch.signals["description"].shape == (batch.batch_size, WINDOW_SIZE, DESCRIPTION_DIM)
        out_z = tiny_theta.encode(**batch.as_encoder_kwargs())
        assert len(out_z) == batch.batch_size
        for z in out_z:
            assert z.shape == (WINDOW_SIZE, DEFAULT_LATENT_DIM)
            assert torch.isfinite(z).all()
        teacher_latents.extend(out_z)

    # Decoder iterator with pre-encoded teacher latents -> feed directly into tiny_theta.decode(...)
    dec_teacher_batches = list(
        iter_decoder_batches(corpus, latents=teacher_latents, batch_size=2)
    )
    assert [b.batch_size for b in dec_teacher_batches] == [2, 1]
    for batch in dec_teacher_batches:
        assert batch.latents is not None
        assert batch.latents.shape == (batch.batch_size, WINDOW_SIZE, DEFAULT_LATENT_DIM)
        decoded = tiny_theta.decode(**batch.as_decoder_kwargs())
        assert decoded.shape == (batch.batch_size, WINDOW_SIZE, TOKEN_SIZE)
        assert torch.isfinite(decoded).all()

    # Decoder iterator with prior-sampled latents (latents=None) is deterministic & valid.
    prior_a = list(iter_decoder_batches(corpus, latents=None, prior_seed=42, batch_size=3))
    prior_b = list(iter_decoder_batches(corpus, latents=None, prior_seed=42, batch_size=3))
    assert len(prior_a) == 1
    assert prior_a[0].latents is not None
    assert torch.equal(prior_a[0].latents, prior_b[0].latents)
    decoded_prior = tiny_theta.decode(**prior_a[0].as_decoder_kwargs())
    assert decoded_prior.shape == (3, WINDOW_SIZE, TOKEN_SIZE)
    assert torch.isfinite(decoded_prior).all()

    # Batch .to(dtype=torch.bfloat16) casts floats but preserves bool mask & int32 pos.
    bf16_batch = prior_a[0].to("cpu", dtype=torch.bfloat16)
    assert bf16_batch.tokens.dtype == torch.bfloat16
    assert bf16_batch.latents is not None and bf16_batch.latents.dtype == torch.bfloat16
    assert bf16_batch.signals["lape"].dtype == torch.bfloat16
    assert bf16_batch.signals["description"].dtype == torch.bfloat16
    assert bf16_batch.mask.dtype == torch.bool
    assert bf16_batch.pos.dtype == torch.int32


# ---------------------------------------------------------------------------
# 5. CLI smoke test (synthetic-only + verify-only)
# ---------------------------------------------------------------------------


def test_cli_synthetic_smoke_and_verify(work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mini_store = _make_mini_lape_store(
        work_dir / "mini_lape", build_synthetic_model("mlp-gelu-ln-s0").state_dict()
    )
    monkeypatch.setattr(
        "calibration.corpus.load_lape_store",
        lambda *args, **kwargs: mini_store,
    )
    out_pt = work_dir / "cli_calib.pt"
    out_man = work_dir / "cli_manifest.json"

    rc = corpus_cli_main(
        [
            "--output",
            str(out_pt),
            "--manifest",
            str(out_man),
            "--max-windows",
            "4",
            "--max-windows-per-model",
            "1",
            "--synthetic-only",
        ]
    )
    assert rc == 0
    assert out_pt.is_file() and out_man.is_file()

    rc_verify = corpus_cli_main(
        [
            "--output",
            str(out_pt),
            "--manifest",
            str(out_man),
            "--verify-only",
        ]
    )
    assert rc_verify == 0
