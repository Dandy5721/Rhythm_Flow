"""Shapes, zero-referencing and checkpoint round trip of every RhythmFlow variant (small CPU models)."""

import pytest
import torch

from rhythm_flow.checkpoints import save_checkpoint
from rhythm_flow.models.ops import residual_noise_like, temporal_center
from rhythm_flow.models.rhythm_flow import (VARIANTS, RhythmFlow, checkpoint_variant, integrate, load_model,
                                            paired_predictions)

SMALL = dict(n_eeg_ch=63, eeg_secs=16, d_eeg=32, spatial_rank=4, latent_shape=(4, 4, 2), flow_n_modes=8,
             anatomy_hidden=8, anatomy_depth=1)
B, C, T = 2, 32, 16


def small_model(variant, seed=0):
    torch.manual_seed(seed)
    return RhythmFlow(**SMALL, **VARIANTS[variant])


def inputs(model, seed=1):
    g = torch.Generator().manual_seed(seed)
    eeg = torch.randn(B, model.n_eeg_ch, model.eeg_samples, generator=g)
    smri = torch.randn(B, C, *SMALL["latent_shape"], generator=g)
    target = torch.randn(B, C, T, *SMALL["latent_shape"], generator=g)
    return eeg, smri, target


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_forward_shapes(variant):
    model = small_model(variant)
    assert model.variant == ("full" if variant == "no_leeg" else variant)
    eeg, smri, target = inputs(model)
    noise = residual_noise_like(target)
    t = torch.rand(B)
    out = model(noise, t, eeg, smri, negative_eeg=eeg.flip(0), paired_noise=noise)
    latent = (B, C, T, *SMALL["latent_shape"])
    assert out["anatomy"].shape == (B, C, *SMALL["latent_shape"])
    for key in ("deterministic", "correction", "clean", "positive_deterministic", "negative_deterministic"):
        assert out[key].shape == latent, key
    assert torch.allclose(out["deterministic"].mean(dim=2), torch.zeros(()), atol=1e-6)
    if not model.uses_eeg:
        assert out["deterministic"].abs().max() == 0


@pytest.mark.parametrize("variant", ["full", "kuramoto", "cnn", "transformer", "no_zero_ref", "learnable_hrf"])
def test_zero_eeg_gives_zero_tokens_and_zero_residual(variant):
    model = small_model(variant).eval()
    eeg, _, _ = inputs(model)
    eeg[1] = 0.0
    with torch.no_grad():
        features = model.encode_eeg(eeg)
        d = model.predict_deterministic(features)
    assert features[1].abs().max() == 0
    assert d[1].abs().max() == 0
    assert features[0].abs().max() > 0


def test_sampler_and_paired_predictions():
    model = small_model("full").eval()
    eeg, smri, target = inputs(model)
    with torch.no_grad():
        features = model.encode_eeg(eeg)
        anatomy = model.predict_anatomy(smri)
    noise = residual_noise_like(target)
    out = integrate(model, noise, features, anatomy, n_steps=4)
    assert out["clean"].shape == target.shape
    assert torch.allclose(out["clean"].mean(dim=2), anatomy, atol=1e-5)
    torch.manual_seed(3)
    correct, shuffled = paired_predictions(model, [features, features.flip(0)], anatomy, noise, n_steps=4)
    d = model.predict_deterministic(features) - model.predict_deterministic(features.flip(0))
    assert torch.allclose(correct - shuffled, temporal_center(d), atol=1e-5)


def test_conditional_flow_reads_eeg():
    model = small_model("conditional_flow").eval()
    eeg, smri, target = inputs(model)
    noise = residual_noise_like(target)
    seen = []
    model.correction_flow.eeg_cond.register_forward_hook(lambda m, i, o: seen.append(o.shape))
    with torch.no_grad():
        features = model.encode_eeg(eeg)
        model.predict_correction(noise, torch.full((B,), 0.5), features)
    assert seen == [(B, T, SMALL["flow_n_modes"])]
    with pytest.raises(ValueError):
        paired_predictions(model, [features], model.predict_anatomy(smri), noise, n_steps=2)


@pytest.mark.parametrize("variant", ["full", "smri_only", "no_encoder_coupling", "learnable_hrf"])
def test_checkpoint_round_trip(tmp_path, variant):
    model = small_model(variant).eval()
    args = type("Args", (), {})()
    args.variant, args.cohort = variant, "ds002338"
    path = tmp_path / "ckpt_final.pth"
    save_checkpoint(path, model, args, epoch=1)
    loaded, ckpt = load_model(path, "cpu")
    assert checkpoint_variant(ckpt) == variant
    assert not loaded.training
    eeg, smri, target = inputs(model)
    noise = residual_noise_like(target)
    with torch.no_grad():
        for m in (model, loaded):
            torch.manual_seed(5)
            m.out = integrate(m, noise, m.encode_eeg(eeg), m.predict_anatomy(smri), n_steps=3)["clean"]
    assert torch.equal(model.out, loaded.out)


def test_switches_only_for_vibesync():
    with pytest.raises(ValueError):
        RhythmFlow(**SMALL, encoder="cnn", rhythm_gate=False)
