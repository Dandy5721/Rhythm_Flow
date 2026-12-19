"""Training arguments, one optimisation step of both objectives, and the closed-form anatomy fit."""

import pytest
import torch

from rhythm_flow.models.anatomy import KernelAnatomy
from rhythm_flow.models.rhythm_flow import RhythmFlow, model_config
from rhythm_flow.train import fit_anatomy, train_hbn, train_simultaneous
from rhythm_flow.train.losses import compute_losses_hbn, compute_losses_simultaneous

from test_models import B, C, SMALL, T, small_model

COMMON = ["--data_root", "data", "--save_dir", "run"]


def test_simultaneous_defaults():
    args = train_simultaneous.parse_args(["--cohort", "ds002336"] + COMMON)
    assert args.split[0].endswith("splits/ds002336.json") and args.eeg_secs == 32
    assert (args.lambda_anchor, args.lambda_rank, args.lambda_cond_gap, args.seed) == (0.1, 0.05, 0.1, 2027)
    multi = train_simultaneous.parse_args(["--cohort", "multi"] + COMMON)
    assert [s.rsplit("/", 1)[-1] for s in multi.split] == ["ds002336.json", "ds002338.json"] and multi.eeg_secs == 16
    with pytest.raises(SystemExit):
        train_simultaneous.parse_args(["--cohort", "multi", "--split", "splits/ds002336.json"] + COMMON)


@pytest.mark.parametrize("variant", ["no_leeg", "conditional_flow"])
def test_variants_without_eeg_loss(variant):
    args = train_simultaneous.parse_args(["--cohort", "ds002338", "--variant", variant] + COMMON)
    assert args.lambda_anchor == args.lambda_rank == 0.0


def test_hbn_defaults():
    args = train_hbn.parse_args(["--cache_dir", "cache", "--save_dir", "run", "--variant", "no_encoder_coupling"])
    config = model_config(args)
    assert (config["n_eeg_ch"], config["eeg_secs"], config["spatial_rank"], config["d_eeg"]) == (128, 30, 16, 256)
    assert config["encoder_coupling"] is False


def batch(model, hbn=False):
    g = torch.Generator().manual_seed(0)
    eeg = lambda: torch.randn(B, model.n_eeg_ch, model.eeg_samples, generator=g)
    out = {"eeg": eeg(), "cross_eeg": eeg(), "smri_enc": torch.randn(B, C, *SMALL["latent_shape"], generator=g),
           "fmri_enc": torch.randn(B, C, T, *SMALL["latent_shape"], generator=g)}
    if not hbn:
        out["shifted_eeg"] = eeg()
    return out


@pytest.mark.parametrize("variant", ["full", "smri_only", "no_stopgrad"])
def test_simultaneous_step(variant):
    args = train_simultaneous.parse_args(["--cohort", "ds002338", "--variant", variant] + COMMON)
    model = small_model(variant).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss, stats = compute_losses_simultaneous(model, batch(model), torch.device("cpu"), args, epoch=5, training=True)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss) and stats["flow"] > 0
    key = "anatomy_branch.out_proj.weight"
    assert not torch.equal(before[key], model.state_dict()[key])
    eeg_grad = max(float(p.grad.abs().max()) for p in model.eeg_encoder.parameters() if p.grad is not None)
    assert (eeg_grad > 0) == model.uses_eeg


def test_hbn_step():
    args = train_hbn.parse_args(["--cache_dir", "cache", "--save_dir", "run"])
    model = small_model("full").train()
    loss, stats = compute_losses_hbn(model, batch(model, hbn=True), torch.device("cpu"), args, epoch=1)
    loss.backward()
    assert torch.isfinite(loss) and stats["flow"] > 0


def test_kernel_ridge_round_trip(tmp_path):
    g = torch.Generator().manual_seed(0)
    n, shape = 12, (C, 2, 2, 1)
    smri = torch.randn(n, 3, 2, 2, generator=g)
    Y = torch.randn(n, *shape, generator=g) + smri.flatten(1)[:, :1, None, None, None]
    template = Y.mean(0, keepdim=True)
    Yc = (Y - template).flatten(1).double()
    Z, mu, sd = fit_anatomy.standardize(smri.flatten(1).double())
    r2, gamma, lam = fit_anatomy.select_loso(Z, Yc)
    assert r2 > 0 and lam < float("inf")
    path = tmp_path / "kernel.pt"
    fit_anatomy.save({"gamma": gamma, "lam": lam, "mu": mu.float(), "sd": sd.float(), "Zt": Z.float(), "Yt": Yc.float(),
                      "tmpl": template, "features": "old"}, path)
    anatomy = KernelAnatomy(path, "cpu")(smri)
    expected = template + fit_anatomy.kernel_ridge(Z, Yc, Z, gamma, lam).float().view(n, *shape)
    assert anatomy.shape == (n, *shape)
    assert torch.allclose(anatomy, expected, atol=1e-4)


def test_template_only_kernel(tmp_path):
    template = torch.randn(1, C, 2, 2, 1)
    path = tmp_path / "kernel.pt"
    fit_anatomy.save({"gamma": 1.0, "lam": float("inf"), "tmpl": template, "features": "old"}, path)
    assert torch.equal(KernelAnatomy(path, "cpu")(torch.randn(3, 4)), template.expand(3, -1, -1, -1, -1))
