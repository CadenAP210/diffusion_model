import math

import pytest
import torch

from tinydiff.data import GRID_STD, digits, grid25
from tinydiff.diffusion import Diffusion
from tinydiff.metrics import frechet_distance, grid_quality, memorisation
from tinydiff.models import MLPDenoiser, UNet
from tinydiff.oracle import GaussianOracle
from tinydiff.schedules import Schedule, cosine_schedule, linear_schedule
from tinydiff.train import train


@pytest.mark.parametrize("make", [cosine_schedule, linear_schedule])
def test_schedules(make):
    abar = make()
    assert len(abar) == 1000 and abar[0] > 0.99 and abar[-1] < 1e-2
    assert (abar[1:] < abar[:-1]).all()
    sch = Schedule(abar)
    for t in [0, 10, 500, 999]:
        assert float(sch.t_from_sigma(sch.sigmas[t])) == pytest.approx(t, abs=1e-6)
    assert 400 < float(sch.t_from_sigma(1.0)) < 600 or make is linear_schedule


@pytest.mark.parametrize("sampler,steps,tol", [("ddpm", 1000, 0.005), ("ddim", 1000, 0.005), ("heun", 25, 0.01),
                                               ("heun", 50, 0.005)])
def test_samplers_reproduce_a_gaussian_with_the_exact_denoiser(sampler, steps, tol):
    sch = Schedule(cosine_schedule())
    diff = Diffusion(GaussianOracle(sch, 0.3, 0.2), sch)
    g = torch.Generator().manual_seed(0)
    x, nfe = getattr(diff, sampler)((20000, 1), steps, generator=g)
    assert x.mean().item() == pytest.approx(0.3, abs=0.01)
    assert x.std().item() == pytest.approx(0.2, abs=tol)
    assert nfe == {"ddpm": steps, "ddim": steps, "heun": 2 * steps - 1}[sampler]


def test_sampler_error_shrinks_with_steps():
    """Euler (DDIM) with few steps makes samples too narrow; the error falls roughly as 1/steps."""
    sch = Schedule(cosine_schedule())
    diff = Diffusion(GaussianOracle(sch, 0.3, 0.2), sch)
    errs = [abs(diff.ddim((20000, 1), n, generator=torch.Generator().manual_seed(0))[0].std().item() - 0.2)
            for n in (10, 50, 250)]
    assert errs[0] > errs[1] > errs[2]
    assert errs[0] / errs[1] > 3


def test_guidance_costs_two_evaluations_and_w1_is_conditional():
    sch = Schedule(cosine_schedule())
    torch.manual_seed(0)
    model = UNet(base=16, mults=(1, 2), num_classes=10).eval()
    diff = Diffusion(model, sch)
    y = torch.arange(4)
    x = torch.randn(4, 1, 8, 8)
    e1 = diff.eps(x, 500, y, guidance=1.0)
    assert torch.allclose(e1, model(x, torch.full((4,), 500.0), y))
    e0 = diff.eps(x, 500, y, guidance=0.0)
    e3 = diff.eps(x, 500, y, guidance=3.0)
    assert torch.allclose(e3, e0 + 3 * (e1 - e0), atol=1e-5)
    _, nfe = diff.ddim((4, 1, 8, 8), 5, y=y, guidance=3.0)
    assert nfe == 10


def test_unet_shapes_and_null_label():
    m = UNet(base=16, mults=(1, 2, 2), num_classes=10)
    x = torch.randn(3, 1, 8, 8)
    out = m(x, torch.tensor([0.0, 10.5, 999.0]), torch.tensor([0, 9, 10]))
    assert out.shape == x.shape
    assert torch.allclose(out, torch.zeros_like(out))  # output layer starts at zero
    assert m(x, torch.zeros(3)).shape == x.shape  # no label -> the null label


def test_training_learns_the_grid():
    torch.manual_seed(0)
    sch = Schedule(cosine_schedule())
    diff = Diffusion(MLPDenoiser(hidden=128, depth=3), sch)
    ema, hist = train(diff, grid25(20000), steps=1500, batch=512, lr=2e-3, dev="cpu", log_every=500, ema_decay=0.99)
    assert hist[-1] < hist[0]
    diff.model = ema
    x, _ = diff.heun((2000, 2), 13, generator=torch.Generator().manual_seed(0))
    q = grid_quality(x)
    assert q["modes_covered"] >= 20 and q["within_3_std"] > 0.3


def test_grid_quality_of_real_data():
    q = grid_quality(grid25(20000, seed=1))
    assert q["modes_covered"] == 25
    assert q["within_3_std"] == pytest.approx(1 - math.exp(-4.5), abs=0.005)
    assert GRID_STD == 0.05


def test_digits_split():
    xtr, ytr, xte, yte = digits()
    assert xtr.shape == (1500, 1, 8, 8) and xte.shape == (297, 1, 8, 8)
    assert xtr.min() == -1 and xtr.max() == 1
    assert set(ytr.tolist()) == set(range(10))


def test_metrics():
    torch.manual_seed(0)
    f = torch.randn(2000, 4).double().numpy()
    assert frechet_distance(f, f) == pytest.approx(0, abs=1e-8)
    assert frechet_distance(f, f + 1.0) == pytest.approx(4.0, abs=1e-6)  # shift by 1 in 4 dims
    train_x = torch.rand(50, 1, 8, 8)
    m = memorisation(train_x[:10] + 1e-3, train_x)
    assert m["copies"] == 1.0
    assert memorisation(torch.rand(10, 1, 8, 8), train_x)["copies"] == 0.0
