"""Reproduces every number and figure in the README.

    python examples/experiments.py 2d        # ~3 minutes on a laptop CPU
    python examples/experiments.py digits    # ~35 minutes on an Apple M3 (MPS)

Results go to results/results.json (each part updates its own key) and results/*.png.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tinydiff.data import digits, grid25  # noqa: E402
from tinydiff.diffusion import Diffusion  # noqa: E402
from tinydiff.metrics import (accuracy, features, frechet_distance, grid_quality, memorisation,  # noqa: E402
                              train_classifier)
from tinydiff.models import MLPDenoiser, UNet  # noqa: E402
from tinydiff.oracle import GaussianOracle  # noqa: E402
from tinydiff.schedules import Schedule, cosine_schedule  # noqa: E402
from tinydiff.train import device, train  # noqa: E402

RESULTS = root / "results"
CKPT = root / "checkpoints"
TRUE_WITHIN_3_STD = 1 - np.exp(-4.5)  # P(|z| < 3) for a 2-D standard normal


def save(key, value):
    path = RESULTS / "results.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = value
    path.write_text(json.dumps(data, indent=1))


# ------------------------------------------------------------------------------------------ 2-D
def run_oracle():
    """Sampler error alone: Gaussian data N(0.3, 0.2^2) with the exact denoiser."""
    sch = Schedule(cosine_schedule())
    diff = Diffusion(GaussianOracle(sch, 0.3, 0.2), sch)
    rows = []
    for name, steps in [("ddpm", [10, 25, 100, 1000]), ("ddim", [5, 10, 25, 50, 250, 1000]),
                        ("heun", [3, 5, 10, 13, 25, 50])]:
        for st in steps:
            x, nfe = getattr(diff, name)((50000, 1), st, generator=torch.Generator().manual_seed(0))
            rows.append(dict(sampler=name, steps=st, nfe=nfe, mean=x.mean().item(), std=x.std().item()))
            print("  oracle", rows[-1], flush=True)
    save("oracle", dict(true_mean=0.3, true_std=0.2, rows=rows))


def run_2d():
    run_oracle()
    sched = Schedule(cosine_schedule())
    diff = Diffusion(MLPDenoiser(), sched)
    t = time.time()
    ema, hist = train(diff, grid25(100_000), steps=20_000, batch=512, lr=1e-3, dev="cpu", log_every=2000)
    train_s = time.time() - t
    diff.model = ema.cpu()
    out = {"train_seconds": train_s, "true_within_3_std": TRUE_WITHIN_3_STD, "samplers": {}}
    configs = [("DDPM", diff.ddpm, {}, [10, 25, 50, 100, 250, 1000]),
               ("DDIM", diff.ddim, {}, [5, 10, 25, 50, 100]),
               ("DDIM, Karras spacing", diff.ddim, {"spacing": "karras"}, [5, 10, 25, 50, 100]),
               ("Heun", diff.heun, {}, [3, 5, 10, 13, 25, 50])]
    samples_for_plot = {}
    for name, fn, kw, steps in configs:
        rows = []
        for st in steps:
            g = torch.Generator().manual_seed(1)
            x, nfe = fn((5000, 2), st, generator=g, **kw)
            q = grid_quality(x)
            rows.append(dict(steps=st, nfe=nfe, **q))
            print(f"  {name:22s} steps {st:5d}  NFE {nfe:5d}  {q}", flush=True)
            samples_for_plot[(name, nfe)] = x.numpy()
        out["samplers"][name] = rows
    save("grid2d", out)

    # quality against NFE
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
    colors = {"DDPM": "#e07a5f", "DDIM": "#7fb8d6", "DDIM, Karras spacing": "#2e86ab", "Heun": "#1b4965"}
    for name, rows in out["samplers"].items():
        ax.semilogx([r["nfe"] for r in rows], [r["within_3_std"] for r in rows], "o-", color=colors[name], label=name)
    ax.axhline(TRUE_WITHIN_3_STD, color="k", ls="--", lw=0.8, label="real data (98.9%)")
    ax.set_xlabel("network evaluations per sample (NFE)")
    ax.set_ylabel("fraction of samples within 3σ of a mode")
    ax.set_title("2-D grid of 25 Gaussians: quality vs sampling cost", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.02)
    # samples: few steps vs many
    ax2.axis("off")
    picks = [("DDPM", 10), ("DDPM", 50), ("DDPM", 1000), ("Heun", 9), ("Heun", 25), ("Heun", 99)]
    for k, (name, nfe) in enumerate(picks):
        a = fig.add_axes([0.56 + (k % 3) * 0.145, 0.53 - (k // 3) * 0.45, 0.13, 0.36])
        s = samples_for_plot[(name, nfe)][:2000]
        a.scatter(s[:, 0], s[:, 1], s=0.3, color=colors[name])
        a.set_xlim(-1.5, 1.5)
        a.set_ylim(-1.5, 1.5)
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(f"{name}, NFE {nfe}", fontsize=8)
    fig.savefig(RESULTS / "grid2d.png", dpi=130, bbox_inches="tight")


# --------------------------------------------------------------------------------------- digits
def sample(diff, n_per_class, sampler="heun", steps=25, guidance=1.0, seed=1, dev="cpu"):
    y = torch.arange(10).repeat_interleave(n_per_class).to(dev)
    g = torch.Generator().manual_seed(seed)
    diff.clip = sampler == "ddpm_clip"
    fn = getattr(diff, "ddpm" if sampler == "ddpm_clip" else sampler)
    x, nfe = fn((len(y), 1, 8, 8), steps, y=y, guidance=guidance, generator=g, device=dev)
    return x.clamp(-1, 1).cpu(), y.cpu(), nfe


def within_class_diversity(clf, x, y):
    """Mean pairwise distance between classifier features of samples of the same class."""
    f = torch.tensor(features(clf, x))
    out = []
    for c in range(10):
        fc = f[y == c]
        if len(fc) > 1:
            out.append(torch.pdist(fc).mean().item())
    return float(np.mean(out))


def run_digits(reuse=False):
    """reuse=True skips training and evaluates the saved final checkpoint (same numbers, minutes not an hour)."""
    dev = device()
    xtr, ytr, xte, yte = digits()
    t = time.time()
    clf = train_classifier(xtr, ytr)
    f_train, f_test = features(clf, xtr), features(clf, xte)
    ref = dict(classifier_test_accuracy=accuracy(clf, xte, yte),
               fd_test_vs_train=frechet_distance(f_test, f_train),
               test_diversity=within_class_diversity(clf, xte, yte),
               test_memorisation=memorisation(xte, xtr), classifier_seconds=time.time() - t)
    print("reference:", ref, flush=True)

    sched = Schedule(cosine_schedule())
    diff = Diffusion(UNet(base=32, num_classes=10, dropout=0.1), sched, p_uncond=0.1)
    progress = []

    def evaluate(step, model):
        diff_eval = Diffusion(model, sched)
        x, y, _ = sample(diff_eval, 150, dev=dev)
        row = dict(step=step, fd=frechet_distance(features(clf, x), f_train), accuracy=accuracy(clf, x, y),
                   **memorisation(x, xtr))
        progress.append(row)
        print("   ", row, flush=True)
        CKPT.mkdir(exist_ok=True)
        torch.save(model.state_dict(), CKPT / f"digits_{step}.pt")

    if reuse:
        old = json.loads((RESULTS / "results.json").read_text())["digits"]
        ema = diff.model.to(dev)
        ema.load_state_dict(torch.load(CKPT / "digits_20000.pt", map_location=dev))
        ema.eval()
        train_s, hist, progress = old["train_seconds"], old["loss"], old["progress"]
    else:
        t = time.time()
        ema, hist = train(diff, xtr, ytr, steps=20_000, batch=128, lr=2e-4, log_every=2500, callback=evaluate,
                          dev=dev)
        train_s = time.time() - t
    diff.model = ema
    out = dict(reference=ref, train_seconds=train_s, device=dev, loss=hist, progress=progress,
               parameters=sum(p.numel() for p in ema.parameters()))

    # samplers at w = 1 (plain conditional sampling)
    out["samplers"] = {}
    for name, steps in [("ddpm", [10, 25, 50, 100, 250, 1000]), ("ddpm_clip", [10, 25, 50, 100, 250, 1000]),
                        ("ddim", [5, 10, 25, 50, 100]),
                        ("heun", [3, 5, 10, 13, 25, 50])]:
        rows = []
        for st in steps:
            x, y, nfe = sample(diff, 150, name, st, dev=dev)
            rows.append(dict(steps=st, nfe=nfe, fd=frechet_distance(features(clf, x), f_train),
                             accuracy=accuracy(clf, x, y)))
            print(f"  {name} {st}: {rows[-1]}", flush=True)
        out["samplers"][name] = rows

    # classifier-free guidance
    out["guidance"] = []
    grids = {}
    for w in [0.0, 1.0, 1.5, 2.0, 3.0, 5.0]:
        x, y, nfe = sample(diff, 150, "heun", 25, guidance=w, dev=dev)
        row = dict(w=w, nfe=nfe, fd=frechet_distance(features(clf, x), f_train), accuracy=accuracy(clf, x, y),
                   diversity=within_class_diversity(clf, x, y), **memorisation(x, xtr))
        out["guidance"].append(row)
        print(f"  guidance {w}: {row}", flush=True)
        grids[w] = (x, y)
    # FD at the test set's sample size, for comparison with the real-data reference
    x, y, _ = sample(diff, 30, "heun", 25, dev=dev, seed=7)
    out["fd_297_samples"] = frechet_distance(features(clf, x[:297]), f_train)
    save("digits", out)
    figures(diff, grids, xtr, dev, out)


def image_grid(ax, x, rows, cols, title):
    x = (x[: rows * cols, 0].numpy() + 1) / 2
    canvas = np.ones((rows * 9 + 1, cols * 9 + 1))
    for k in range(rows * cols):
        r, c = divmod(k, cols)
        canvas[1 + r * 9: 1 + r * 9 + 8, 1 + c * 9: 1 + c * 9 + 8] = x[k]
    ax.imshow(canvas, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def figures(diff, grids, xtr, dev, out):
    # samples at three guidance scales: one row per class
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, w in zip(axes, [0.0, 1.0, 3.0]):
        x, y = grids[w]
        pick = torch.cat([torch.nonzero(y == c)[:10, 0] for c in range(10)])
        acc = next(r["accuracy"] for r in out["guidance"] if r["w"] == w)
        label = "unconditional (w = 0)" if w == 0 else f"guidance w = {w:g}, recognised {acc:.0%}"
        image_grid(ax, x[pick], 10, 10, label)
    fig.tight_layout()
    fig.savefig(RESULTS / "digits_samples.png", dpi=130)

    # nearest training images: are samples copies?
    x, _ = grids[1.0]
    x = x[::150][:10]  # one sample of each class
    d = torch.cdist(x.flatten(1), xtr.flatten(1))
    nn_idx = d.argmin(1)
    fig, ax = plt.subplots(figsize=(8, 2.2))
    image_grid(ax, torch.cat([x, xtr[nn_idx]]), 2, 10, "top: samples; bottom: nearest of the 1,500 training images")
    fig.tight_layout()
    fig.savefig(RESULTS / "nearest.png", dpi=130)

    # the denoising trajectory: x0 prediction along a Heun run
    torch.manual_seed(3)
    sigmas = diff._sigmas(12, "karras")
    y = torch.arange(10).to(dev)
    yv = torch.randn(10, 1, 8, 8).to(dev) * float((1 + sigmas[0] ** 2).sqrt())
    snaps = []
    with torch.no_grad():
        for i in range(len(sigmas) - 1):
            s0, s1 = float(sigmas[i]), float(sigmas[i + 1])
            xin = yv / (1 + s0 ** 2) ** 0.5
            e = diff.eps(xin, diff.s.t_from_sigma(s0).item(), y)
            snaps.append((yv - s0 * e).clamp(-1, 1).cpu())  # x0 prediction
            d0 = e
            y1 = yv + (s1 - s0) * d0
            if s1 > 0:
                e1 = diff.eps(y1 / (1 + s1 ** 2) ** 0.5, diff.s.t_from_sigma(s1).item(), y)
                y1 = yv + (s1 - s0) * 0.5 * (d0 + e1)
            yv = y1
    snaps.append(yv.clamp(-1, 1).cpu())
    fig, ax = plt.subplots(figsize=(9, 8))
    stack = torch.stack(snaps, 1).reshape(-1, 1, 8, 8)
    image_grid(ax, stack, 10, len(snaps), "the network's guess of the clean image at each of 12 Heun steps "
               "(left: pure noise)")
    fig.tight_layout()
    fig.savefig(RESULTS / "trajectory.png", dpi=130)

    # quality vs NFE and the guidance trade-off
    fig, (ax, ax2, ax3) = plt.subplots(1, 3, figsize=(19, 4.6))
    colors = {"ddpm": "#f0b8a8", "ddpm_clip": "#e07a5f", "ddim": "#2e86ab", "heun": "#1b4965"}
    labels = {"ddpm": "DDPM", "ddpm_clip": "DDPM, x0 clipped", "ddim": "DDIM", "heun": "Heun"}
    for name, rows in out["samplers"].items():
        ax.loglog([r["nfe"] for r in rows], [r["fd"] for r in rows], "o-", color=colors[name], label=labels[name])
    ax.axhline(out["reference"]["fd_test_vs_train"], color="k", ls="--", lw=0.8,
               label="297 real held-out digits")
    ax.set_xlabel("network evaluations per sample (NFE)")
    ax.set_ylabel("Fréchet distance to training set")
    ax.set_title("Digits: quality vs sampling cost (w = 1)", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    g = [r for r in out["guidance"] if r["w"] >= 1]
    ws = [r["w"] for r in g]
    ax2.plot(ws, [r["fd"] for r in g], "o-", color="#1b4965", label="Fréchet distance (left axis)")
    ax2.set_xlabel("guidance scale w")
    ax2.set_ylabel("Fréchet distance to training set")
    ax2.grid(alpha=0.3)
    ax2b = ax2.twinx()
    ax2b.plot(ws, [100 * r["copies"] for r in g], "s--", color="#e07a5f", label="near-copies, % (right axis)")
    ax2b.set_ylabel("near-copies of training images (%)")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax2.set_title("Stronger guidance: further from the data, more copying", fontsize=10)

    prog = out["progress"]
    steps = [r["step"] for r in prog]
    ax3.plot(steps, [r["median_nn_distance"] for r in prog], "o-", color="#1b4965",
             label="median distance to nearest training image")
    ax3.axhline(out["reference"]["test_memorisation"]["median_nn_distance"], color="k", ls="--", lw=0.8,
                label="same, for held-out real digits")
    ax3.set_xlabel("training step")
    ax3.set_ylabel("pixel distance")
    ax3.grid(alpha=0.3)
    ax3b = ax3.twinx()
    ax3b.plot(steps, [100 * r["copies"] for r in prog], "s--", color="#e07a5f", label="near-copies, % (right axis)")
    ax3b.set_ylabel("near-copies of training images (%)")
    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    ax3.set_title("Longer training: samples drift towards the training set (w = 1)", fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS / "digits_metrics.png", dpi=130)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    parts = sys.argv[1:] or ["2d", "digits"]
    if "2d" in parts:
        run_2d()
    if "digits" in parts:
        run_digits(reuse="--reuse" in parts)
