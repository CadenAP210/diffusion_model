# tinydiff: denoising diffusion from scratch

A diffusion model written in PyTorch from the equations up: noise schedules, the training
objective, three samplers (DDPM, DDIM and Heun's method on the probability-flow ODE),
classifier-free guidance, and a small U-Net. It's about 560 lines in `tinydiff/`. The
experiments use only data that needs no download, so everything here reproduces on a laptop.

The experiments ask:
- How many network evaluations does sampling really need, and which sampler should you use?
- What does guidance trade away?
- Does a diffusion model trained on 1,500 images make new digits, or copy its training set?

![Samples](results/digits_samples.png)

```bash
pip install -e ".[dev,plots]"
pytest                                    # 13 tests, ~10 s
python examples/experiments.py 2d         # sampler study on a 2-D mixture, ~4 min on CPU
python examples/experiments.py digits     # digits: ~45 min training on an Apple M3 (MPS)
```

## What's inside

| File | Contents |
|---|---|
| `tinydiff/schedules.py` | Linear and cosine noise schedules; mapping between timestep and noise level σ |
| `tinydiff/diffusion.py` | ε-prediction loss with label dropout; the DDPM, DDIM and Heun samplers; classifier-free guidance |
| `tinydiff/models.py` | Sinusoidal time embedding, MLP denoiser (2-D), U-Net with FiLM-style residual blocks and self-attention (8×8 images) |
| `tinydiff/train.py` | AdamW with warm-up, gradient clipping, EMA weights |
| `tinydiff/metrics.py` | Mode coverage; classifier accuracy, Fréchet distance and a memorisation test for digits |
| `tinydiff/oracle.py` | The exact optimal denoiser for Gaussian data, used to measure sampler error alone |

The forward process is q(x_t | x_0) = N(√ᾱ_t x_0, (1 − ᾱ_t) I) with T = 1000 steps and the
cosine schedule. The network predicts the added noise ε. All three samplers use the same
network:

- **DDPM** samples ancestrally from the posterior q(x_{t−1} | x_t, x̂_0). It can skip steps by
  using a subsequence of timesteps.
- **DDIM** (η = 0) is deterministic. Written in y = x/√ᾱ and σ = √((1 − ᾱ)/ᾱ), the
  probability-flow ODE is simply dy/dσ = ε, and DDIM is exactly Euler's method on it.
- **Heun** is the second-order corrector on the same ODE, with Karras et al.'s step spacing.
  It costs two network evaluations (NFE) per step, minus one at the end.

## 1. Sampler error alone: the exact denoiser

For Gaussian data the optimal noise predictor has a closed form. Plugged in as the "network",
it removes all learning error, so any mistake in the samples comes from the sampler.
The data are N(0.3, 0.2²) and the table gives the standard deviation of 50,000 samples:

| NFE | 5 | 9–10 | 19–25 | 49–50 | 99–100 | 250 | 1000 |
|---|---|---|---|---|---|---|---|
| DDPM | | 0.125 | 0.159 (25) | | 0.186 | | 0.198 |
| DDIM | 0.088 | 0.139 | 0.175 (25) | 0.187 | | 0.197 | **0.199** |
| Heun | 1.65 | 0.499 | 0.252 (19), 0.228 (25) | **0.206** | **0.201** | | |

With 10 or more evaluations every sampler gets the mean right (0.295–0.301). The spread converges to 0.2, but slowly and
from different sides:

- **Euler-type samplers (DDPM, DDIM) shrink the distribution.** At 10 steps the spread is
  30% too narrow.
- **Heun overshoots with too few steps.** It is far too wide below about 10 steps.
- **Past about 20 NFE Heun is clearly the most accurate:** 3% off at 49 NFE, where DDIM is
  still 6% off at 50.

`tests/` checks that each sampler converges to the right answer.

## 2. A 2-D mixture of 25 Gaussians

An MLP denoiser (20k steps, 110 s on a CPU) learns a 5 × 5 grid of Gaussians with σ = 0.05.
With the true density known, quality can be measured exactly. For real data, 98.9% of points
fall within 3σ of a mode.

![2-D sampler comparison](results/grid2d.png)

Fraction of 5,000 samples within 3σ of a mode:

| NFE | ≈10 | ≈25 | ≈50 | ≈100 | 1000 |
|---|---|---|---|---|---|
| DDPM | 6% | 37% | 79% | 95% | 97.4% |
| DDIM | 57% | 89% | 94% | 96% | |
| Heun | 15% (9) | 93% | 95% | 96% | |

- **The deterministic samplers need far fewer evaluations than DDPM.** DDIM at 25 NFE matches
  DDPM at about 80.
- **Heun wins at about 25 NFE and loses badly below 20,** as the exact-denoiser test predicts.
- Even 1,000 DDPM steps reach 97.4%, not 98.9%. The remaining gap is the network's own error.
- Every sampler covers all 25 modes from about 20 evaluations upwards. DDIM gets there with 10, but DDPM with 10 covers only 2.

## 3. Handwritten digits

**Data:** scikit-learn's 1,797 digits (8 × 8, bundled, no download), split 1,500 for training
and 297 held out.

**Model:** a class-conditional U-Net with 1.7M parameters, trained for 20,000 steps at batch
size 128 (45 minutes on an M3 GPU). During training 10% of labels are dropped, which enables
classifier-free guidance.

**Measurements:** a separate small CNN classifier, trained on the training set, scores 99.7% on the
held-out digits. It provides:
- **accuracy:** is a sample recognised as the digit it was asked for?
- **Fréchet distance (FD):** the idea behind FID, computed on the classifier's features
  between 1,500 samples and the training set;
- **memorisation:** a sample counts as a near-copy if its nearest training image is less than a
  third as far as the second nearest (the test of Carlini et al. 2023).

![Digit metrics](results/digits_metrics.png)

### Sampling cost (w = 1)

| NFE | 5 | 10 | ≈25 | ≈50 | ≈100 | 1000 |
|---|---|---|---|---|---|---|
| DDPM | | 281 | 279 | 268 | 250 | 2.4 |
| DDPM, x̂₀ clipped to [−1, 1] | | 6.6 | 3.9 | 2.5 | **1.9** | 2.3 |
| DDIM | 10.6 | 6.1 | 3.5 | 2.7 | 2.4 | |
| Heun | 373 | 32 (9) | **1.9** | 2.1 | 2.2 | |

- **Plain DDPM fails with fewer than 1,000 steps.** With strided steps, its first step divides the
  noise prediction by √ᾱ ≈ 5 × 10⁻⁵. Any error is amplified into a wildly out-of-range image
  estimate, and recognisability drops to 51%. Clipping that estimate to the pixel range, as
  the original DDPM code does, fixes this completely. I report both because it is easy to miss.
- **Heun matches the best result (FD 1.9) with 25 evaluations instead of 100,** as on the
  2-D grid. It is unusable below about 10 evaluations.

### Guidance: what it buys and what it costs

| w | recognised | FD | within-class diversity | near-copies |
|---|---|---|---|---|
| 0 (unconditional) | (10%, by chance) | 4.8 | 45.6 (all classes mixed) | 0.1% |
| **1 (plain conditional)** | 99.9% | **2.1** | 17.1 | 3.1% |
| 1.5 | 100% | 6.0 | 16.5 | 5.7% |
| 2 | 100% | 9.0 | 16.3 | 8.3% |
| 3 | 100% | 13.2 | 16.0 | 11.7% |
| 5 | 100% | 17.4 | 16.0 | **12.8%** |
| *real held-out digits* | *99.7%* | | *18.4* | *0%* |

On this data, guidance has almost nothing to buy. The conditional model already makes
recognisable digits 99.9% of the time. Raising w pushes samples towards the most typical,
classifiable shape of each digit. Diversity falls, FD rises eightfold by w = 5, and samples
increasingly land on top of specific training images. For large image models guidance
is essential; here it mostly shows the cost side of the trade.

### Does it copy its training set?

![Nearest training images](results/nearest.png)

The top row shows one sample per class; under each is the nearest of the 1,500 training
images. They are clearly related but mostly not identical. Over the course of training the
model drifts towards its data:

| training step | 2,500 | 5,000 | 10,000 | 15,000 | 20,000 |
|---|---|---|---|---|---|
| FD | 106 | 3.4 | 1.9 | 2.0 | 2.1 |
| median distance to nearest training image | 2.90 | 2.03 | 1.76 | 1.55 | 1.36 |
| near-copies | 0% | 0% | 0.07% | 0.8% | 3.1% |

For comparison, held-out real digits sit at a median distance of 2.05 from the training set,
with no near-copies. At step 5,000, samples are as far from the training set as new real
digits are. By step 20,000, they are a third closer and 3% are near-copies, while FD has
stopped improving since step 10,000. A related symptom: 297 samples are *closer* to the
training set than 297 real held-out digits are (FD 6.7 against 7.8).

With 1,500 images and 1.7M parameters, the model gradually memorises. Training longer only
moves it further from generalisation. A real run would stop at about 10k steps, or use more
data or a smaller network.

### Denoising, step by step

![Trajectory](results/trajectory.png)

The network's estimate of the clean image along a 12-step Heun run. The class is decided
within the first few steps, at very high noise. The later steps only refine strokes.

## Notes

- Sampling uses the EMA weights (decay 0.999), as is standard.
- FD uses 1,500 samples against the 1,500 training images. With 128 features and only 297
  test images, the reference value (7.8) carries a small-sample bias, so it is compared
  against 297 samples, not 1,500.
- The ODE samplers start at σ = 80 rather than the cosine schedule's σ_max ≈ 2 × 10⁴,
  following Karras et al. The DDPM sampler uses the full schedule.
- Numbers come from one training run with fixed seeds. MPS kernels are not bit-for-bit
  deterministic, so a rerun gives slightly different digits but the same picture.

## License

MIT. See [LICENSE](LICENSE).
