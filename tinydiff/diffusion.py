"""Training objective and samplers for an epsilon-prediction diffusion model.

The network eps(x_t, t) predicts the noise that was added. From it:
    x0_hat = (x_t - sqrt(1 - abar_t) eps) / sqrt(abar_t)

Samplers:
- `ddpm`: ancestral sampling (Ho et al. 2020), on any subsequence of the training steps
  (the "respacing" of Nichol & Dhariwal 2021). It is stochastic and needs many steps.
- `ddim`: the deterministic DDIM update (Song et al. 2021, eta = 0). It is exactly Euler's method
  on the probability-flow ODE written in y = x / sqrt(abar) and sigma: dy/dsigma = eps.
- `heun`: Heun's second-order method on the same ODE, with the step spacing of Karras et al.
  (2022). It uses 2 network evaluations per step, except the last.

Every sampler returns the samples and the number of network evaluations (NFE) it used.
Classifier-free guidance: eps = eps_uncond + w (eps_cond - eps_uncond); w = 1 is plain
conditional sampling, and w = 0 is unconditional.
"""

import torch

from .schedules import Schedule


class Diffusion:
    def __init__(self, model, schedule: Schedule, p_uncond=0.0):
        self.model = model
        self.s = schedule
        self.p_uncond = p_uncond  # fraction of training labels replaced by the null label

    # ---------------------------------------------------------------- training
    def loss(self, x0, y=None):
        b = x0.shape[0]
        dev = x0.device
        t = torch.randint(0, self.s.T, (b,), device=dev)
        abar = self.s.abar.float().to(dev)[t].view(b, *([1] * (x0.dim() - 1)))
        noise = torch.randn_like(x0)
        xt = abar.sqrt() * x0 + (1 - abar).sqrt() * noise
        if y is not None and self.p_uncond > 0:
            drop = torch.rand(b, device=dev) < self.p_uncond
            y = torch.where(drop, torch.full_like(y, self.model.cond.num_classes), y)
        return ((self.model(xt, t.float(), y) - noise) ** 2).mean()

    # ---------------------------------------------------------------- network
    def eps(self, x, t, y=None, guidance=1.0):
        """Noise prediction at (fractional) timestep t, with classifier-free guidance."""
        tt = torch.full((x.shape[0],), float(t), device=x.device)
        if y is None or guidance == 1.0:
            return self.model(x, tt, y)
        null = torch.full_like(y, self.model.cond.num_classes)
        if guidance == 0.0:
            return self.model(x, tt, null)
        both = self.model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, null]))
        cond, uncond = both.chunk(2)
        return uncond + guidance * (cond - uncond)

    def _nfe(self, y, guidance):
        return 2 if (y is not None and guidance not in (0.0, 1.0)) else 1

    # ---------------------------------------------------------------- samplers
    @torch.no_grad()
    def ddpm(self, shape, steps=None, y=None, guidance=1.0, generator=None, device="cpu"):
        steps = steps or self.s.T
        ts = torch.linspace(self.s.T - 1, 0, steps).round().long().unique_consecutive()
        abar = self.s.abar
        x = torch.randn(shape, generator=generator, device="cpu").to(device)
        for i, t in enumerate(ts):
            a_t = abar[t]
            a_prev = abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, dtype=torch.float64)
            beta = 1 - a_t / a_prev  # the effective beta of this (possibly strided) step
            e = self.eps(x, t, y, guidance)
            x0 = ((x - (1 - a_t).sqrt().float() * e) / a_t.sqrt().float()).clamp(-1, 1) if self.clip else \
                (x - (1 - a_t).sqrt().float() * e) / a_t.sqrt().float()
            # posterior q(x_prev | x_t, x0)
            c0 = (a_prev.sqrt() * beta / (1 - a_t)).float()
            ct = ((1 - beta).sqrt() * (1 - a_prev) / (1 - a_t)).float()
            x = c0 * x0 + ct * x
            if i + 1 < len(ts):
                var = (beta * (1 - a_prev) / (1 - a_t)).float()
                x = x + var.sqrt() * torch.randn(shape, generator=generator, device="cpu").to(device)
        return x, len(ts) * self._nfe(y, guidance)

    @torch.no_grad()
    def ddim(self, shape, steps=50, y=None, guidance=1.0, generator=None, device="cpu", spacing="uniform"):
        sigmas = self._sigmas(steps, spacing)
        return self._ode(shape, sigmas, y, guidance, generator, device, heun=False)

    @torch.no_grad()
    def heun(self, shape, steps=18, y=None, guidance=1.0, generator=None, device="cpu", spacing="karras"):
        sigmas = self._sigmas(steps, spacing)
        return self._ode(shape, sigmas, y, guidance, generator, device, heun=True)

    sigma_max = 80.0  # the ODE samplers start here (Karras et al.); the cosine schedule ends at ~2e4

    def _sigmas(self, steps, spacing):
        smax, smin = min(self.s.sigmas[-1].item(), self.sigma_max), self.s.sigmas[0].item()
        if spacing == "karras":  # rho = 7: dense near sigma_min
            r = torch.linspace(0, 1, steps, dtype=torch.float64)
            rho = 7.0
            sig = (smax ** (1 / rho) + r * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
        else:  # uniform in the training timesteps, as in the DDIM paper
            t_max = float(self.s.t_from_sigma(smax))
            ts = torch.linspace(t_max, 0, steps)
            lo = ts.floor().long()
            hi = (lo + 1).clamp(max=self.s.T - 1)
            w = (ts - lo).double()
            sig = ((1 - w) * self.s.log_sigmas[lo] + w * self.s.log_sigmas[hi]).exp()
        return torch.cat([sig, torch.zeros(1, dtype=torch.float64)])

    def _ode(self, shape, sigmas, y, guidance, generator, device, heun):
        """Integrate dy/dsigma = eps(y / sqrt(1 + sigma^2), t(sigma)) from sigma_max to 0."""

        def f(yv, sig):
            x = yv / (1 + sig ** 2) ** 0.5
            return self.eps(x, self.s.t_from_sigma(sig).item(), y, guidance)

        # x_T ~ N(0, I), so y_T = x_T / sqrt(abar_T) = x_T * sqrt(1 + sigma_max^2)
        yv = torch.randn(shape, generator=generator, device="cpu").to(device) * float((1 + sigmas[0] ** 2).sqrt())
        nfe = 0
        for i in range(len(sigmas) - 1):
            s0, s1 = float(sigmas[i]), float(sigmas[i + 1])
            d0 = f(yv, s0)
            nfe += 1
            y1 = yv + (s1 - s0) * d0
            if heun and s1 > 0:
                d1 = f(y1, s1)
                nfe += 1
                y1 = yv + (s1 - s0) * 0.5 * (d0 + d1)
            yv = y1
        return yv, nfe * self._nfe(y, guidance)

    clip = False  # clip x0_hat to [-1, 1] in DDPM sampling (images only)
