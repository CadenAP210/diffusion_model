"""Noise schedules for a discrete-time diffusion with T steps.

The forward process is q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I), so a schedule is
just the decreasing sequence abar_0 > ... > abar_{T-1}. It is also handy to describe each step
by sigma_t = sqrt((1 - abar_t) / abar_t): the noise level of x_t / sqrt(abar_t), the variable the
probability-flow ODE is simplest in (Karras et al. 2022).
"""

import math

import torch


def linear_schedule(T=1000, beta_start=1e-4, beta_end=0.02):
    """Ho et al. (2020): betas rising linearly."""
    betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
    return torch.cumprod(1.0 - betas, dim=0)


def cosine_schedule(T=1000, s=0.008):
    """Nichol & Dhariwal (2021): abar_t = cos^2 of a shifted ramp, betas clipped at 0.999."""
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    abar = f / f[0]
    betas = (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
    return torch.cumprod(1.0 - betas, dim=0)


class Schedule:
    def __init__(self, abar):
        self.abar = abar.to(torch.float64)
        self.T = len(abar)
        self.sigmas = torch.sqrt((1 - self.abar) / self.abar)
        self.log_sigmas = self.sigmas.log()

    def t_from_sigma(self, sigma):
        """Fractional timestep with the given noise level (interpolating log sigma), so the
        network can be evaluated between its training timesteps."""
        ls = torch.as_tensor(sigma, dtype=torch.float64).log().clamp(self.log_sigmas[0], self.log_sigmas[-1])
        idx = torch.searchsorted(self.log_sigmas, ls.reshape(-1)).clamp(1, self.T - 1)
        lo, hi = self.log_sigmas[idx - 1], self.log_sigmas[idx]
        w = (ls.reshape(-1) - lo) / (hi - lo)
        return (idx - 1 + w).reshape(ls.shape)
