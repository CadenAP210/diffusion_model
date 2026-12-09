"""The exact optimal noise predictor for Gaussian data, which separates sampler error from
network error: with it, every sampler would reproduce the data exactly if it had no
discretisation error."""

import torch


class GaussianOracle(torch.nn.Module):
    """For data N(m, s^2): x_t ~ N(sqrt(a) m, a s^2 + 1 - a), so
    E[eps | x_t] = sqrt(1 - a) (x_t - sqrt(a) m) / (a s^2 + 1 - a)."""

    def __init__(self, schedule, m, s):
        super().__init__()
        self.sch, self.m, self.s = schedule, m, s

    def forward(self, x, t, y=None):
        t = t.double().cpu()
        lo = t.floor().long().clamp(0, self.sch.T - 1)
        hi = (lo + 1).clamp(max=self.sch.T - 1)
        w = (t - lo).view(-1, *([1] * (x.dim() - 1)))
        la = (1 - w) * self.sch.abar[lo].log().view_as(w) + w * self.sch.abar[hi].log().view_as(w)
        a = la.exp().to(x.device)
        out = (1 - a).sqrt() * (x.double() - a.sqrt() * self.m) / (a * self.s ** 2 + 1 - a)
        return out.float()
