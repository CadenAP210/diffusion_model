"""Training loop with an exponential moving average (EMA) of the weights, which is what gets
sampled from: it gives noticeably cleaner samples than the raw weights."""

import copy
import time

import torch


def device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class EMA:
    def __init__(self, model, decay=0.999):
        self.model = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p, 1 - self.decay)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


def train(diffusion, x, y=None, steps=10000, batch=256, lr=2e-4, ema_decay=0.999, warmup=500, seed=0,
          dev=None, log_every=1000, callback=None):
    """Trains diffusion.model on the tensor dataset x (labels y optional). Returns the EMA copy
    of the model and the loss history (mean per log interval)."""
    dev = dev or device()
    torch.manual_seed(seed)
    model = diffusion.model.to(dev)
    x = x.to(dev)
    y = y.to(dev) if y is not None else None
    ema = EMA(model, ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    history, running, t0 = [], 0.0, time.time()
    model.train()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(x), (batch,), generator=gen).to(dev)
        loss = diffusion.loss(x[idx], y[idx] if y is not None else None)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model)
        running += loss.item()
        if step % log_every == 0:
            history.append(running / log_every)
            print(f"  step {step:6d}  loss {history[-1]:.4f}  ({time.time() - t0:.0f} s)", flush=True)
            running = 0.0
            if callback:
                callback(step, ema.model)
    model.eval()
    return ema.model, history
