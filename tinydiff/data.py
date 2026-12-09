"""Datasets that need no download.

- `grid25`: a mixture of 25 Gaussians on a 5 x 5 grid. The true density is known, so sample
  quality can be measured exactly: how many modes are covered, and what fraction of samples
  land near a mode.
- `digits`: scikit-learn's 1,797 handwritten digits (8 x 8, 17 grey levels), scaled to [-1, 1]
  and split 1,500 / 297 for training and testing.
"""

import numpy as np
import torch

GRID_STD = 0.05


def grid_centres():
    g = np.linspace(-1.0, 1.0, 5)
    return np.array([(x, y) for x in g for y in g])


def grid25(n, seed=0):
    rng = np.random.default_rng(seed)
    c = grid_centres()[rng.integers(0, 25, n)]
    return torch.tensor(c + GRID_STD * rng.standard_normal((n, 2)), dtype=torch.float32)


def digits(seed=0):
    """(train_x, train_y, test_x, test_y); images are (N, 1, 8, 8) in [-1, 1]."""
    from sklearn.datasets import load_digits

    d = load_digits()
    x = torch.tensor(d.images / 16.0 * 2 - 1, dtype=torch.float32)[:, None]
    y = torch.tensor(d.target, dtype=torch.long)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    tr, te = perm[:1500], perm[1500:]
    return x[tr], y[tr], x[te], y[te]
