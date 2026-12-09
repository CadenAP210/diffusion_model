"""Sample-quality measures.

2-D grid: mode coverage and the fraction of samples within 3 standard deviations of a mode.

Digits: a small CNN classifier trained on the real training images provides
- accuracy: how often a class-conditional sample is recognised as the class it was asked for;
- Frechet distance (FD) between Gaussian fits to its penultimate-layer features of generated
  and real images (the idea behind FID, with a classifier suited to 8 x 8 digits);
- memorisation: a sample counts as a copy when its nearest training image is much closer than
  the second nearest (distance ratio < 1/3, the test of Carlini et al. 2023 and Somepalli et al.
  2023, here in pixel space).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg

from .data import GRID_STD, grid_centres


def grid_quality(samples):
    s = samples.detach().cpu().numpy()
    d = np.linalg.norm(s[:, None, :] - grid_centres()[None], axis=2)
    nearest = d.argmin(1)
    good = d.min(1) < 3 * GRID_STD
    counts = np.bincount(nearest[good], minlength=25)
    return dict(modes_covered=int((counts >= max(1, len(s) // 250)).sum()), within_3_std=float(good.mean()),
                mode_count_min=int(counts.min()), mode_count_max=int(counts.max()))


class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.fc = nn.Linear(128 * 2 * 2, 128)
        self.head = nn.Linear(128, 10)
        self.drop = nn.Dropout(0.3)

    def features(self, x):
        h = F.relu(self.conv1(x))
        h = F.max_pool2d(F.relu(self.conv2(h)), 2)
        h = F.max_pool2d(F.relu(self.conv3(h)), 2)
        return F.relu(self.fc(h.flatten(1)))

    def forward(self, x):
        return self.head(self.drop(self.features(x)))


def train_classifier(x, y, steps=3000, seed=0):
    """Trained on CPU with light augmentation (1-pixel shifts); about 98% test accuracy."""
    torch.manual_seed(seed)
    clf = DigitClassifier()
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(x), (128,), generator=gen)
        xb = x[idx]
        dx, dy = torch.randint(-1, 2, (2,), generator=gen).tolist()
        xb = torch.roll(xb, shifts=(dx, dy), dims=(2, 3))
        loss = F.cross_entropy(clf(xb), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return clf.eval()


@torch.no_grad()
def features(clf, x):
    return clf.features(x.cpu().float()).numpy().astype(np.float64)


def frechet_distance(f1, f2):
    m1, m2 = f1.mean(0), f2.mean(0)
    c1, c2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(c1 @ c2)  # (newer SciPy removed the `disp` argument)
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    covmean = np.real(covmean)
    return float(((m1 - m2) ** 2).sum() + np.trace(c1 + c2 - 2 * covmean))


@torch.no_grad()
def accuracy(clf, x, y):
    return float((clf(x.cpu().float()).argmax(1) == y.cpu()).float().mean())


@torch.no_grad()
def memorisation(samples, train_x, ratio=1 / 3):
    """Fraction of samples that are near-copies of a training image, and the median distance
    from a sample to its nearest training image."""
    s = samples.cpu().flatten(1).double()
    t = train_x.cpu().flatten(1).double()
    d = torch.cdist(s, t)
    two = d.topk(2, largest=False).values
    return dict(copies=float((two[:, 0] < ratio * two[:, 1]).float().mean()),
                median_nn_distance=float(two[:, 0].median()))
