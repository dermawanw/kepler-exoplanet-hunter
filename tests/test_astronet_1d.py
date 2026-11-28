import numpy as np
import torch

from kepler_exoplanet_hunter.models.astronet_1d import AstroNet1D
from kepler_exoplanet_hunter.train import split_by_kepid


def test_astronet_forward_and_backward_handles_single_sample():
    model = AstroNet1D()
    g = torch.randn(1, 2001)
    l = torch.randn(1, 201)
    y = torch.tensor([1.0])

    logits = model(g, l)
    assert logits.shape == (1,)

    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(grad is not None and torch.isfinite(grad).all() for grad in grads)


def test_split_by_kepid_keeps_same_star_disjoint():
    kepids = np.array([10, 10, 11, 12, 13, 14, 20, 20, 21, 22, 23, 24])
    labels = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    train_idx, val_idx = split_by_kepid(labels, kepids, n_splits=5)
    assert set(kepids[train_idx]).isdisjoint(set(kepids[val_idx]))