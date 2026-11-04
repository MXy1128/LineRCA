"""Single-parameter fusion of propagation and individual-change evidence."""
import torch
from torch import nn


class AdaptiveEvidenceFusion(nn.Module):
    """Compute gamma*change + (1-gamma)*propagation.

    The module contains one trainable scalar, ``gamma_logit``. Its sigmoid is
    constrained to [0, 1], and the complementary branch weight is 1-gamma.
    """

    def __init__(self):
        super().__init__()
        self.gamma_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, topological, individual):
        gamma = torch.sigmoid(self.gamma_logit)
        fused = gamma * individual + (1.0 - gamma) * topological
        weights = torch.stack([1.0 - gamma, gamma]).expand(len(topological), -1)
        return fused, weights
