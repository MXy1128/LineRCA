"""Measurement-consistency evidence (MCE) branch."""
import torch
from torch import nn


class MeasurementConsistencyBranch(nn.Module):
    """Aggregate energy, metering, voltage, and line-state consistency.

    Input shape is [batch, time, features]; output shape is [batch, causes].
    """
    def __init__(self, input_dim, hidden_dim, num_causes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim * 5, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_causes),
        )

    def forward(self, x):
        # Current state and window statistics describe background and change.
        mean = x.mean(1)
        std = x.std(1, unbiased=False)
        maximum = x.abs().amax(1)
        trend = x[:, -1] - x[:, 0]
        return self.net(torch.cat([x[:, -1], mean, std, maximum, trend], dim=-1))
