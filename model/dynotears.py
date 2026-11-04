"""Sparse lagged causal graph estimator with a NOTEARS constraint."""
from __future__ import annotations
import numpy as np
import torch


def fit_dynotears(series, lags=2, steps=120, lr=0.02, l1=0.01, quantile=0.85, seed=42):
    """Estimate a directed dynamic graph from lagged relationships.

    Input shape is [time, nodes]. W[k,i,j] represents the lag-k effect from
    node i to node j. Absolute lag weights form edge strengths and the
    differentiable NOTEARS constraint enforces acyclicity.
    """
    torch.manual_seed(seed)
    x = torch.as_tensor(np.asarray(series), dtype=torch.float32)
    x = (x - x.mean(0)) / x.std(0).clamp_min(1e-6)
    # Target is the current state; lagged stores the preceding states.
    target = x[lags:]
    lagged = torch.stack([x[lags-k:-k] for k in range(1, lags + 1)], dim=1)
    # Bind dtype explicitly for deterministic behavior across import orders.
    w = torch.zeros(lags, x.shape[1], x.shape[1], dtype=x.dtype, requires_grad=True)
    opt = torch.optim.Adam([w], lr=lr)
    rho, alpha = 1.0, 0.0
    for step in range(steps):
        opt.zero_grad()
        # Prediction error, L1 sparsity, and augmented acyclicity penalty.
        pred = torch.einsum("tld,ldj->tj", lagged, w)
        strength = w.abs().sum(0)
        h = torch.trace(torch.matrix_exp(strength.square())) - x.shape[1]
        loss = (pred-target).square().mean() + l1*w.abs().mean() + alpha*h + 0.5*rho*h*h
        loss.backward(); opt.step()
        if (step + 1) % max(steps // 4, 1) == 0:
            alpha += rho * float(h.detach()); rho = min(rho * 2.0, 1e5)
    score = w.detach().abs().sum(0).numpy()
    np.fill_diagonal(score, 0.0)
    score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
    # Quantile sparsification plus self-loops for node-state retention.
    positive = score[score > 1e-12]
    threshold = np.quantile(positive, quantile) if positive.size else np.inf
    adjacency = (score >= threshold).astype(np.float32)
    np.fill_diagonal(adjacency, 1.0)
    return torch.from_numpy(adjacency), score
