"""Causal propagation evidence (CPE) support components.

The active CPE path is assembled in ``model.gat`` from the physical graph,
the DyNOTEARS graph, stacked graph-attention layers, and observable
measurement-consistency features.
"""
from .mce import MeasurementConsistencyBranch

__all__ = ["MeasurementConsistencyBranch"]

