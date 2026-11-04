"""Robust change evidence (RCE) implementations.

DM-BOCD is the default method; standard BOCPD and MAD are controlled
alternatives used in the detector comparison.
"""
from .icd import (
    BayesianOnlineEvidenceBranch,
    DiffusionScoreMatchingBOCDBranch,
    RobustEvidenceBranch,
    build_icd,
)


def build_rce(*args, **kwargs):
    """Build an RCE branch; retained ICD method names remain valid internally."""
    return build_icd(*args, **kwargs)


__all__ = [
    "BayesianOnlineEvidenceBranch",
    "DiffusionScoreMatchingBOCDBranch",
    "RobustEvidenceBranch",
    "build_rce",
]

