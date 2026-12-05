"""Residual Memory Adapter (RMA).

A nonparametric adapter for frozen predictors. The base model is never modified.
RMA keeps a memory of the base model's recent residuals, corrects at a global and a
local scale, mixes those corrections with the frozen base as one of the experts
(so it can always fall back to it), and supports instant rollback (``disable()``)
and exact deletion of remembered rows (``evict(ids)``).

Names:
    ResidualMemoryAdapter   streaming adapter (formerly ``OnlineMNMK``)
    StaticResidualAdapter   offline post-processor (formerly ``MNMKernel`` / ``TreeKernelNewton``)

The previous names remain available, and ``import mnmk`` keeps working.
"""

from tree_kernel_newton.core import (
    CachedLeafEmbedder,
    TreeKernelNewton,
    binary_logloss,
    block_dm_pval,
    sigmoid,
)
from tree_kernel_newton.multiscale import TKRClassifier
from tree_kernel_newton.mixture import FrozenAdaptiveMixture
from tree_kernel_newton.online import DEFAULT_EXPERTS, OnlineMNMK, exact_local_irls_step

ResidualMemoryAdapter = OnlineMNMK
StaticResidualAdapter = TreeKernelNewton

# Previous names, kept for compatibility.
MNMKernel = TreeKernelNewton

__all__ = [
    "ResidualMemoryAdapter",
    "StaticResidualAdapter",
    "CachedLeafEmbedder",
    "DEFAULT_EXPERTS",
    "FrozenAdaptiveMixture",
    "TKRClassifier",
    "binary_logloss",
    "block_dm_pval",
    "exact_local_irls_step",
    "sigmoid",
    # previous names
    "MNMKernel",
    "OnlineMNMK",
    "TreeKernelNewton",
]
__version__ = "0.3.0"
