"""tree-kernel-newton / MNMK: Closed-form Supervised Tree-Kernel Local-Newton Post-Processing for GBDTs."""

from .core import (
    CachedLeafEmbedder,
    TreeKernelNewton,
    binary_logloss,
    block_dm_pval,
    sigmoid,
)
from .multiscale import TKRClassifier
from .online import DEFAULT_EXPERTS, OnlineMNMK, exact_local_irls_step

MNMKernel = TreeKernelNewton

__all__ = [
    "CachedLeafEmbedder",
    "DEFAULT_EXPERTS",
    "MNMKernel",
    "OnlineMNMK",
    "TreeKernelNewton",
    "TKRClassifier",
    "binary_logloss",
    "block_dm_pval",
    "exact_local_irls_step",
    "sigmoid",
]
__version__ = "0.3.0"
