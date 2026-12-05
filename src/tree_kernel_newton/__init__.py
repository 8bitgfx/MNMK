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

from .mixture import BatchForecastTicket, DelayedSafetyEnvelope, FrozenAdaptiveMixture

MNMKernel = TreeKernelNewton

__all__ = [
    "BatchForecastTicket",
    "CachedLeafEmbedder",
    "DEFAULT_EXPERTS",
    "DelayedSafetyEnvelope",
    "FrozenAdaptiveMixture",
    "MNMKernel",
    "OnlineMNMK",
    "TreeKernelNewton",
    "TKRClassifier",
    "binary_logloss",
    "block_dm_pval",
    "exact_local_irls_step",
    "sigmoid",
]
__version__ = "0.4.0"
