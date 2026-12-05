"""tree-kernel-newton / MNMK: Closed-form Supervised Tree-Kernel Local-Newton Post-Processing for GBDTs."""

from .core import TreeKernelNewton, binary_logloss, block_dm_pval, sigmoid
from .multiscale import TKRClassifier

MNMKernel = TreeKernelNewton

__all__ = [
    "MNMKernel",
    "TreeKernelNewton",
    "TKRClassifier",
    "binary_logloss",
    "block_dm_pval",
    "sigmoid",
]
__version__ = "0.1.0"
