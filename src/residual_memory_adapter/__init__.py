"""Residual Memory Adapter (RMA).

A nonparametric adapter for frozen predictors. The base model is never modified.
RMA keeps a memory of the base model's recent residuals, corrects at a global and a
local scale, mixes those corrections with the frozen base as one of the experts
(so it can always fall back to it), and supports instant rollback (``disable()``)
and exact deletion of remembered rows (``evict(ids)``).

Main classes:
    ResidualMemoryAdapter   streaming adapter
    StaticResidualAdapter   offline post-processor for a fitted K-fold ensemble
    FrozenAdaptiveMixture   wrapper with a proven log-loss budget (immediate labels)
    DelayedSafetyEnvelope   SafeBayes-tempered safety wrapper for delayed/batched streams
    BinaryLossBudget        issue-time log-loss budget with arbitrary settlement order
"""

from .budget import BinaryLossBudget
from .evidence import SettledEvidenceMixer
from .core import (
    CachedLeafEmbedder,
    StaticResidualAdapter,
    binary_logloss,
    block_dm_pval,
    sigmoid,
)
from .mixture import BatchForecastTicket, DelayedSafetyEnvelope, FrozenAdaptiveMixture
from .multiscale import TKRClassifier
from .online import DEFAULT_EXPERTS, ResidualMemoryAdapter, exact_local_irls_step
from .universal import (
    UNIVERSAL_3SCALE_EXPERTS,
    UNIVERSAL_DEFAULT_EXPERTS,
    RepresentationAdapter,
    UniversalExpertSpec,
    auto_select_layer,
    diagnose_representation,
    exact_multiclass_irls_step,
)

# Names from before the rename (MNMK), kept so existing code keeps working.
OnlineMNMK = ResidualMemoryAdapter
MNMKernel = StaticResidualAdapter
TreeKernelNewton = StaticResidualAdapter

__all__ = [
    "SettledEvidenceMixer",
    "ResidualMemoryAdapter",
    "RepresentationAdapter",
    "UniversalExpertSpec",
    "UNIVERSAL_DEFAULT_EXPERTS",
    "UNIVERSAL_3SCALE_EXPERTS",
    "auto_select_layer",
    "diagnose_representation",
    "StaticResidualAdapter",
    "FrozenAdaptiveMixture",
    "DelayedSafetyEnvelope",
    "BinaryLossBudget",
    "BatchForecastTicket",
    "TKRClassifier",
    "CachedLeafEmbedder",
    "DEFAULT_EXPERTS",
    "binary_logloss",
    "block_dm_pval",
    "exact_local_irls_step",
    "exact_multiclass_irls_step",
    "sigmoid",
    # previous names
    "OnlineMNMK",
    "MNMKernel",
    "TreeKernelNewton",
]
__version__ = "0.6.0-dev"
