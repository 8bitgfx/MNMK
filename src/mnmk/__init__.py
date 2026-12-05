"""Compatibility alias: ``mnmk`` is now ``residual_memory_adapter``.

Existing code such as ``from mnmk import OnlineMNMK, MNMKernel`` keeps working.
New code should use ``from residual_memory_adapter import ResidualMemoryAdapter``.
"""

from residual_memory_adapter import *  # noqa: F401,F403
from residual_memory_adapter import __all__, __version__  # noqa: F401
