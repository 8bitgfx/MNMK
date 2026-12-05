"""Compatibility alias: ``tree_kernel_newton`` is now ``residual_memory_adapter``.

``import tree_kernel_newton.online`` and the other submodules keep working.
"""

import sys as _sys

import residual_memory_adapter as _rma
from residual_memory_adapter import *  # noqa: F401,F403
from residual_memory_adapter import __all__, __version__  # noqa: F401
from residual_memory_adapter import core, mixture, multiscale, online

for _name in ("core", "mixture", "multiscale", "online"):
    _sys.modules[f"{__name__}.{_name}"] = getattr(_rma, _name)
