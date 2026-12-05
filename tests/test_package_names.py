"""Old import paths from before the rename resolve to the same objects."""

import mnmk
import residual_memory_adapter as rma
import tree_kernel_newton
from tree_kernel_newton.online import OnlineMNMK as OldOnline


def test_new_names():
    from residual_memory_adapter.core import StaticResidualAdapter
    from residual_memory_adapter.online import ResidualMemoryAdapter

    assert rma.ResidualMemoryAdapter is ResidualMemoryAdapter
    assert rma.StaticResidualAdapter is StaticResidualAdapter


def test_old_names_are_aliases():
    assert rma.OnlineMNMK is rma.ResidualMemoryAdapter
    assert rma.MNMKernel is rma.StaticResidualAdapter
    assert rma.TreeKernelNewton is rma.StaticResidualAdapter


def test_old_packages_still_import():
    for old in (mnmk, tree_kernel_newton):
        assert old.__version__ == rma.__version__
        for name in rma.__all__:
            assert getattr(old, name) is getattr(rma, name)
    assert OldOnline is rma.ResidualMemoryAdapter
