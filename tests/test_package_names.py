"""The renamed package and the old ``mnmk`` import expose the same objects."""

import mnmk
import residual_memory_adapter as rma
from tree_kernel_newton.core import TreeKernelNewton
from tree_kernel_newton.online import OnlineMNMK


def test_new_names_point_at_existing_classes():
    assert rma.ResidualMemoryAdapter is OnlineMNMK
    assert rma.StaticResidualAdapter is TreeKernelNewton


def test_old_import_path_still_works():
    assert mnmk.OnlineMNMK is rma.ResidualMemoryAdapter
    assert mnmk.MNMKernel is rma.StaticResidualAdapter
    assert mnmk.TKRClassifier is rma.TKRClassifier
    assert mnmk.__version__ == rma.__version__


def test_every_exported_name_resolves():
    for name in rma.__all__:
        assert getattr(rma, name) is getattr(mnmk, name)
