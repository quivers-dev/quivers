"""A tensor kernel's refusal carries the types its rule refuses.

A kernel rule that admits operands of some types only refuses an operand by
its type, and the checker reports the refusal with that type, so that the
reporter can tell a hidden family used as a concrete type from any other
refusal.
"""

from __future__ import annotations

import pytest

from quivers.qiec import KernelRegistry, infer_value
from quivers.qiec.canonical import tensor_type
from quivers.qiec.checking import CheckContext, KernelError
from quivers.qiec.kernel_application import kernel_result_type
from quivers.qiec.kinds import NAT
from quivers.qiec.tensor_kernels import KernelTypeError
from quivers.qiec.terms import Local, TensorKernel, Var
from quivers.qiec.types import BOOL, REAL, IndexLiteral

SQUARE = (IndexLiteral(value=2, sort=NAT), IndexLiteral(value=2, sort=NAT))
"""The axes of a two-by-two matrix."""


def test_a_kernel_rule_refuses_an_operand_by_its_type() -> None:
    with pytest.raises(KernelTypeError) as caught:
        kernel_result_type("det", (tensor_type(BOOL, SQUARE),), ())
    assert caught.value.code == "kernel:det:field"
    assert caught.value.operand == BOOL


def test_the_checker_reports_a_kernel_refusal_with_the_types_it_refuses() -> None:
    matrix = Local(name="m", type=tensor_type(BOOL, SQUARE))
    application = TensorKernel(
        kernel="det", arguments=(Var(local=matrix),), options=(), result_type=REAL
    )
    with pytest.raises(KernelError) as caught:
        infer_value(application, KernelRegistry(), CheckContext().extend(matrix))
    assert caught.value.code == "kernel:det:field"
    assert caught.value.operand == BOOL
    assert (caught.value.expected, caught.value.actual) == (None, None)
