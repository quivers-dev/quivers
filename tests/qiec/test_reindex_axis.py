"""``reindex_axis``: an axis moved between finite types of one size."""

from __future__ import annotations

import pytest
import torch

from quivers.qiec.canonical import tensor_type
from quivers.qiec.kernel_application import (
    eager_kernel,
    kernel_result_type,
    normalize_options,
)
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.kinds import NAT
from quivers.qiec.tensor_kernels import KernelTypeError
from quivers.qiec.terms import KernelOptionValue
from quivers.qiec.types import (
    BOOL,
    REAL,
    AbstractAxisExtent,
    AxisExtent,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    TypeExpr,
    add_indices,
    fin_type,
    multiply_indices,
    product_type,
    sum_type,
)

N = IndexVariable(name="n", sort=NAT)


def _literal(value: int) -> IndexLiteral:
    return IndexLiteral(value=value, sort=NAT)


def _result(operand: TypeExpr, **options: KernelOptionValue) -> TypeExpr:
    spec = TENSOR_KERNELS["reindex_axis"]
    return kernel_result_type(
        "reindex_axis", (operand,), normalize_options(spec, options)
    )


def _named(axis: TypeExpr, size: int) -> AxisExtent:
    return AxisExtent(value=size, sort=NAT, axis=axis)


PAIRS = _named(product_type(fin_type(_literal(3)), fin_type(_literal(2))), 6)


def test_a_product_axis_moves_to_its_positions_and_back() -> None:
    assert _result(tensor_type(REAL, (PAIRS,)), to=6) == tensor_type(
        REAL, (_literal(6),)
    )
    assert _result(tensor_type(REAL, (_literal(6),)), to=PAIRS) == tensor_type(
        REAL, (PAIRS,)
    )


def test_the_axis_option_selects_which_axis_moves() -> None:
    operand = tensor_type(REAL, (PAIRS, _literal(4)))
    # The core stores the axis counted from the innermost one.
    assert _result(operand, to=6, axis=-2) == tensor_type(
        REAL, (_literal(6), _literal(4))
    )


def test_a_sum_and_a_product_of_symbolic_sizes_compare_by_normal_form() -> None:
    first = AbstractAxisExtent(
        axis=sum_type(fin_type(N), fin_type(N)), size=add_indices(N, N)
    )
    second = AbstractAxisExtent(
        axis=product_type(BOOL, fin_type(N)), size=multiply_indices(_literal(2), N)
    )
    assert _result(tensor_type(REAL, (first,)), to=second) == tensor_type(
        REAL, (second,)
    )


@pytest.mark.parametrize(
    ("target", "size"),
    [(_literal(5), "5"), (add_indices(N, _literal(1)), "nat_add(n, 1)")],
)
def test_unequal_sizes_are_refused_naming_both(target: IndexTerm, size: str) -> None:
    with pytest.raises(KernelTypeError, match="of size 6") as raised:
        _result(tensor_type(REAL, (PAIRS,)), to=target)
    assert f"of size {size}" in str(raised.value)
    assert raised.value.code == "kernel:reindex_axis:size"


def test_an_axis_whose_size_waits_on_an_abstract_family_is_refused() -> None:
    abstract = AbstractAxisExtent(axis=product_type(BOOL, BOOL))
    with pytest.raises(KernelTypeError, match="fixed only once"):
        _result(tensor_type(REAL, (abstract,)), to=4)


def test_it_moves_no_entry() -> None:
    values = torch.arange(6, dtype=torch.float64)
    moved = eager_kernel("reindex_axis")(values, to=6)
    assert isinstance(moved, torch.Tensor)
    assert torch.equal(moved, values)
