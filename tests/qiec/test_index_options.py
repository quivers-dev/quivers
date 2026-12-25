"""A kernel's ``index`` option is an extent: an index term of sort ``Nat``.

Every kernel reads its ``index`` options through one check, so a term of
another sort, such as a variable or constructor of a declared index sort,
is refused with the kernel's option code wherever it is given, before any
rule computes with it.
"""

from __future__ import annotations

import pytest

from quivers.qiec import KernelRegistry, infer_value
from quivers.qiec.canonical import tensor_type
from quivers.qiec.checking import CheckContext, KernelError
from quivers.qiec.kernel_application import normalize_options
from quivers.qiec.kernels import TENSOR_KERNELS
from quivers.qiec.kinds import NAT, UserIndexSort
from quivers.qiec.tensor_kernels import KernelTypeError
from quivers.qiec.terms import KernelOption, Local, TensorKernel, Var
from quivers.qiec.types import (
    REAL,
    IndexLiteral,
    IndexTerm,
    IndexVariable,
    ShapeIndex,
)

SORT = UserIndexSort(name="S", constructors=("a",))
NOT_NAT: tuple[IndexTerm, ...] = (
    IndexVariable(name="k", sort=SORT),
    IndexLiteral(value="a", sort=SORT),
)


@pytest.mark.parametrize("term", NOT_NAT, ids=("variable", "constructor"))
def test_reindex_refuses_a_target_of_another_sort(term: IndexTerm) -> None:
    with pytest.raises(
        KernelTypeError, match="is an extent, a term of sort Nat"
    ) as caught:
        normalize_options(TENSOR_KERNELS["reindex_axis"], {"to": term})
    assert caught.value.code == "kernel:reindex_axis:option"


@pytest.mark.parametrize("term", NOT_NAT, ids=("variable", "constructor"))
def test_a_checked_reindex_of_another_sort_is_a_kernel_error(term: IndexTerm) -> None:
    operand = tensor_type(REAL, (IndexLiteral(value=6, sort=NAT),))
    x = Local(name="x", type=operand)
    application = TensorKernel(
        kernel="reindex_axis",
        arguments=(Var(local=x),),
        options=(
            KernelOption(name="axis", value=-1),
            KernelOption(name="to", value=term),
        ),
        result_type=operand,
    )
    with pytest.raises(KernelError, match="is an extent, a term of sort Nat"):
        infer_value(application, KernelRegistry(), CheckContext().extend(x))


@pytest.mark.parametrize("term", NOT_NAT, ids=("variable", "constructor"))
def test_every_kernel_refuses_an_extent_of_another_sort(term: IndexTerm) -> None:
    with pytest.raises(KernelTypeError) as caught:
        normalize_options(
            TENSOR_KERNELS["unflatten"],
            {"outer": term, "inner": IndexLiteral(value=2, sort=NAT)},
        )
    assert caught.value.code == "kernel:unflatten:option"
    with pytest.raises(KernelTypeError) as caught:
        normalize_options(TENSOR_KERNELS["segment_sum"], {"count": term})
    assert caught.value.code == "kernel:segment_sum:option"


def test_a_shape_is_not_an_extent() -> None:
    shape = ShapeIndex(dimensions=(IndexLiteral(value=2, sort=NAT),))
    with pytest.raises(KernelTypeError, match="is an extent") as caught:
        normalize_options(TENSOR_KERNELS["segment_sum"], {"count": shape})
    assert caught.value.code == "kernel:segment_sum:option"


def test_an_extent_of_sort_nat_is_accepted() -> None:
    n = IndexVariable(name="n", sort=NAT)
    options = normalize_options(TENSOR_KERNELS["unflatten"], {"outer": n, "inner": 2})
    assert dict((option.name, option.value) for option in options) == {
        "axis": -1,
        "inner": IndexLiteral(value=2, sort=NAT),
        "outer": n,
    }
