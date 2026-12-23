"""``reindex_axis``: an axis moved between finite types of one size."""

from __future__ import annotations

import pytest
import torch

from quivers.qiec.canonical import tensor_type
from quivers.qiec.identifiers import TypeId
from quivers.qiec.kernel_application import (
    checked_options,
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
    TypeApplication,
    TypeConstructorRef,
    TypeExpr,
    add_indices,
    fin_type,
    multiply_indices,
    product_type,
    size_atom,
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


WORDS = TypeApplication(
    constructor=TypeConstructorRef(id=TypeId.derive("tests", "W"), name="m.W")
)
SLOTS = TypeApplication(
    constructor=TypeConstructorRef(id=TypeId.derive("tests", "S"), name="m.S")
)


def _abstract(axis: TypeApplication, size: IndexTerm) -> AbstractAxisExtent:
    return AbstractAxisExtent(axis=axis, size=size)


def test_a_sum_of_abstract_families_moves_to_its_other_order() -> None:
    """``|W| + |S|`` and ``|S| + |W|`` are one size, so the relabelling checks."""
    words_slots = _abstract(
        sum_type(WORDS, SLOTS), add_indices(size_atom(WORDS), size_atom(SLOTS))
    )
    slots_words = _abstract(
        sum_type(SLOTS, WORDS), add_indices(size_atom(SLOTS), size_atom(WORDS))
    )
    assert _result(tensor_type(REAL, (words_slots,)), to=slots_words) == (
        tensor_type(REAL, (slots_words,))
    )


def test_an_abstract_family_and_a_number_are_refused_naming_both_sizes() -> None:
    words = _abstract(WORDS, size_atom(WORDS))
    with pytest.raises(KernelTypeError) as raised:
        _result(tensor_type(REAL, (words,)), to=4)
    assert raised.value.code == "kernel:reindex_axis:size"
    assert "of size |m.W|" in raised.value.message
    assert "of size 4" in raised.value.message
    assert raised.value.phrase is not None
    spelled = raised.value.phrase.render(lambda name: name.removeprefix("m."))
    assert "reindex_axis moves W, of size |W|, to Fin 4, of size 4" in spelled
    assert "m.W" not in spelled


def test_two_abstract_families_are_never_one_size() -> None:
    with pytest.raises(KernelTypeError, match="of size |m.S|"):
        _result(
            tensor_type(REAL, (_abstract(WORDS, size_atom(WORDS)),)),
            to=_abstract(SLOTS, size_atom(SLOTS)),
        )


def test_the_axis_is_stored_counted_from_the_innermost() -> None:
    """Mutation caught: the canonical options left as written."""
    options = checked_options(
        "reindex_axis", (tensor_type(REAL, (PAIRS, _literal(4))),), {"to": 6, "axis": 0}
    )
    assert dict((option.name, option.value) for option in options)["axis"] == -2


def test_it_moves_no_entry() -> None:
    values = torch.arange(6, dtype=torch.float64)
    moved = eager_kernel("reindex_axis")(values, to=6)
    assert isinstance(moved, torch.Tensor)
    assert torch.equal(moved, values)
