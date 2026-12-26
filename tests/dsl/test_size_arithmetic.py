"""Products of sizes and the reshapes between axes and their product.

A size is a polynomial in its Nat variables, so ``Fin nat_mul(n, m)`` and
``Fin nat_mul(m, n)`` are one axis. ``flatten`` merges two adjacent axes
into their product, positional sizes multiplying and named types forming
their product type, and ``unflatten`` splits a product axis back; each
undoes the other and neither moves an entry. A product that is not the
axis it claims is refused with a stable code.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import Compiler, loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.modeling import Model
from quivers.qiec import (
    QiecModule,
    dumps,
    loads as load_module,
    parse_static_arguments,
    run_named,
)
from quivers.qiec.index_arithmetic import infer_index_extents
from quivers.qiec.kinds import NAT
from quivers.qiec.numbers import host_value
from quivers.qiec.types import (
    IndexLiteral,
    IndexVariable,
    add_indices,
    divide_indices,
    multiply_indices,
    render_static,
)

_N = IndexVariable(name="n", sort=NAT)
_M = IndexVariable(name="m", sort=NAT)


def _nat(value: int) -> IndexLiteral:
    return IndexLiteral(value=value, sort=NAT)


def _module(source: str) -> QiecModule:
    compiler = Compiler(parse(source))
    compiler.compile()
    return compiler.qiec_module


def _run(
    module: QiecModule,
    name: str,
    arguments: tuple[object, ...],
    statics: tuple[str, ...] = (),
) -> object:
    static_arguments = (
        parse_static_arguments(module, name, statics) if statics else None
    )
    if static_arguments is None:
        return host_value(run_named(module, name, arguments).value)
    return host_value(
        run_named(module, name, arguments, static_arguments=static_arguments).value
    )


def test_size_products_are_polynomials() -> None:
    assert multiply_indices(_N, _M) == multiply_indices(_M, _N)
    padded = multiply_indices(add_indices(_N, _nat(1)), _M)
    assert render_static(padded) == "nat_add(m, nat_mul(m, n))"
    assert divide_indices(padded, _M) == add_indices(_N, _nat(1))
    assert divide_indices(padded, _N) is None
    assert divide_indices(_nat(12), _nat(5)) is None


def test_extents_are_solved_through_a_product_once_a_factor_is_known() -> None:
    product = multiply_indices(_N, _M)
    assert infer_index_extents([(product, 12), (_N, 3)]) == {"n": 3, "m": 4}
    assert infer_index_extents([(product, 12)]) == {}
    with pytest.raises(ValueError, match="no nonnegative integer solution"):
        infer_index_extents([(product, 13), (_N, 3)])


_COMMUTED = """\
define swap[n : Nat, m : Nat](x : Real[Fin nat_mul(n, m)]) : Real[Fin nat_mul(m, n)] !{} =
    return x
"""


def test_a_product_of_sizes_unifies_with_its_commuted_product() -> None:
    module = _module(_COMMUTED)
    assert load_module(dumps(module)) == module
    entries = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    assert _run(module, "swap", (entries,), ("n=2", "m=3")) == entries


def test_a_mismatched_product_of_sizes_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError, match="nat_mul") as caught:
        _module(_COMMUTED.replace("nat_mul(m, n)]", "nat_mul(m, m)]"))
    assert caught.value.code == "qiec-type"


_POSITIONAL = """\
define flat[n : Nat, m : Nat](x : Real[Fin n, Fin m]) : Real[Fin n * Fin m] !{} =
    return flatten(x)

define round[n : Nat, m : Nat](x : Real[Fin n, Fin m]) : Real[Fin n, Fin m] !{} =
    return unflatten(flatten(x))

define split[n : Nat, m : Nat](x : Real[Fin nat_mul(n, m)]) : Real[Fin n, Fin m] !{} =
    return unflatten(x, outer=n)

define again[n : Nat, m : Nat](x : Real[Fin nat_mul(n, m)]) : Real[Fin n * Fin m] !{} =
    return flatten(unflatten(x, inner=m))

define middle(x : Real[Fin 2, Fin 3, Fin 4]) : Real[Fin 2 * Fin 3, Fin 4] !{} =
    return flatten(x, axis=0)
"""

_TABLE = ((1.0, 2.0, 3.0), (4.0, 5.0, 6.0))


def test_flatten_is_row_major_and_unflatten_undoes_it() -> None:
    module = _module(_POSITIONAL)
    statics = ("n=2", "m=3")
    flat = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    assert _run(module, "flat", (_TABLE,), statics) == flat
    assert _run(module, "round", (_TABLE,), statics) == _TABLE
    assert _run(module, "split", (flat,), statics) == _TABLE
    assert _run(module, "again", (flat,), statics) == flat
    cube = tuple(
        tuple(tuple(float(12 * i + 4 * j + k) for k in range(4)) for j in range(3))
        for i in range(2)
    )
    expected = tuple(row for block in cube for row in block)
    assert _run(module, "middle", (cube,)) == expected


def test_a_split_is_written_as_a_size() -> None:
    """``inner`` takes a size of static binders, and ``outer`` is the quotient.

    Mutation caught: an option reader that accepts only a literal or a bare
    binder, so ``nat_mul(m, 2)`` is refused as not static.
    """
    module = _module(
        "define split[n : Nat, m : Nat](x : Real[Fin nat_mul(n, nat_mul(m, 2))]) : "
        "Real[Fin n, Fin nat_mul(m, 2)] !{} =\n"
        "    return unflatten(x, inner=nat_mul(m, 2))\n"
    )
    entries = tuple(float(entry) for entry in range(12))
    rows = (entries[0:4], entries[4:8], entries[8:12])
    assert _run(module, "split", (entries,), ("n=3", "m=2")) == rows


def test_a_split_written_as_a_number_divides_the_axis() -> None:
    """A literal factor is an extent, and the other factor its quotient.

    Mutation caught: a factor reader that passes the literal to the
    division as it is written, which fails on an ``int``.
    """
    module = _module(
        "define split(x : Real[Fin 6]) : Real[Fin 3, Fin 2] !{} =\n"
        "    return unflatten(x, inner=2)\n\n"
        "define other(x : Real[Fin 6]) : Real[Fin 2, Fin 3] !{} =\n"
        "    return unflatten(x, outer=2)\n"
    )
    entries = tuple(float(entry) for entry in range(6))
    assert _run(module, "split", (entries,)) == (
        entries[0:2],
        entries[2:4],
        entries[4:6],
    )
    assert _run(module, "other", (entries,)) == (entries[0:3], entries[3:6])


@pytest.mark.parametrize("factor", ["2.5", "true"])
def test_a_factor_that_is_no_extent_is_refused_naming_it(factor: str) -> None:
    source = (
        "define bad(x : Real[Fin 6]) : Real[Fin 3, Fin 2] !{} =\n"
        f"    return unflatten(x, inner={factor})\n"
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        _module(source)
    assert caught.value.code == "kernel:unflatten:option"
    assert {"2.5": "2.5", "true": "True"}[factor] in caught.value.message


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ("unflatten(x, outer=n, inner=n)", "kernel:unflatten:extent"),
        ("unflatten(x, inner=nat_add(m, 1))", "kernel:unflatten:extent"),
        ("unflatten(x)", "kernel:unflatten:option"),
        ("unflatten(x, inner=m, axis=1)", "kernel:unflatten:axis"),
    ],
)
def test_a_split_that_is_not_the_axis_is_refused(body: str, code: str) -> None:
    source = (
        "define bad[n : Nat, m : Nat](x : Real[Fin nat_mul(n, m)]) : "
        f"Real[Fin n, Fin m] !{{}} =\n    return {body}\n"
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        _module(source)
    assert caught.value.code == code


def test_flatten_merges_a_named_axis_and_a_positional_one_into_their_product() -> None:
    accepted = (
        "object A : {a1, a2}\n\n"
        "define good(x : Real[A, Fin 3]) : Real[A * Fin 3] !{} =\n"
        "    return flatten(x)\n"
    )
    _module(accepted)
    positional = accepted.replace("Real[A * Fin 3]", "Real[Fin 6]")
    with pytest.raises(QiecDiagnosticError) as caught:
        _module(positional)
    assert caught.value.code == "qiec-type"


_NAMED = """\
object A : {a1, a2}
object B : {b1, b2, b3}

define flat(x : Real[A, B]) : Real[A * B] !{} =
    return flatten(x)

define round(x : Real[A, B]) : Real[A, B] !{} =
    return unflatten(flatten(x))

define pick(x : Real[A, B]) : Real !{} =
    let y = flatten(x)
    return y[(A.a2, B.b1)]

define swapped(y : Real[B * A]) : Real[B, A] !{} =
    return unflatten(y)
"""


def test_named_axes_flatten_to_their_product_type_and_back() -> None:
    module = _module(_NAMED)
    assert _run(module, "flat", (_TABLE,)) == (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    assert _run(module, "round", (_TABLE,)) == _TABLE
    assert _run(module, "pick", (_TABLE,)) == 4.0
    # B * A lists (b1, a1), (b1, a2), ...; the split axes take its place,
    # B outermost, as the product is written.
    pairs = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    assert _run(module, "swapped", (pairs,)) == ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0))
    with pytest.raises(QiecDiagnosticError, match="write the transpose"):
        _module(
            _NAMED.replace(
                "swapped(y : Real[B * A]) : Real[B, A]",
                "swapped(y : Real[B * A]) : Real[A, B]",
            )
        )


def test_a_named_axis_takes_its_factors_from_its_type() -> None:
    source = _NAMED + (
        "\ndefine bad(y : Real[A * B]) : Real[A, B] !{} =\n"
        "    return unflatten(y, inner=3)\n"
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        _module(source)
    assert caught.value.code == "kernel:unflatten:option"


_PRODUCTS = """\
define contract[n : Nat, m : Nat](a : Real[Fin 2, Fin nat_mul(n, m)], b : Real[Fin nat_mul(m, n), Fin 2]) : Real[Fin 2, Fin 2] !{} =
    return matmul(a, b)

define kr[n : Nat, m : Nat](a : Real[Fin n, Fin m], b : Real[Fin m, Fin n]) : Real[Fin n * Fin m, Fin m * Fin n] !{} =
    return kron(a, b)
"""


def test_matmul_contracts_and_kron_forms_product_axes() -> None:
    module = _module(_PRODUCTS)
    statics = ("n=1", "m=2")
    a = ((1.0, 2.0), (3.0, 4.0))
    identity = ((1.0, 0.0), (0.0, 1.0))
    assert _run(module, "contract", (a, identity), statics) == a
    left = ((1.0, 2.0),)
    right = ((1.0,), (10.0,))
    expected = ((1.0, 2.0), (10.0, 20.0))
    assert _run(module, "kr", (left, right), statics) == expected


_PROGRAM = """\
object Row : FinSet 1
object A : {a1, a2}
object B : {b1, b2, b3}

object Values : Real 1

program main(x : Real[A, B]) : Row -> Values
    let y = flatten(x)
    let z = unflatten(y)
    let w = y[(A.a2, B.b3)] + z[A.a1, B.b2]
    return w

export main
"""


def test_the_compiled_runtime_flattens_and_splits_named_axes(tmp_path: Path) -> None:
    data = {
        "x": {
            "dims": ["A", "B"],
            "coords": {"A": ["A.a1", "A.a2"], "B": ["B.b1", "B.b2", "B.b3"]},
            "data": [list(row) for row in _TABLE],
        }
    }
    value = loads(_PROGRAM).run("main", data=data, seed=0).value
    assert isinstance(value, torch.Tensor)
    assert float(value) == 8.0

    # The bound program compiles steps from the source. The checker alone
    # knows that the product of size six has factors of sizes two and three.
    path = tmp_path / "product.qvr"
    path.write_text(_PROGRAM)
    bound = Model.from_file(path, entry="main").bind(data)
    assert isinstance(bound.program, MonadicProgram)
    x = bound.tensor_data()["x"]
    assert isinstance(x, torch.Tensor)
    given = {"x": x}
    drawn = bound.program.rsample(bound.input, observations=given)
    assert isinstance(drawn, torch.Tensor)
    assert drawn.item() == 8.0
    mapped = bound.program.rsample(bound.input, torch.Size([3]), observations=given)
    assert isinstance(mapped, torch.Tensor)
    torch.testing.assert_close(mapped, x.new_full((3,), 8.0))
    assert bound.program.log_joint(bound.input, given).item() == 0.0
