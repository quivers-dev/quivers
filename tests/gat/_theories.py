"""Small theories and finite models the theory-engine tests share."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import panproto

from quivers.gat import Carrier, FiniteModel, IntValue, OperationTable, TableEntry


def monoid(
    name: str = "Monoid", sort: str = "M", mul: str = "mul", e: str = "e"
) -> panproto.Theory:
    """The theory of monoids under the given names."""
    return (
        panproto.TheoryBuilder(name)
        .sort(sort)
        .op(mul, [sort, sort], sort, input_names=["a", "b"])
        .op(e, [], sort)
        .eq("associativity", f"{mul}({mul}(x, y), z)", f"{mul}(x, {mul}(y, z))")
        .eq("left_identity", f"{mul}({e}(), x)", "x")
        .eq("right_identity", f"{mul}(x, {e}())", "x")
        .build()
    )


def semiring(name: str = "Semiring") -> panproto.Theory:
    """The theory of commutative semirings over sort ``S``."""
    return (
        panproto.TheoryBuilder(name)
        .sort("S")
        .op("add", ["S", "S"], "S", input_names=["a", "b"])
        .op("mul", ["S", "S"], "S", input_names=["a", "b"])
        .op("zero", [], "S")
        .op("one", [], "S")
        .eq("add_associativity", "add(add(x, y), z)", "add(x, add(y, z))")
        .eq("add_commutativity", "add(x, y)", "add(y, x)")
        .eq("add_identity", "add(zero(), x)", "x")
        .eq("mul_associativity", "mul(mul(x, y), z)", "mul(x, mul(y, z))")
        .eq("mul_commutativity", "mul(x, y)", "mul(y, x)")
        .eq("mul_identity", "mul(one(), x)", "x")
        .eq("left_distributivity", "mul(x, add(y, z))", "add(mul(x, y), mul(x, z))")
        .eq("annihilation", "mul(zero(), x)", "zero()")
        .build()
    )


def finite_model(
    theory: str,
    sort: str,
    elements: Sequence[int],
    binary: dict[str, Callable[[int, int], int]],
    constants: dict[str, int],
) -> FiniteModel:
    """A finite one-sorted model over integers, from Python functions."""
    values = tuple(IntValue(value=v) for v in elements)
    tables = [
        OperationTable(
            op=op,
            entries=tuple(
                TableEntry(
                    args=(IntValue(value=a), IntValue(value=b)),
                    result=IntValue(value=function(a, b)),
                )
                for a in elements
                for b in elements
            ),
        )
        for op, function in sorted(binary.items())
    ]
    tables.extend(
        OperationTable(op=op, entries=(TableEntry(args=(), result=IntValue(value=v)),))
        for op, v in sorted(constants.items())
    )
    return FiniteModel(
        theory=theory,
        carriers=(Carrier(sort=sort, elements=values),),
        tables=tuple(tables),
    )
