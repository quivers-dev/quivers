"""A program step binds a value of a declared family.

``let c <- side(a)``, where ``side`` returns a value of a declared family,
inlines to a let whose value is a constructor, and ``let c = Coin.Heads``
or ``let h = Holder.Full(a + 1.0)`` writes one directly; such a let is
lowered from its checked form. The compiled runtime holds the value as the
checked machine does, its fields computed as the model body's
values, so the module loads through every entry point and runs to the
values the program returns; a later step may read the value, a program
drawing from this one inlines it, and returning it from a host run is
refused by its type. A checked value that stays in a transpiled body reads
the program's names through its free locals, so every let-expression walk
sees those reads.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.cli.check import check_file
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import load, loads
from quivers.dsl.ast_nodes import LetExprBinOp, LetExprCall, LetExprLiteral, LetExprVar
from quivers.dsl.let_expr_traversal import (
    free_let_names,
    let_expr_children,
    map_let_expr,
    substitute_let_expr,
    walk_let_expr,
)
from quivers.inference.trace import trace
from quivers.qiec.kinds import NAT
from quivers.qiec.types import REAL, IndexLiteral
from quivers.testing import run_module
from quivers.transpile.ir import IRQiecValueExpr, LetAffineSource, LetExprAffineMap
from quivers.transpile.qiec_ir import (
    IRQiecComprehension,
    IRQiecIndexFold,
    IRQiecLetBinding,
    IRQiecLetValue,
    IRQiecLocal,
    IRQiecStatic,
    IRQiecTupleValue,
    IRQiecValue,
    IRQiecVar,
    _convert,
)

HEAD = """\
object Row : FinSet 3
object Out : Real 1

family Coin : Type
    constructor Heads : Coin
    constructor Tails : Coin

family Holder : Type
    constructor Full : Real -> Holder

family Wrapped : Type
    constructor Of : Coin -> Wrapped

object Coins : Coin

define side(x : Real) : Coin !{} =
    return Coin.Heads

define hold(x : Real) : Holder !{} =
    return Holder.Full(x + 1.0)

define wrap(c : Coin) : Wrapped !{} =
    return Wrapped.Of(c)

define pair(x : Real) : Real * Real !{} =
    return (x, x)

"""

REALS = {"a": torch.tensor(1.5), "b": torch.tensor(-2.0)}

#: Each body binds a value of a declared family in a step of ``out``,
#: from a call or written directly, and ``out`` returns ``a + b``, so every
#: form runs to ``-0.5``.
BODIES = {
    "nullary": "    let c <- side(a)\n",
    "field": "    let h <- hold(a)\n",
    "read-later": "    let c <- side(a)\n    let w <- wrap(c)\n",
    "alias": "    let c <- side(a)\n    let d = c\n",
    "tuple": "    let t <- pair(a)\n",
    "written-nullary": "    let c = Coin.Heads\n",
    "written-field": "    let h = Holder.Full(a + 1.0)\n",
    "written-nested": "    let w = Wrapped.Of(Coin.Tails)\n",
    "written-read-later": "    let c = Coin.Heads\n    let w <- wrap(c)\n",
    "written-in-tuple": "    let t = (Coin.Heads, a)\n",
}


def _source(body: str) -> str:
    return (
        HEAD
        + "program out(a : Real, b : Real) : Row -> Out\n"
        + body
        + "    let s = a + b\n    return s\n\n"
        + "define drawn(a : Real, b : Real) : Real !{} =\n"
        + "    let x <- out(a, b)\n    return x\n\n"
        + 'test "the checked machine runs the program" =\n'
        + "    expect drawn(1.5, -2.0) == -0.5 within 1e-12\n\n"
        + "define applied = out(a, b)\nexport applied\n"
    )


def _host_output(source: str) -> torch.Tensor:
    morphism = loads(source).morphism
    assert isinstance(morphism, MonadicProgram)
    output = trace(morphism, torch.zeros(1, 1), observations=REALS).output
    assert isinstance(output, torch.Tensor)
    return output


@pytest.mark.parametrize("form", sorted(BODIES))
def test_every_entry_point_accepts_the_step(form: str, tmp_path: Path) -> None:
    source = _source(BODIES[form])
    path = tmp_path / "bound.qvr"
    path.write_text(source, encoding="utf-8")
    report = run_module(path)
    assert not report.error, report.error
    assert [result.status for result in report.results] == ["passed"], [
        result.message for result in report.results
    ]
    assert [d for d in check_file(path) if d.severity == "error"] == []
    load(path)
    loads(source)


@pytest.mark.parametrize("form", sorted(BODIES))
def test_a_host_run_returns_the_programs_value(form: str) -> None:
    torch.testing.assert_close(
        _host_output(_source(BODIES[form])).flatten(),
        torch.tensor([-0.5]),
    )


@pytest.mark.parametrize(
    "step", ["    let h <- hold(a)\n", "    let h = Holder.Full(a + 1.0)\n"]
)
def test_a_drawing_program_inlines_the_step(step: str) -> None:
    source = (
        HEAD
        + "program out(a : Real, b : Real) : Row -> Out\n"
        + step
        + "    let s = a + b\n    return s\n\n"
        + "program outer(a : Real, b : Real) : Row -> Out\n"
        + "    let d = a * 2.0\n    let t <- program out(d, b)\n    return t\n\n"
        + "define applied = outer(a, b)\nexport applied\n"
    )
    torch.testing.assert_close(_host_output(source).flatten(), torch.tensor([1.0]))


@pytest.mark.parametrize("step", ["    let c <- side(a)\n", "    let c = Coin.Heads\n"])
def test_returning_the_value_from_a_host_run_is_refused_by_its_type(
    step: str, tmp_path: Path
) -> None:
    source = (
        HEAD
        + "program out(a : Real, b : Real) : Row -> Coins\n"
        + step
        + "    return c\n\n"
        + "define applied = out(a, b)\nexport applied\n"
    )
    path = tmp_path / "returned.qvr"
    path.write_text(source, encoding="utf-8")
    assert [d for d in check_file(path) if d.severity == "error"] == []
    load(path)
    morphism = loads(source).morphism
    assert isinstance(morphism, MonadicProgram)
    with pytest.raises(
        TypeError,
        match=(
            r"^the program returns 'c' of type Coin, which a host run cannot "
            r"return: "
        ),
    ):
        trace(morphism, torch.zeros(1, 1), observations=REALS)


def _static(value: int | None = None) -> IRQiecStatic:
    converted = _convert(REAL if value is None else IndexLiteral(value=value, sort=NAT))
    assert isinstance(converted, IRQiecStatic)
    return converted


def _local(name: str) -> IRQiecLocal:
    return IRQiecLocal(name=name, type=_static())


def _var(name: str) -> IRQiecVar:
    return IRQiecVar(local=_local(name))


def _pair(*items: IRQiecValue) -> IRQiecTupleValue:
    return IRQiecTupleValue(items=items, result_type=_static())


def _checked(value: IRQiecValue) -> IRQiecValueExpr:
    return IRQiecValueExpr(value=value)


#: A value reading ``a`` and ``b`` around binders of its own: a let whose
#: second binding reads the first, a comprehension over ``i``, and a fold
#: over ``s`` and ``k`` whose initial state reads ``b``.
BOUND = _pair(
    IRQiecLetValue(
        bindings=(
            IRQiecLetBinding(binder=_local("x"), value=_var("a")),
            IRQiecLetBinding(binder=_local("y"), value=_var("x")),
        ),
        body=_pair(_var("y"), _var("a")),
        result_type=_static(),
    ),
    IRQiecComprehension(
        binder=_local("i"), extent=_static(3), body=_var("i"), result_type=_static()
    ),
    IRQiecIndexFold(
        state=_local("s"),
        index=_local("k"),
        extent=_static(3),
        initial=_var("b"),
        body=_pair(_var("s"), _var("k"), _var("a")),
        collect=False,
        result_type=_static(),
    ),
)


def test_a_checked_value_reads_its_free_locals() -> None:
    node = _checked(BOUND)
    assert let_expr_children(node) == (LetExprVar(name="a"), LetExprVar(name="b"))
    assert free_let_names(node) == ("a", "b")
    assert free_let_names(
        LetExprBinOp(op="+", left=node, right=LetExprVar(name="c"))
    ) == (
        "a",
        "b",
        "c",
    )
    assert [n.name for n in walk_let_expr(node) if isinstance(n, LetExprVar)] == [
        "a",
        "b",
    ]
    assert map_let_expr(node, lambda child: child) == node


def test_a_renaming_reaches_the_free_locals_only() -> None:
    renamed = substitute_let_expr(
        _checked(BOUND), {"a": LetExprVar(name="p"), "i": LetExprVar(name="q")}
    )
    assert isinstance(renamed, IRQiecValueExpr)
    assert free_let_names(renamed) == ("p", "b")
    comprehension = renamed.value
    assert isinstance(comprehension, IRQiecTupleValue)
    inner = comprehension.items[1]
    assert isinstance(inner, IRQiecComprehension)
    assert inner.binder.name == "i"


def test_a_renaming_onto_a_binder_renames_the_binder() -> None:
    value = _pair(
        _var("a"),
        IRQiecComprehension(
            binder=_local("p"),
            extent=_static(3),
            body=_pair(_var("p"), _var("a")),
            result_type=_static(),
        ),
    )
    renamed = substitute_let_expr(_checked(value), {"a": LetExprVar(name="p")})
    assert isinstance(renamed, IRQiecValueExpr)
    assert free_let_names(renamed) == ("p",)
    pair = renamed.value
    assert isinstance(pair, IRQiecTupleValue)
    comprehension = pair.items[1]
    assert isinstance(comprehension, IRQiecComprehension)
    assert comprehension.binder.name != "p"
    body = comprehension.body
    assert isinstance(body, IRQiecTupleValue)
    assert body.items == (
        IRQiecVar(local=comprehension.binder),
        IRQiecVar(local=_local("p")),
    )


def test_replacing_a_read_by_an_expression_is_refused() -> None:
    with pytest.raises(
        TypeError,
        match=r"^a checked value reads 'a' by name, so it can be renamed but not "
        r"replaced by a LetExprLiteral$",
    ):
        substitute_let_expr(_checked(BOUND), {"a": LetExprLiteral(value=1.0)})


def test_an_affine_map_is_walked_without_an_adapter() -> None:
    node = LetExprAffineMap(
        weight=LetExprVar(name="w"),
        bias=LetExprVar(name="c"),
        sources=(LetAffineSource(value=LetExprVar(name="x"), width=1),),
        row_offset=0,
        rows=1,
        transform="identity",
    )
    assert free_let_names(node) == ("w", "c", "x")
    renamed = substitute_let_expr(node, {"x": LetExprCall(func="f", args=())})
    assert isinstance(renamed, LetExprAffineMap)
    assert renamed.sources[0].value == LetExprCall(func="f", args=())
    assert map_let_expr(node, lambda child: child) == node
