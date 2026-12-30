"""What a load derives once, however many programs or requests read it."""

from __future__ import annotations

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.compiler import _call_lowering
from quivers.dsl.ast_nodes import Statement
from quivers.dsl.meta.phase import _Families, _MetaPhase
from quivers.qiec import erasure
from quivers.qiec.discharge import DischargedModule
from quivers.qiec.elimination import Elimination
from quivers.qiec.module import QiecModule
from quivers.qiec.types import TypeExpr
from quivers.qiec.substitution import StaticSubstitution, substitute_type

_PROGRAMS = """object Row : FinSet 1
object Real1 : Real 1

define doubled(x : Real) : Real !{} =
    return x + x

program first : Row -> Real1
    let mean <- sample Normal(loc=0.0, scale=1.0)
    let twice <- doubled(mean)
    observe y <- Normal(loc=twice, scale=1.0)
    return y

program second : Row -> Real1
    let mean <- sample Normal(loc=1.0, scale=1.0)
    let twice <- doubled(mean)
    observe z <- Normal(loc=twice, scale=2.0)
    return z

export first
"""


_INTERPRETER = """family Expr[A : Type, B : Type] : Type
    constructor Atom : (A -> B !{}) -> Expr[A, B]
    constructor Compose[M : Type] : Expr[A, M], Expr[M, B] -> Expr[A, B]

define run[A : Type, B : Type](term : Expr[A, B], x : A) : B !{} =
    case term
        Atom(f) =>
            f(x)
        Compose[M](left, right) =>
            let y <- run[A, M](left, x)
            run[M, B](right, y)

define interpreted(x : Real) : Real !{} =
    let term : Expr[Real, Real] = Atom(doubled)
    run[Real, Real](Compose(term, term), x)

"""
"""Definitions without a first-order form, one of which reaches `doubled`."""

_REFUSED = """program third : Row -> Real1
    let mean <- sample Normal(loc=0.0, scale=1.0)
    let twice <- interpreted(mean)
    observe y <- Normal(loc=twice, scale=1.0)
    return y

"""
"""A program that reaches them, and so has no form either."""


def _derived(
    monkeypatch: pytest.MonkeyPatch, source: str
) -> tuple[list[QiecModule], list[QiecModule]]:
    """The modules a load translates for its programs, and those it discharges."""
    translated: list[QiecModule] = []
    discharged: list[QiecModule] = []
    discharge = _call_lowering.discharge_first_order
    translate = _call_lowering.first_order_module
    eliminate = _call_lowering.eliminate

    def read(module: QiecModule) -> None:
        if not any(module is found for found in translated):
            translated.append(module)

    def translating(module: QiecModule, *, elements: bool = True) -> QiecModule:
        read(module)
        return translate(module, elements=elements)

    def eliminating(module: QiecModule, *, elements: bool = True) -> Elimination:
        read(module)
        return eliminate(module, elements=elements)

    def discharging(module: QiecModule) -> DischargedModule:
        discharged.append(module)
        return discharge(module)

    monkeypatch.setattr(_call_lowering, "first_order_module", translating)
    monkeypatch.setattr(_call_lowering, "eliminate", eliminating)
    monkeypatch.setattr(_call_lowering, "discharge_first_order", discharging)
    Compiler(parse(source)).compile()
    return translated, discharged


@pytest.mark.parametrize("unreached", ["", _INTERPRETER])
def test_the_programs_of_a_module_share_its_first_order_forms(
    monkeypatch: pytest.MonkeyPatch, unreached: str
) -> None:
    """Both programs call `doubled`, which is translated and discharged once.

    A definition that no program reaches adds no work, even one that has no
    first-order form.
    """
    source = _PROGRAMS.replace("export first", unreached + "export first")
    translated, discharged = _derived(monkeypatch, source)
    assert len(translated) == 1
    assert len(discharged) == 1


def test_a_program_without_a_form_divides_no_shared_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two programs that have a form still share the discharge of `doubled`."""
    source = _PROGRAMS.replace("export first", _INTERPRETER + _REFUSED + "export first")
    _, discharged = _derived(monkeypatch, source)
    names = [item.name for module in discharged for item in module.computations]
    assert sorted(names) == ["doubled", "first", "second"]


def test_a_meta_run_declares_its_families_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[_MetaPhase] = []
    original = _MetaPhase._requested_families

    def counted(self: _MetaPhase, spliced: tuple[Statement, ...]) -> _Families:
        requested.append(self)
        return original(self, spliced)

    monkeypatch.setattr(_MetaPhase, "_requested_families", counted)
    Compiler(
        parse(
            "family Fresh : Type deriving (Eq, Show)\n"
            "    constructor OnlyHere : Int -> Fresh\n"
        )
    ).qiec_module
    runs = {id(phase) for phase in requested}
    assert requested and len(requested) == len(runs)


_REPEATED = """family Box[A : Type] : Type
    constructor Boxed : A -> Box[A]
family Pair[A : Type, B : Type] : Type
    constructor Paired : Box[A], Box[B] -> Pair[A, B]

define one(p : Pair[Bool, Bool]) : Pair[Bool, Bool] !{} =
    return p

define two(p : Pair[Bool, Bool], q : Pair[Bool, Int]) : Pair[Bool, Bool] !{} =
    let r <- one(p)
    let s <- one(r)
    return s
"""


def test_the_layout_reads_each_distinct_instance_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The open fields of `Paired` meet two instances, stated at many places."""
    module = Compiler(parse(_REPEATED)).qiec_module
    assert module is not None
    substituted: list[tuple[TypeExpr, StaticSubstitution]] = []

    def counted(type_: TypeExpr, substitution: StaticSubstitution) -> TypeExpr:
        substituted.append((type_, substitution))
        return substitute_type(type_, substitution)

    monkeypatch.setattr(erasure, "substitute_type", counted)
    layout = erasure.module_layout(module)
    assert len(substituted) == len(set(substituted))
    # Box[A] and Box[B] at (Bool, Bool), (Bool, Int) and the declaration's
    # own variables, and nothing for `Box`, whose field applies no family.
    assert len({substitution for _, substitution in substituted}) <= 4
    assert layout.pinned
