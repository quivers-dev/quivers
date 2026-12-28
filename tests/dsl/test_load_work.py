"""What a load derives once, however many programs or requests read it."""

from __future__ import annotations

import pytest

from quivers.dsl import Compiler, parse
from quivers.dsl.compiler import _call_lowering
from quivers.dsl.ast_nodes import Statement
from quivers.dsl.meta.phase import _Families, _MetaPhase
from quivers.qiec import erasure
from quivers.qiec.discharge import DischargedModule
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


def test_the_programs_of_a_module_share_its_first_order_forms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    discharged: list[QiecModule] = []
    original = _call_lowering.discharge_first_order

    def counted(module: QiecModule) -> DischargedModule:
        discharged.append(module)
        return original(module)

    monkeypatch.setattr(_call_lowering, "discharge_first_order", counted)
    Compiler(parse(_PROGRAMS)).compile()
    assert len(discharged) == 1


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
