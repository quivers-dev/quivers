"""Check constructors declared for facts arriving from outside a grammar."""

from __future__ import annotations

import pytest

from quivers.dsl import CompileError, loads, parse
from quivers.dsl.ast_nodes import DeductionDecl, DeductionSignatureDecl
from quivers.dsl.ast_nodes.deduction_parts import IntSlot
from quivers.dsl.emit import module_to_source
from quivers.qiec.program_runtime import deduction_item
from quivers.qiec.types import INT


SOURCE = """object Word : FinSet 2

deduction signature Core
    atoms at, answer
    constructor silence : Int * Int -> Item
    rule finish : at(0, P) |- answer(P)

deduction signature Left
    extends Core

deduction signature Right
    extends Core

deduction G : Word -> Word [start=answer]
    extends Left, Right
    constructor coordinate : Int -> Item
"""


def test_fact_only_constructors_survive_composition_and_chart_reification() -> None:
    source = parse(SOURCE)
    printed = parse(module_to_source(source))
    constructors = [
        (declaration.name, item.name, item.slots)
        for declaration in printed.statements
        if isinstance(declaration, DeductionDecl | DeductionSignatureDecl)
        for item in declaration.item_constructors
    ]
    assert constructors == [
        ("Core", "silence", (IntSlot(), IntSlot())),
        ("G", "coordinate", (IntSlot(),)),
    ]
    program = loads(SOURCE)
    module = program.qiec
    assert module is not None
    declarations = [item for item in module.constructors if item.name == "G.silence"]
    (silence,) = declarations
    assert tuple(field.type for field in silence.fields) == (INT, INT)
    silent = deduction_item(module, "G", "silence", 0, 2)
    item = program.chart_item("G", ("answer", ("silence", 0, 2)))
    assert item.fields == (silent,)


def test_constructors_of_distinct_origins_cannot_share_a_name() -> None:
    source = SOURCE.replace(
        "deduction signature Right\n    extends Core",
        "deduction signature Right\n    constructor silence : Int -> Item",
    )
    with pytest.raises(CompileError, match=r"item constructor 'silence'.*Core.*Right"):
        loads(source)
