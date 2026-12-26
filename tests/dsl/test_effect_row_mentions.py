"""A refusal writes an effect row's instances and effects as source writes them.

A refusal keeps each row it mentions as a mention, so the reporter writes
a functor parameter's instance and effect (``W.world : W.World``) as the
source does, not under their generated names. The concrete form of each
refusal is the control: an instance of the root module reads bare.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.effects import EffectRow, RowEntry, RowVariable
from quivers.qiec.identifiers import EffectId, EffectInstanceId, RowVariableId
from quivers.qiec.phrases import mention_row, phrase
from quivers.qiec.types import EffectRef

_WORLDS = """\
signature Worlds
    effect World
        holds : Int -> Bool
    instance world : World

module Interfaces : Worlds
    export effect World
        holds : Int -> Bool
    export instance world : World

"""

_GENERIC_BODY = (
    _WORLDS
    + """\
module Discourse(W : Worlds)
    export define truth(n : Int) : Bool !{} =
        perform W.world.holds(n)

module D = Discourse(Interfaces)
"""
)

_CONCRETE_BODY = """\
effect World
    holds : Int -> Bool
instance world : World

define truth(n : Int) : Bool !{} =
    perform world.holds(n)
"""

_GENERIC_HANDLER = (
    _WORLDS
    + """\
module Discourse(W : Worlds)
    export effect Step
        advance : Real -> Real
    export handler h for Step : Real -> Real [coverage=total, forwards=none, implementation=authored]
        return x =>
            return x
        advance(v : Real) resumes 1 =>
            let b <- perform W.world.holds(1)
            resume(v)

module D = Discourse(Interfaces)
"""
)


def _refusal(source: str) -> QiecDiagnosticError:
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source)
    return caught.value


def test_a_functor_parameter_s_row_is_written_as_source_writes_it() -> None:
    error = _refusal(_GENERIC_BODY)
    assert error.code == "qiec-row"
    assert error.message == (
        "computation body has effect row !{W.world : W.World}, not declared row !{}"
    )


def test_a_root_instance_s_row_reads_bare() -> None:
    """Control: the same refusal over the root module's instance."""
    error = _refusal(_CONCRETE_BODY)
    assert error.code == "qiec-row"
    assert error.message == (
        "computation body has effect row !{world : World}, not declared row !{}"
    )


def test_a_handler_clause_s_row_is_written_as_source_writes_it() -> None:
    error = _refusal(_GENERIC_HANDLER)
    assert error.code == "qiec-handler-body"
    assert "performs !{W.world : W.World}, and the handler introduces !{}" in (
        error.message
    )


def test_a_row_mention_spells_instances_and_effects_but_not_its_tail() -> None:
    world = EffectInstanceId(digest="a" * 64)
    other = EffectInstanceId(digest="b" * 64)
    unnamed = EffectInstanceId(digest="c" * 64)
    row = EffectRow(
        entries=(
            RowEntry(
                instance=world,
                effect=EffectRef(id=EffectId(digest="e" * 64), name="m#W:World"),
            ),
        ),
        tail=RowVariable(
            name="rho",
            identity=RowVariableId(digest="d" * 64),
            lacks=(world, other, unnamed),
        ),
    )
    names = {world: "m#W:world", other: "m#W:other"}
    mention = mention_row(row, names)
    assert mention.render(lambda stored: stored.upper()) == (
        "!{M#W:WORLD : M#W:WORLD | rho \\ M#W:WORLD, M#W:OTHER, instance:cccccccc}"
    )
    assert phrase("row ", mention).names == (
        "m#W:world",
        "m#W:World",
        "m#W:world",
        "m#W:other",
    )
