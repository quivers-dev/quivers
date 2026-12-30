"""A refusal writes an effect row's instances and effects as source writes them.

A refusal keeps each row it mentions as a mention, so the reporter writes
a functor parameter's instance and effect (``W.world : W.World``) as the
source does, not under their generated names. The concrete form of each
refusal is the control: an instance of the root module reads bare.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.repl_session import ReplSession
from quivers.dsl import loads, parse
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.lsp.document import DocumentState
from quivers.lsp.server import _render_hover
from quivers.lsp.workspace import Workspace
from quivers.qiec.effects import EffectRow, RowEntry, RowVariable
from quivers.qiec.elimination import EliminationError, _closed_function_type
from quivers.qiec.goals import hole_goals
from quivers.qiec.holes import HoleError, refuse_holes
from quivers.qiec.identifiers import (
    EffectId,
    EffectInstanceId,
    RowVariableId,
    SourceOrigin,
)
from quivers.qiec.module import instance_names
from quivers.qiec.phrases import mention_entry, mention_row, mention_type, phrase
from quivers.qiec.types import (
    REAL,
    EffectRef,
    FunctionType,
    TypeVariable,
    render_static,
)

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
        "!{M#W:WORLD : M#W:WORLD | rho \\ M#W:WORLD, M#W:OTHER, _}"
    )
    assert phrase("row ", mention).names == (
        "m#W:world",
        "m#W:World",
        "m#W:world",
        "m#W:other",
    )


_WORLD = RowEntry(
    instance=EffectInstanceId(digest="a" * 64),
    effect=EffectRef(id=EffectId(digest="e" * 64), name="World"),
)
_ARROW = FunctionType(parameter=REAL, result=REAL, effects=EffectRow(entries=(_WORLD,)))


def test_an_instance_source_gives_no_name_is_written_as_its_interface() -> None:
    unnamed = phrase(
        mention_row(EffectRow(entries=(_WORLD,)), {}),
        " ",
        mention_type(_ARROW),
        " ",
        mention_entry(_WORLD),
        " ",
        mention_entry(_WORLD, interface=False),
    )
    assert unnamed.render() == "!{World} Real -> Real !{World} World World"
    named = unnamed.naming({_WORLD.instance: "world"})
    assert named.render() == (
        "!{world : World} Real -> Real !{world : World} world : World world"
    )
    assert phrase("so ", named).render() == "so " + named.render()


def test_a_stored_type_keeps_its_instances_identifiers() -> None:
    """The stored text tells apart two instances of one interface."""
    assert render_static(_ARROW) == f"Real -> Real !{{{_WORLD.instance}}}"


def test_the_row_of_an_arrow_names_an_instance_no_declaration_introduces() -> None:
    error = _refusal(
        "object Line : Real 1\n\n"
        "program draw : Line -> Line\n"
        "    let x <- sample Normal(loc=0.0, scale=1.0)\n    return x\n\n"
        "define twice(f : Real -> Real !{random}) : Real !{random} =\n"
        "    let x <- f(1.0)\n    return x\n\n"
        "define use() : Real !{random} =\n"
        "    let y <- twice(1.0)\n    return y\n"
    )
    assert "Real -> Real !{random : Random}" in error.message
    assert "qiec:" not in error.message


def test_the_row_of_an_arrow_names_a_functor_parameter_s_instance() -> None:
    error = _refusal(
        _WORLDS + "module Discourse(W : Worlds)\n"
        "    define ask(f : Int -> Bool !{W.world}) : Bool !{W.world} =\n"
        "        let b <- f(1)\n        return b\n"
        "    export define truth(n : Int) : Bool !{W.world} =\n"
        "        let b <- ask(n)\n        return b\n\n"
        "module D = Discourse(Interfaces)\n"
    )
    assert "Int -> Bool !{W.world : W.World}" in error.message


def test_a_hole_s_goal_names_the_instances_of_an_arrow() -> None:
    source = _CONCRETE_BODY.replace("!{} =", "!{world} =") + (
        "\ndefine ask(f : Int -> Bool !{world}) : Bool !{world} =\n"
        "    let b <- f(1)\n    return b\n\n"
        "define use() : Bool !{world} =\n"
        "    let b <- ask(?asker)\n    return b\n"
    )
    module = lower_qvr_to_qiec(parse(source), module_name="holes")
    (goal,) = hole_goals(module)
    assert goal.render() == "?asker : Int -> Bool !{world : World}"
    with pytest.raises(HoleError, match=r"!\{world : World\}"):
        refuse_holes(module, action="a run", names=instance_names(module))


def test_a_function_with_no_closed_type_is_refused_with_its_row_named() -> None:
    open_arrow = _ARROW.with_(parameter=TypeVariable(name="A"))
    with pytest.raises(EliminationError, match=r"A -> Real !\{world : World\}, which"):
        _closed_function_type(
            open_arrow,
            "applies a function",
            "use",
            SourceOrigin(
                module="m", structural_path=("use",), role="call", source_protocol="qvr"
            ),
            {_WORLD.instance: "world"},
        )


_LIBRARY = """\
export effect World
    holds : Int -> Bool
export instance world : World
"""


def _using(import_line: str, prefix: str) -> str:
    return (
        f"{import_line}\n\ndefine truth(n : Int) : Bool !{{{prefix}world}} =\n"
        f"    perform {prefix}world.holds(n)\n"
    )


@pytest.mark.parametrize(
    ("import_line", "prefix", "row"),
    [
        ("import worlds", "worlds.", "!{worlds.world : worlds.World}"),
        ("import worlds as L", "L.", "!{L.world : L.World}"),
        ("import worlds (world, World)", "", "!{world : World}"),
    ],
)
def test_the_inferred_row_is_shown_as_the_source_writes_it(
    tmp_path: Path, import_line: str, prefix: str, row: str
) -> None:
    source = _using(import_line, prefix)
    (tmp_path / "worlds.qvr").write_text(_LIBRARY, encoding="utf-8")
    file = tmp_path / "main.qvr"
    file.write_text(source, encoding="utf-8")

    session = ReplSession()
    loaded = session.load_file(file)
    assert loaded.ok, loaded.diagnostics
    assert f"inferred  : {row}\n" in session.effects("truth").body + "\n"

    workspace = Workspace(roots=(tmp_path,))
    doc = DocumentState(uri=file.as_uri(), workspace=workspace)
    workspace.open(file, source)
    doc.update(source=source, version=1)
    hover = _render_hover(doc, "truth")
    assert hover is not None
    assert f"**Inferred row**\n\n```qvr\n{row}\n```" in hover
