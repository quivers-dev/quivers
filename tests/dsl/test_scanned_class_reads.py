"""A class-valued name reads a table by position, on positional axes only.

A program's input at a finite object, a class-valued draw, and a
marginalized latent hold their elements as positions, ``Int`` values. A
cell run on its own reads a free table by such a name, and the table's
axes are positional, sized by the object the name ranges over. A scan
gives its cell the table at the type the scanning program binds it at,
whose axes are named by the object; the position selects none of them,
so the cell is refused at its drawing step with the cause and the form
that reads by position.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import load
from quivers.dsl.program_elaboration import _ProgramElaboration
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.canonical import tensor_type
from quivers.qiec.types import (
    BOOL,
    INT,
    NAT,
    REAL,
    AxisExtent,
    IndexLiteral,
    IndexTerm,
    TypeExpr,
    fin_type,
)

_CELL = """\
object State : {low, high}
object Input : {go}

export program cell(input, previous) : Input * State -> State
    let z : State <- sample Categorical(probs=transition[previous])
    return z
"""

_STATE_CELL = """\
object State : {low, high}

export program cell(previous) : State -> State
    let z : State <- sample Categorical(probs=transition[previous])
    return z
"""

_SCANNED = """\
object Tick : Real 1
object State : {low, high}
object Input : {go}

program cell(input, previous) : Input * State -> State
    let z : State <- sample Categorical(probs=transition[previous])
    return z

define chain = scan(cell, init=start)

export program law(start : Real[State], transition : Real[State, State]) : Input -> Tick
    let path <- apply chain [start, transition]
    let total = 0.0
    return total
"""

_MARGINALIZED = """\
object Tick : Real 1
object State : {low, high}
object Input : {go}

program cell(input, previous) : Input * State -> State
    marginalize z : State <- Categorical(probs=transition[previous])
        observe response <- Categorical(probs=emission[z])
    return z

define chain = scan(cell, init=start)

export program law(start : Real[State], transition : Real[State, State], emission : Real[State, Fin 2]) : Input -> Tick
    let path <- apply chain [start, transition, emission]
    let total = 0.0
    return total
"""


@pytest.mark.parametrize("source", [_CELL, _STATE_CELL], ids=["input", "state"])
def test_a_cell_run_on_its_own_reads_its_table_by_position(
    tmp_path: Path, source: str
) -> None:
    path = tmp_path / "cell.qvr"
    path.write_text(source)
    load(path)


@pytest.mark.parametrize(
    ("source", "column"),
    [(_SCANNED, 4), (_MARGINALIZED, 4)],
    ids=["draw", "marginalized"],
)
def test_a_scanned_cell_reading_a_named_table_by_position_is_refused_with_its_remedy(
    tmp_path: Path, source: str, column: int
) -> None:
    path = tmp_path / "chain.qvr"
    path.write_text(source)
    with pytest.raises(QiecDiagnosticError) as refused:
        load(path)
    message = str(refused.value)
    assert f"chain.qvr:6:{column}: [qiec-axis] " in message
    assert message.endswith(
        "'previous' holds its element as a position, an Int, which selects a "
        "positional axis only, and the axes of 'transition' left for it are named: "
        "'transition' is Real[State, State], as the program that scans this "
        "one binds it. A program reads 'transition' by position when "
        "'transition' is a datum of that program itself, written undeclared, "
        "so the axis 'previous' reads is positional, sized by the object "
        "'previous' ranges over: run this program on its own and give it "
        "'transition' as its data, rather than reading it through the program "
        "that scans it"
    )


_LET_READ = _SCANNED.replace(
    "    let z : State <- sample Categorical(probs=transition[previous])\n",
    "    let row = transition[previous]\n"
    "    let z : State <- sample Categorical(probs=row)\n",
)


def test_a_scanned_cell_reading_a_named_table_in_a_let_is_refused_at_the_let(
    tmp_path: Path,
) -> None:
    path = tmp_path / "chain.qvr"
    path.write_text(_LET_READ)
    with pytest.raises(QiecDiagnosticError) as refused:
        load(path)
    message = str(refused.value)
    assert "chain.qvr:6:4: [qiec-axis] 'previous' holds its element as a position" in (
        message
    )


class _Binding:
    """A name's binding as the scope holds it: only its type is read."""

    def __init__(self, type_: TypeExpr) -> None:
        self.type = type_


class _Scope:
    """A scope of named bindings."""

    def __init__(self, bindings: dict[str, TypeExpr]) -> None:
        self._bindings = {name: _Binding(type_) for name, type_ in bindings.items()}

    def lookup(self, name: str) -> _Binding | None:
        return self._bindings.get(name)


class _State:
    """A program's state: only the class-valued names are read."""

    def __init__(self, alphabets: set[str]) -> None:
        self.alphabets = dict.fromkeys(alphabets, "State")


class _ReadProbe:
    """The refusal of a position on named axes, over hand-built bindings.

    Every class-valued name the surface reaches the refusal with is an
    ``Int`` read on a table of named axes only, so the order of selection
    and the guards on the reader are checked over bindings built
    directly.
    """

    _position_reads_named_axis = _ProgramElaboration._position_reads_named_axis

    def __init__(self) -> None:
        self._pinned_types: dict[str, TypeExpr] = {}


_NAMED = AxisExtent(value=2, sort=NAT, axis=BOOL, label="Bool")
_POSITIONAL = IndexLiteral(value=2, sort=NAT)


@pytest.mark.parametrize(
    ("axes", "reader", "class_valued", "refused"),
    [
        ((_NAMED, _NAMED), INT, True, True),
        ((_NAMED, _POSITIONAL), INT, True, False),
        ((_NAMED, _NAMED), INT, False, False),
        ((_NAMED,), fin_type(IndexLiteral(value=2, sort=NAT)), True, False),
        ((_NAMED,), BOOL, True, False),
    ],
    ids=[
        "class-int-on-named",
        "class-int-takes-the-positional-axis",
        "plain-int-left-to-the-selection",
        "fin-left-to-the-selection",
        "element-selects-its-axis",
    ],
)
def test_the_refusal_follows_the_selection_order_and_holds_to_class_valued_ints(
    axes: tuple[IndexTerm, ...], reader: TypeExpr, class_valued: bool, refused: bool
) -> None:
    probe = _ReadProbe()
    scope = _Scope({"table": tensor_type(REAL, axes), "k": reader})
    state = _State({"k"} if class_valued else set())
    outcome = probe._position_reads_named_axis(  # type: ignore[arg-type]
        "table", ("k",), scope, state
    )
    assert (outcome is not None) is refused
