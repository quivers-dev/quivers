"""A ``where``-local definition shares its enclosing definition's row variables.

A local definition is specialized with the computation it is local to, so
``!{| rho}`` in its type names the enclosing signature's ``rho``. A fold
through a local adapter that applies the enclosing definition's effectful
function argument then checks, and runs to the hand-computed value on the
reference machine and on the compiled runtime. A local definition whose
row is not the enclosing one is still refused, and when the two rows end in
distinct variables of one name, the message prints them apart.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.effects import EffectRow, RowVariable, render_row, render_rows
from quivers.qiec.identifiers import RowVariableId

_STACK = """\
import std.data as D

object Token : FinSet 2
object Result : Real 1

define stack[P : Type, X : Type](step : P * X -> X !{| rho}, parameters : D.List[P], x : X) : X !{| rho} =
    D.fold_left[P, X](apply, x, parameters)
where
    define apply(state : X, p : P) : X !{| rho} =
        step(p, state)

define add(p : Int, x : Int) : Int !{} =
    return p + x

define total() : Real !{} =
    let n <- stack[Int, Int](add, D.Cons(2, D.Cons(3, D.Nil)), 1)
    return 1.0 * n

program counted : Token -> Result
    let n <- total()
    return n

export counted

test "fold through a local adapter" =
    expect stack[Int, Int](add, D.Cons(2, D.Cons(3, D.Nil)), 1) == 6
"""

# The local adapter performs the enclosing row, but its type allows none.
_CLOSED = _STACK.replace(
    "define apply(state : X, p : P) : X !{| rho} =",
    "define apply(state : X, p : P) : X !{} =",
)


def test_a_local_adapter_takes_the_enclosing_row_on_both_runtimes() -> None:
    program = loads(_STACK)
    reference = program.run("counted", seed=0).value
    assert isinstance(reference, torch.Tensor)
    assert float(reference) == 6.0
    compiled = program.rsample(torch.zeros(1, dtype=torch.long))
    assert float(compiled.reshape(())) == 6.0


def test_a_local_adapter_whose_row_allows_nothing_is_refused() -> None:
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(_CLOSED)
    message = str(raised.value)
    assert "[qiec-function] function 'apply' performs !{rho}" in message
    assert "which its type's row !{} does not allow" in message


def _row(name: str, *path: str) -> EffectRow:
    """A row with no entries ending in the variable ``name`` at ``path``.

    Parameters
    ----------
    name : str
        The variable's display name.
    *path : str
        The structural path its identity is derived from.

    Returns
    -------
    EffectRow
        The row ``!{name}``.
    """
    identity = RowVariableId.derive("rows", *path, name)
    return EffectRow(entries=(), tail=RowVariable(name=name, identity=identity))


def test_distinct_row_variables_of_one_name_are_printed_apart() -> None:
    enclosing = _row("rho", "computations", "stack", "effects")
    local = _row("rho", "computations", "stack", "apply", "effects")
    assert local.tail is not None and enclosing.tail is not None
    performed, allowed = render_rows((local, enclosing))
    assert render_row(local) == render_row(enclosing) == "!{rho}"
    assert performed != allowed
    assert performed == f"!{{rho@{local.tail.identity.digest[:8]}}}"
    assert allowed == f"!{{rho@{enclosing.tail.identity.digest[:8]}}}"


def test_one_row_variable_is_printed_by_its_name() -> None:
    row = _row("rho", "computations", "stack", "effects")
    assert render_rows((row, row)) == ("!{rho}", "!{rho}")
