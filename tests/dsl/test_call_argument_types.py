"""A computation call checks each argument against its parameter's type.

An argument is elaborated against the declared type of its parameter,
under the call's static arguments, so a literal takes its type from the
parameter: an integral literal is a ``Real`` where one is declared, a list
literal is a tensor over the parameter's finite axes, and ``D.None`` is
the option the parameter holds. An argument whose type differs is still
refused, naming the call and the argument.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.entries import invoke_entry

_DECLARATIONS = """import std.data as D

family Place : Type
    constructor Here : Place
    constructor There : Place

define half(x : Real) : Real !{} =
    return x / 2.0

define pick(t : Real[Place]) : Real !{} =
    return t[There]

define size(o : D.Option[Int]) : Int !{} =
    case o
        D.None =>
            return 0
        D.Some(v) =>
            return v

define first[n : Nat](t : Real[Fin n]) : Real !{} =
    return t[0]

"""


def _value(entry: str) -> object:
    module = loads(_DECLARATIONS + entry).qiec
    assert module is not None
    return invoke_entry(module, "f", ()).value


@pytest.mark.parametrize(
    ("body", "result", "expected"),
    [
        ("half(3)", "Real", 1.5),
        ("pick([1.0, 2.0])", "Real", 2.0),
        ("size(D.None)", "Int", 0),
        ("size(D.Some(4))", "Int", 4),
        ("first([5.0, 6.0, 7.0])", "Real", 5.0),
    ],
)
def test_an_argument_takes_its_parameters_type(body, result, expected):
    value = _value(f"export define f() : {result} !{{}} =\n    {body}\n")
    assert isinstance(value, torch.Tensor)
    assert value.item() == expected


@pytest.mark.parametrize(
    ("body", "refusal"),
    [
        (
            'half("a")',
            "call to 'half' argument 0: expected Real, got String, for its parameter 'x'",
        ),
        ("pick([1.0])", "list literal has 1 entries where Real[Place] is expected"),
        (
            "let t = [1.0, 2.0]\n    pick(t)",
            "call to 'pick' argument 0: expected Real[Place], got Real[Fin 2]",
        ),
    ],
)
def test_an_argument_of_another_type_is_refused(body, refusal):
    with pytest.raises(QiecDiagnosticError) as raised:
        _value(f"export define f() : Real !{{}} =\n    {body}\n")
    assert refusal in str(raised.value)
