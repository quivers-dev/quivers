"""A symbol that is not an identifier is named by a quoted member.

``Sigma."tʃ"`` names the symbol ``tʃ`` of the enumerated object
``Sigma`` wherever ``Sigma.a`` names ``a``: as a value, an index, and a
``case`` pattern. ``Sigma."a"`` and ``Sigma.a`` are one name, the token
prints back as written, and a quoted member that is not a symbol of the
object is refused.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads, parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.entries import invoke_entry

_SOURCE = """object Sigma : {a, "tʃ", "x.y", "q\\"r"}
object V : Sigma

define score(x : Sigma) : Real !{} =
    case x
        Sigma.a =>
            return 1.0
        Sigma."tʃ" =>
            return 2.0
        Sigma."x.y" =>
            return 3.0
        Sigma."q\\"r" =>
            return 4.0

export define by_case() : Real !{} =
    let a <- score(Sigma."tʃ")
    let b <- score(V."x.y")
    let c <- score(Sigma."q\\"r")
    let d <- score(Sigma."a")
    return a * 1000.0 + b * 100.0 + c * 10.0 + d

export define by_index() : Real !{} =
    let t : Real[Sigma] = [1.0, 2.0, 3.0, 4.0]
    return t[Sigma."tʃ"] * 10.0 + t[Sigma."x.y"]
"""


def _value(module, entry: str) -> float:
    value = invoke_entry(module, entry, ()).value
    assert isinstance(value, torch.Tensor)
    return value.item()


def test_a_quoted_member_names_a_symbol_as_a_value_an_index_and_a_pattern():
    module = loads(_SOURCE).qiec
    assert module is not None
    assert _value(module, "by_case") == 2341.0
    assert _value(module, "by_index") == 23.0


def test_a_quoted_member_prints_back_as_written():
    syntax = parse(_SOURCE)
    emitted = module_to_source(syntax)
    assert 'Sigma."tʃ" =>' in emitted
    assert 'score(Sigma."q\\"r")' in emitted
    assert module_to_source(parse(emitted)) == emitted


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            '    return t[Sigma."z z"]\n',
            r'Sigma\."z z" names no symbol of object \'Sigma\', whose symbols are '
            r"\{a, tʃ\}",
        ),
        ("    return t[V.zz]\n", r"V\.zz names no symbol of object 'Sigma'"),
    ],
)
def test_a_quoted_member_outside_the_object_is_refused(body, message):
    source = (
        'object Sigma : {a, "tʃ"}\nobject V : Sigma\n\n'
        "export define f() : Real !{} =\n"
        "    let t : Real[Sigma] = [1.0, 2.0]\n" + body
    )
    with pytest.raises(QiecDiagnosticError, match=message):
        loads(source)
