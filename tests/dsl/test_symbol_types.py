"""Enumerated objects as finite types.

Where a module uses an enumerated object ``Sigma`` as a type, or names a
symbol ``Sigma.a``, the object is the closed family of its symbols in
declared order: ``Real[Sigma]`` has one entry per symbol, ``t[Sigma.a]``
selects one, ``case`` analyses one, and an object declared as another is
the same type. A module that never uses the object as a type declares no
family, so its checked module is unchanged.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.entries import invoke_entry

_OBJECTS = "object Sigma : {a, i, b}\nobject V : Sigma\n\n"


def _run(entry: str):
    module = loads(_OBJECTS + entry).qiec
    assert module is not None
    value = invoke_entry(module, "f", ()).value
    assert isinstance(value, torch.Tensor)
    return module, value.item()


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("    return t[Sigma.i]\n", 2.0),
        ("    return sum over x : Sigma. t[x]\n", 6.0),
        ("    return t[Sigma.b] - t[Sigma.a]\n", 2.0),
    ],
)
def test_a_tensor_over_an_object_has_one_entry_per_symbol(body, expected):
    module, value = _run(
        "export define f() : Real !{} =\n"
        "    let t : Real[Sigma] = [1.0, 2.0, 3.0]\n" + body
    )
    assert value == expected
    family = next(item for item in module.families if item.name == "Sigma")
    names = {item.id: item.name for item in module.constructors}
    assert [names[item] for item in family.constructors] == [
        "Sigma.a",
        "Sigma.i",
        "Sigma.b",
    ]


def test_an_object_declared_as_another_is_the_same_type():
    _, value = _run(
        "export define f() : Real !{} =\n"
        "    let t : Real[V] = [1.0, 2.0, 3.0]\n"
        "    return t[Sigma.b]\n"
    )
    assert value == 3.0


def test_a_symbol_is_analysed_by_case():
    _, value = _run(
        "define score(x : Sigma) : Real !{} =\n"
        "    case x\n"
        "        Sigma.a =>\n"
        "            return 1.0\n"
        "        Sigma.i =>\n"
        "            return 2.0\n"
        "        Sigma.b =>\n"
        "            return 3.0\n\n"
        "export define f() : Real !{} =\n"
        "    score(Sigma.i)\n"
    )
    assert value == 2.0


def test_an_object_used_only_as_an_alphabet_declares_no_family():
    module, _ = _run("export define f() : Real !{} =\n    return 1.0\n")
    assert not any(item.name == "Sigma" for item in module.families)


def test_a_tensor_over_an_object_is_not_a_positional_tensor():
    with pytest.raises(QiecDiagnosticError, match=r"Real\[Fin 3\]"):
        _run(
            "define pick(t : Real[Sigma]) : Real !{} =\n"
            "    return t[Sigma.a]\n\n"
            "export define f() : Real !{} =\n"
            "    let t = [1.0, 2.0, 3.0]\n"
            "    pick(t)\n"
        )


def test_an_object_with_a_repeated_symbol_is_not_a_type():
    with pytest.raises(
        QiecDiagnosticError, match="object 'Rep' repeats the symbol 'a'"
    ):
        loads(
            "object Rep : {a, b, a}\n\n"
            "export define f(t : Real[Rep]) : Real !{} =\n"
            "    return 1.0\n"
        )
