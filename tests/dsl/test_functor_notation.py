"""Notation inside module bodies is lexically scoped.

A module body sees the notations open where the module is declared, and an
``open notation`` inside a body is active for the rest of that body only.
A quotation in a functor body elaborates, at every application, to the
same term it elaborates to at the top of the file.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import invoke_entry

LAMBDA = """\
syntax Lambda
    sorts
        Term : object
        Name : data
    constructors
        Const : Name -> Term
        Lam : (x : Term).Term -> Term
        App : Term, Term -> Term

notation LambdaNotation for Lambda
    lam : "λ" x ". " M => Lam(x. M)
    app : M " " N [assoc=left] => App(M, N)
    const : n => Const(n)
    app > lam

signature Unit
    define tag() : Int !{}

module One : Unit
    export define tag() : Int !{} =
        return 1
"""


def _value(program, name: str) -> str:
    return repr(invoke_entry(program.qiec, name, ()).value)


def test_a_quotation_in_a_functor_body_sees_the_file_open_notation() -> None:
    program = loads(
        LAMBDA
        + """
open notation LambdaNotation

module Terms(U : Unit)
    export define twice() : Lambda.Term !{} =
        return [| λf. λx. f (f x) |]

module T = Terms(One)

define direct() : Lambda.Term !{} =
    return [| λf. λx. f (f x) |]

define through() : Lambda.Term !{} =
    T.twice()
"""
    )
    assert _value(program, "through") == _value(program, "direct")


def test_an_open_inside_a_body_ends_with_the_body() -> None:
    program = loads(
        LAMBDA
        + """
module Terms(U : Unit)
    open notation LambdaNotation
    export define identity() : Lambda.Term !{} =
        return [| λx. x |]

module T = Terms(One)

define through() : Lambda.Term !{} =
    T.identity()
"""
    )
    assert "Lam" in _value(program, "through")
    with pytest.raises(QiecDiagnosticError, match="no notation is active here"):
        loads(
            LAMBDA
            + """
module Terms(U : Unit)
    open notation LambdaNotation
    export define identity() : Lambda.Term !{} =
        return [| λx. x |]

define outside() : Lambda.Term !{} =
    return [| λx. x |]
"""
        )
