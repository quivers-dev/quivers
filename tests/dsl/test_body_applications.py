"""Two applications of one functor inside a functor body, at one argument.

An applicative functor's application is one identity wherever it is
written, so two applications in a body at the body's parameter have equal
families. A generative functor's applications are distinct identities at
their binding sites, so their families are distinct and a value of one is
refused where the other's is expected. Both hold in the generic body and
at its instances.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

APPLICATIVE = """\
signature S
    family T : Type

signature Boxed
    family Box : Type
    define wrap(x : Int) : Box !{}

module Wrap(A : S) : Boxed
    export family Box : Type
        constructor Wrapped : Int -> Box
    export define wrap(x : Int) : Box !{} =
        return Wrapped(x)

module Use(A : S)
    module X = Wrap(A)
    module Y = Wrap(A)
    export define same(n : Int) : Y.Box !{} =
        X.wrap(n)

module Ints : S
    export family T : Type = Int

module Used = Use(Ints)

define main() : Int !{} =
    let b <- Used.same(3)
    return 1
"""

GENERATIVE = "instance store : Param\n\n" + APPLICATIVE.replace(
    "module Wrap(A : S) : Boxed\n",
    "module Wrap(A : S) : Boxed\n"
    "    export define weight() : Real !{store} =\n"
    '        perform store.get[Real]("w")\n',
)


def test_two_applicative_applications_in_a_body_share_their_families() -> None:
    assert loads(APPLICATIVE).run("main").value == 1


def test_two_generative_applications_in_a_body_have_distinct_families() -> None:
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(GENERATIVE)
    assert caught.value.code == "qiec-kind"
    assert caught.value.message == (
        "computation body returns main.Wrap(main.Use#A)#main.Use.X:Box, "
        "expected main.Wrap(main.Use#A)#main.Use.Y:Box"
    )
    # The refusal sits at the computation whose declared result it contradicts.
    assert GENERATIVE.splitlines()[caught.value.line - 1].strip() == (
        "export define same(n : Int) : Y.Box !{} ="
    )
