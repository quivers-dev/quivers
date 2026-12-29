"""Functors whose parameter is bounded by a deduction signature.

``Deduction extends S`` is a signature, so a functor over it is checked once
at its parameter and applied to each deduction that extends ``S``, as a
functor over a module signature is applied to a module. An argument is
matched by the rule that admits a deduction for a computation's module
parameter, and a refusal is located at the application. Outside an argument
a deduction is no module.
"""

from __future__ import annotations

import pytest

from quivers.dsl.modules import MappingLoader, ModuleError, interpret_source
from tests.dsl.deductions.test_deduction_bounds import _outcomes

CALCULI = """import std.semiring

object Domain : FinSet 1

export deduction signature S
    atoms a, b, c
    rule start : |- a
    rule next : a |- b

export deduction A[W = std.semiring.Boolean] : Domain -> Domain
    extends S

export deduction B[W = std.semiring.Boolean] : Domain -> Domain
    extends S
    rule more : b |- c

export deduction Count[W = std.semiring.Counting] : Domain -> Domain
    extends S

export deduction signature Other
    atoms a, b, c
    rule start : |- a

export deduction Unrelated[W = std.semiring.Boolean] : Domain -> Domain
    extends Other
"""

PROVES = """
module Proves(K : Deduction[W = std.semiring.Boolean] extends S)
    export family Goal : Type = K.Item

    export define proves(goal : K.Item) : Bool !{} =
        let r <- K.Certificate.search(K.weighted_nil, goal, 10, 100, K.SearchOrder.Earliest)
        case r
            K.WitnessResult.Proved(p) =>
                return true
            _ =>
                return false

    export define last() : Bool !{} =
        proves(K.c)
"""

ANSWER = """
signature Answer
    define last() : Bool !{}

module Flip(M : Answer)
    export define flipped() : Bool !{} =
        let value <- M.last()
        return not value
"""


def _refusal(text: str, modules: dict[str, str] | None = None) -> ModuleError:
    """The refusal of a program's module layer.

    Parameters
    ----------
    text : str
        The root module.
    modules : dict[str, str] | None
        The modules it imports.

    Returns
    -------
    ModuleError
        The refusal.
    """
    with pytest.raises(ModuleError) as raised:
        interpret_source(text, loader=MappingLoader(modules or {}))
    return raised.value


def test_one_functor_body_serves_every_extension() -> None:
    """Each application runs the argument's own rules. Mutation caught: an
    application reading the bound's rules, or another application's."""
    text = CALCULI + PROVES
    text += (
        "\nmodule PA = Proves(A)\nmodule PB = Proves((B))\n"
        '\ntest "each" =\n'
        "    expect PA.proves(A.b)\n    expect not PA.last()\n    expect PB.last()\n"
    )
    assert _outcomes(text, {}) == {"each": "passed"}


def test_an_application_is_an_ordinary_module() -> None:
    """It matches a signature, is passed to another functor, named or
    written in place, and is sealed. Mutation caught: an application over a
    deduction whose members do not realize."""
    text = CALCULI + PROVES + ANSWER
    text += (
        "\nmodule PA : Answer = Proves(A)\n"
        "module Opaque :> Answer = Proves(B)\n"
        "module FA = Flip(PA)\nmodule FB = Flip(Proves(B))\nmodule FO = Flip(Opaque)\n"
        '\ntest "modules" =\n'
        "    expect FA.flipped()\n    expect not FB.flipped()\n"
        "    expect Opaque.last()\n    expect not FO.flipped()\n"
    )
    assert _outcomes(text, {}) == {"modules": "passed"}


def test_a_functor_passes_its_deduction_on() -> None:
    """A parameter is an argument of a functor over a weaker bound, checked
    at the parameter and run at each deduction. Mutation caught: the inner
    application read at the parameter in the run-time program."""
    text = CALCULI + PROVES
    text += (
        "\nmodule Outer(K : Deduction[W = std.semiring.Boolean] extends S)\n"
        "    module Inner = Proves(K)\n\n"
        "    export define both() : Bool !{} =\n"
        "        let first <- Inner.proves(K.b)\n"
        "        let second <- Inner.last()\n"
        "        return first && second\n"
        "\nmodule OA = Outer(A)\nmodule OB = Outer(B)\n"
        '\ntest "nested" =\n    expect not OA.both()\n    expect OB.both()\n'
    )
    assert _outcomes(text, {}) == {"nested": "passed"}


def test_a_deduction_of_an_imported_module_is_an_argument() -> None:
    """A dotted name reaches it, for a functor declared here and one
    declared in a third module. Mutation caught: only a name the file
    declares admitted."""
    library = "import std.semiring\nimport calculi as C\n" + PROVES.replace(
        "extends S)", "extends C.S)"
    ).replace("\nmodule Proves", "\nexport module Proves")
    root = (
        "import std.semiring\nimport calculi as C\nimport library as L\n"
        + PROVES.replace("extends S)", "extends C.S)")
        + "\nmodule Here = Proves(C.B)\nmodule There = L.Proves(C.A)\n"
        '\ntest "imported" =\n'
        "    expect Here.last()\n    expect not There.last()\n"
        "    expect There.proves(C.A.b)\n"
    )
    modules = {"calculi": CALCULI, "library": library}
    assert _outcomes(root, modules) == {"imported": "passed"}


@pytest.mark.parametrize(
    ("declaration", "message"),
    [
        (
            "module X = Proves(Unrelated)",
            "deduction Unrelated does not extend deduction signature S",
        ),
        (
            "module X = Proves(Count)",
            "takes a deduction that runs in std.semiring.Boolean",
        ),
        ("module X = Proves(Plain)", "takes a deduction, and Plain is a module"),
        ("module X = Flip(A)", "it exports no computation 'last'"),
    ],
    ids=["another-signature", "another-semiring", "a-module", "a-deduction"],
)
def test_an_argument_outside_the_bound_is_refused_where_it_is_applied(
    declaration: str, message: str
) -> None:
    """The matcher's reason, located at the application. Mutation caught:
    an argument admitted without a match."""
    prefix = (
        CALCULI
        + PROVES
        + ANSWER
        + "\nmodule Plain\n    export define last() : Bool !{} =\n        return true\n\n"
    )
    error = _refusal(prefix + declaration + "\n")
    assert error.code == "signature-mismatch"
    assert message in str(error)
    location = error.diagnostic.location
    assert location.line == prefix.count("\n") + 1
    assert location.column == declaration.index("=") + 2


@pytest.mark.parametrize(
    "declaration",
    ["module Alias = A", "module Alias = (A)", "module Alias = A :> Answer"],
)
def test_a_deduction_is_no_module_outside_an_argument(declaration: str) -> None:
    """Mutation caught: a deduction admitted wherever a module is named."""
    prefix = CALCULI + ANSWER + "\n"
    error = _refusal(prefix + declaration + "\n")
    assert error.code == "module-application"
    assert "'A' is a deduction, not a module" in str(error)
    location = error.diagnostic.location
    assert location.line == prefix.count("\n") + 1
    assert location.column == declaration.rindex(
        "A" if "Answer" not in declaration else "A :>"
    )


def test_a_deduction_signature_is_no_argument() -> None:
    """A signature has no rules in force to run, so it is not applied to."""
    error = _refusal(CALCULI + PROVES + "\nmodule X = Proves(S)\n")
    assert error.code == "module-application"
    assert "'S' is a deduction_signature, not a module" in str(error)


def test_generic_code_is_checked_with_no_application() -> None:
    """The body is checked at its parameter, so a constructor the bound does
    not name is refused though no argument is given."""
    error = _refusal(CALCULI + PROVES.replace("K.c", "K.missing"))
    assert error.code == "name-unknown"
    assert "exports no 'missing'" in str(error)


def test_a_functor_requires_what_its_uses_fix() -> None:
    """An atom the signature leaves open takes the slots the functor's body
    gives it, and a deduction giving it others is refused where the functor
    is applied. Mutation caught: an application that owes no requirement."""
    text = """import std.semiring

object Domain : FinSet 1

deduction signature Open
    atoms a, wrap

deduction One[W = std.semiring.Boolean] : Domain -> Domain
    extends Open
    rule start : |- wrap(a)

deduction Two[W = std.semiring.Boolean] : Domain -> Domain
    extends Open
    rule start : |- wrap(a, a)

module Wraps(K : Deduction extends Open)
    export define wrapped(x : K.Item) : K.Item !{} =
        return K.wrap(x)

module W1 = Wraps(One)
"""
    outcome = '\ntest "one" =\n    expect W1.wrapped(One.a) == One.wrap(One.a)\n'
    assert _outcomes(text + outcome, {}) == {"one": "passed"}
    error = _refusal(text + "\nmodule W2 = Wraps(Two)\n")
    assert error.code == "signature-mismatch"
    assert "Two" in str(error) and "wrap" in str(error)
    assert error.diagnostic.location.line == text.count("\n") + 2
