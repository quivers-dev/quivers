"""A functor's result signature is part of the functor, checked where it is declared.

A functor ``module F(A : S) : R`` ascribes its body the signature ``R``. The
body is matched against ``R`` once, at the parameters' signatures, whether
or not the functor is ever applied, and a body that does not match is
refused at the ascription. Matching commutes with instantiation: a
realization of the parameters carries the generic match to each
application's, so every application of an accepted functor is accepted and
computes at the type the realization gives the generic one. The table below
pins that for a set of functor bodies and a set of arguments (a closed
type, another closed type, a sealed module, and an application).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import loads
from quivers.dsl.modules import ModuleError
from quivers.qiec import invoke_entry
from quivers.testing import run_module

AXIS = """\
signature Axis
    alphabet Component

signature Indexed
    alphabet Component
    define zero() : Real[Component] !{}

module Joined(A : Axis, B : Axis) : Indexed
    export family Component : Type = <left : A.Component, right : B.Component>
    export define zero() : Real[Component] !{} =
        return for k : Component. 0.0
"""

APPLIED = """
module Two : Axis
    export object Component : {a, b}

module Three : Axis
    export object Component : {x, y, z}

module Five = Joined(Two, Three)

define size() : Int !{} =
    let row <- Five.zero()
    return length(row)

test "the joined alphabet has five symbols" =
    expect size() == 5
"""

KIND_MISMATCH = (
    "module Joined does not match signature Indexed: 'Component' is a "
    "family, and the signature specifies a object"
)


def _check_errors(source: str, tmp_path: Path) -> list[tuple[str, str, int, int]]:
    """Run ``qvr check`` on a source written to a file.

    Parameters
    ----------
    source : str
        The module.
    tmp_path : Path
        The directory to write it in.

    Returns
    -------
    list[tuple[str, str, int, int]]
        Each error diagnostic's code, message, line and column.
    """
    path = tmp_path / "main.qvr"
    path.write_text(source)
    return [
        (
            diagnostic.code,
            diagnostic.message,
            diagnostic.line,
            diagnostic.col,
        )
        for diagnostic in check_file(path)
        if diagnostic.severity == "error"
    ]


def test_a_functor_whose_body_misses_its_ascription_is_refused_unapplied() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(AXIS)
    assert caught.value.code == "signature-mismatch"
    assert caught.value.diagnostic.message == KIND_MISMATCH
    assert (
        caught.value.diagnostic.location.line,
        caught.value.diagnostic.location.column,
    ) == (8, 36)


def test_qvr_check_refuses_the_unapplied_functor_at_its_ascription(
    tmp_path: Path,
) -> None:
    assert _check_errors(AXIS, tmp_path) == [
        ("signature-mismatch", KIND_MISMATCH, 8, 36)
    ]


def test_qvr_test_refuses_the_unapplied_functor(tmp_path: Path) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(AXIS + '\ntest "runs" =\n    expect 1 == 1\n')
    report = run_module(path, roots=(tmp_path,))
    assert report.error
    assert KIND_MISMATCH in report.error
    assert report.results == ()


def test_the_application_is_refused_at_the_functor_not_the_application() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(AXIS + APPLIED)
    assert caught.value.diagnostic.message == KIND_MISMATCH
    assert caught.value.diagnostic.location.line == 8


def test_a_functor_matching_its_ascription_loads_unapplied_and_applied() -> None:
    matching = AXIS.replace(
        "signature Indexed\n    alphabet Component",
        "signature Indexed\n    family Component : Type",
    )
    loads(matching)
    program = loads(matching + APPLIED)
    assert program.qiec is not None
    assert invoke_entry(program.qiec, "size", ()).value == 5


def test_a_sealed_functor_is_matched_at_its_parameters() -> None:
    sealed = AXIS.replace(
        "module Joined(A : Axis, B : Axis) : Indexed",
        "module Joined(A : Axis, B : Axis) :> Indexed",
    )
    with pytest.raises(ModuleError) as caught:
        loads(sealed)
    assert caught.value.diagnostic.message == KIND_MISMATCH


def test_a_module_may_be_sealed_where_its_body_is_declared() -> None:
    """A sealed body runs, and its abstract family stays abstract to clients."""
    source = """\
signature Counter
    family State : Type
    define start() : State !{}
    define read(state : State) : Int !{}

module Tally :> Counter
    export family State : Type = Int
    export define start() : State !{} =
        return 3
    export define read(state : State) : Int !{} =
        return state + 1

define seen() : Int !{} =
    let state <- Tally.start()
    Tally.read(state)

export seen
"""
    program = loads(source)
    assert program.qiec is not None
    assert invoke_entry(program.qiec, "seen", ()).value == 4
    with pytest.raises(ModuleError, match="module-abstraction"):
        loads(source.replace("Tally.read(state)", "return state"))


# -- the substitution property ------------------------------------------------

CARRIER = """\
signature Carrier
    family T : Type
    define make() : T !{}

signature Holder
    family Out : Type
    define get() : Out !{}

signature Fixed
    family Out : Type = Int
    define get() : Out !{}

signature Measured
    define get() : Real !{}

signature Letters
    alphabet Out
"""

ARGUMENTS = """
module IntCarrier : Carrier
    export family T : Type = Int
    export define make() : Int !{} =
        return 3

module BoolCarrier : Carrier
    export family T : Type = Bool
    export define make() : Bool !{} =
        return true

module SealedInt = IntCarrier :> Carrier

module Wrap(A : Carrier) : Carrier
    export family T : Type = A.T
    export define make() : T !{} =
        A.make()

module Wrapped = Wrap(IntCarrier)
"""

PASS_THROUGH = """\
    export family Out : Type = A.T
    export define get() : Out !{} =
        A.make()
"""

BODIES: dict[str, tuple[str, str, bool]] = {
    "abstract family": ("Holder", PASS_THROUGH, True),
    "family equal to a type the body leaves to its argument": (
        "Fixed",
        PASS_THROUGH,
        False,
    ),
    "computation at another type": (
        "Measured",
        "    export define get() : Int !{} =\n        return 1\n",
        False,
    ),
    "missing computation": ("Holder", "    export family Out : Type = A.T\n", False),
    "family where an alphabet is specified": ("Letters", PASS_THROUGH, False),
    "sharing with the parameter": (
        "Holder with family Out = A.T",
        PASS_THROUGH,
        True,
    ),
}
"""Each functor body: its result signature, its items, and whether it matches."""

INSTANCES = ("IntCarrier", "BoolCarrier", "SealedInt", "Wrapped")


def _functor(result: str, body: str) -> str:
    return CARRIER + f"\nmodule F(A : Carrier) : {result}\n" + body


@pytest.mark.parametrize("name", sorted(BODIES))
def test_a_generic_match_decides_every_application(name: str) -> None:
    result, body, matches = BODIES[name]
    functor = _functor(result, body)
    if not matches:
        with pytest.raises(ModuleError) as alone:
            loads(functor + ARGUMENTS)
        assert alone.value.code == "signature-mismatch"
        line = alone.value.diagnostic.location.line
        assert functor.splitlines()[line - 1].startswith("module F(A : Carrier) :")
        for instance in INSTANCES:
            with pytest.raises(ModuleError) as applied:
                loads(functor + ARGUMENTS + f"\nmodule M = F({instance})\n")
            assert applied.value.diagnostic.location.line == line
        return
    loads(functor + ARGUMENTS)
    for instance in INSTANCES:
        program = loads(
            functor
            + ARGUMENTS
            + f"\nmodule M = F({instance})\n\ndefine run() : {instance}.T !{{}} =\n"
            "    M.get()\n"
        )
        assert program.qiec is not None
        expected = True if instance == "BoolCarrier" else 3
        assert invoke_entry(program.qiec, "run", ()).value == expected
