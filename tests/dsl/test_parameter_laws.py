"""A module parameter carries exactly the laws of its own signature.

Generic code may pass a module parameter on, to a functor it applies or to
a computation it calls, where a signature with ``equations`` is required.
The parameter has no values to test a law on, so the law is settled in the
generic code: it holds by hypothesis when the parameter's own signature
states it (the same equation, read through the match, up to the names of
its variables and the direction it is written in), and the use is refused
at the generic code otherwise. A concrete module is still checked as a
model of the laws wherever it is matched, so an instance that breaks a law
is refused where it is passed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import check_signature_laws, loads
from quivers.dsl.modules import ModuleError, interpret_source
from quivers.qiec import invoke_entry
from quivers.testing import run_module

MODEL = """\
signature Model
    family T : Type
    define apply(x : T) : T !{}
    define unit() : T !{}
    equations
        fixed : apply(unit) = unit

module Twice(A : Model)
    export family T : Type = A.T
    export define unit() : T !{} =
        A.unit()
    export define apply(x : T) : T !{} =
        let y <- A.apply(x)
        A.apply(y)

module Four(A : PARAMETER)
    module Inner = Twice(A)
    export family T : Type = A.T
    export define unit() : T !{} =
        A.unit()
    export define apply(x : T) : T !{} =
        let y <- Inner.apply(x)
        Inner.apply(y)

module Inc : PARAMETER
    export family T : Type = Int
    export define unit() : Int !{} =
        return 0
    export define apply(x : Int) : Int !{} =
        return x * 2

module F = Four(Inc)

define four(x : Int) : Int !{} =
    F.apply(x)

test "four applications" =
    expect four(1) == 16
"""

BARE = """
signature Bare
    family T : Type
    define apply(x : T) : T !{}
    define unit() : T !{}
"""

POINTED = """\
signature Pointed
    family K : Type
    define unit() : K !{}
    define plus(x : K, y : K) : K !{}
    equations
        left_unit : plus(unit, x) = x

module Ints : Pointed
    export family K : Type = Int
    export define unit() : Int !{} =
        return 0
    export define plus(x : Int, y : Int) : Int !{} =
        return x + y

define twice(module A : Pointed, x : A.K) : A.K !{} =
    A.plus(x, x)

define outer(module A : CALLER, x : A.K) : A.K !{} =
    twice(A, x)

define run() : Int !{} =
    outer(Ints, 2)

test "a module parameter passed on" =
    expect outer(Ints, 2) == 4
"""


def _model(parameter: str) -> str:
    source = MODEL.replace("PARAMETER", parameter)
    return source if parameter == "Model" else BARE + source


def _pointed(caller: str, stated: str = "") -> str:
    return POINTED.replace("CALLER", caller) + (
        f"\nsignature Restated\n{stated}" if stated else ""
    )


RESTATED = """\
    family K : Type
    define unit() : K !{}
    define plus(x : K, y : K) : K !{}
    equations
"""


def _check_errors(source: str, tmp_path: Path) -> list[tuple[str, str, int]]:
    """Run ``qvr check`` on a source written to a file.

    Parameters
    ----------
    source : str
        The module.
    tmp_path : Path
        The directory to write it in.

    Returns
    -------
    list[tuple[str, str, int]]
        Each error diagnostic's code, message and line.
    """
    path = tmp_path / "main.qvr"
    path.write_text(source)
    return [
        (diagnostic.code, diagnostic.message, diagnostic.line)
        for diagnostic in check_file(path)
        if diagnostic.severity == "error"
    ]


def _run(source: str, tmp_path: Path) -> list[tuple[str, str]]:
    """Run ``qvr test`` on a source written to a file.

    Parameters
    ----------
    source : str
        The module.
    tmp_path : Path
        The directory to write it in.

    Returns
    -------
    list[tuple[str, str]]
        Each test's name and status; the run must load.
    """
    path = tmp_path / "main.qvr"
    path.write_text(source)
    report = run_module(path, roots=(tmp_path,))
    assert not report.error
    return [(result.name, result.status) for result in report.results]


# -- a functor body applying a functor over a signature with laws -------------


def test_a_functor_body_may_apply_a_functor_to_its_own_parameter() -> None:
    program = loads(_model("Model"))
    assert program.qiec is not None
    assert invoke_entry(program.qiec, "four", (1,)).value == 16


def test_qvr_check_and_qvr_test_accept_the_functor_body(tmp_path: Path) -> None:
    assert _check_errors(_model("Model"), tmp_path) == []
    assert _run(_model("Model"), tmp_path) == [("four applications", "passed")]


FOUR_REFUSED = (
    "module main.Four#A does not match signature main.Model of parameter A: it "
    "owes the law 'fixed' of main.Model, and main.Four#A is known by main.Bare "
    "alone, whose laws do not include it; a module known by its signature "
    "satisfies exactly the laws that signature states"
)


def test_a_parameter_whose_signature_lacks_the_law_is_refused_at_the_functor() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(_model("Bare"))
    assert caught.value.code == "signature-mismatch"
    assert caught.value.diagnostic.message == FOUR_REFUSED
    source = _model("Bare")
    line = caught.value.diagnostic.location.line
    assert source.splitlines()[line - 1] == "    module Inner = Twice(A)"


def test_qvr_check_and_qvr_test_refuse_the_unentailed_law(tmp_path: Path) -> None:
    source = _model("Bare")
    line = source.splitlines().index("    module Inner = Twice(A)") + 1
    assert _check_errors(source, tmp_path) == [
        ("signature-mismatch", FOUR_REFUSED, line)
    ]
    path = tmp_path / "main.qvr"
    report = run_module(path, roots=(tmp_path,))
    assert report.results == ()
    assert report.error
    assert FOUR_REFUSED in report.error


def test_the_law_is_refused_at_the_functor_even_when_unapplied() -> None:
    source = _model("Bare")
    unapplied = source[: source.index("module F = Four(Inc)")]
    with pytest.raises(ModuleError) as caught:
        loads(unapplied)
    assert caught.value.diagnostic.message == FOUR_REFUSED


def test_a_concrete_argument_is_still_checked_against_the_law() -> None:
    broken = _model("Model").replace(
        "export define unit() : Int !{} =\n        return 0",
        "export define unit() : Int !{} =\n        return 1",
    )
    with pytest.raises(ModuleError) as caught:
        loads(broken)
    assert caught.value.code == "signature-mismatch"
    assert caught.value.diagnostic.message.startswith(
        "module main.Inc does not satisfy the laws of signature main.Model: law "
        "'fixed' fails"
    )


# -- a computation passing its module parameter on ----------------------------


def test_a_computation_may_pass_its_module_parameter_on(tmp_path: Path) -> None:
    program = loads(_pointed("Pointed"))
    assert program.qiec is not None
    assert invoke_entry(program.qiec, "run", ()).value == 4
    assert _check_errors(_pointed("Pointed"), tmp_path) == []
    assert _run(_pointed("Pointed"), tmp_path) == [
        ("a module parameter passed on", "passed")
    ]


def test_a_parameter_passed_through_two_levels_loads() -> None:
    source = _pointed("Pointed").replace(
        "define outer(module A : Pointed, x : A.K) : A.K !{} =\n    twice(A, x)",
        "define middle(module A : Pointed, x : A.K) : A.K !{} =\n    twice(A, x)\n\n"
        "define outer(module A : Pointed, x : A.K) : A.K !{} =\n    middle(A, x)",
    )
    program = loads(source)
    assert program.qiec is not None
    assert invoke_entry(program.qiec, "run", ()).value == 4


@pytest.mark.parametrize(
    ("owed", "law"),
    [
        ("left_unit : plus(unit, x) = x", "renamed : plus(unit, y) = y"),
        ("left_unit : plus(unit, x) = x", "oriented : plus(unit, x) ~> x"),
        (
            "left_unit : plus(unit, unit) = unit",
            "flipped : unit = plus(unit, unit)",
        ),
    ],
)
def test_the_same_law_stated_another_way_is_carried(owed: str, law: str) -> None:
    source = _pointed("Restated", RESTATED + f"        {law}\n").replace(
        "left_unit : plus(unit, x) = x", owed
    )
    program = loads(source)
    assert program.qiec is not None


@pytest.mark.parametrize(
    "law",
    [
        "        right_unit : plus(x, unit) = x\n",
        "        idempotent : plus(x, x) = x\n",
    ],
)
def test_another_law_does_not_carry_the_one_owed(law: str) -> None:
    with pytest.raises(ModuleError) as caught:
        loads(_pointed("Restated", RESTATED + law))
    assert caught.value.code == "signature-mismatch"
    assert caught.value.diagnostic.message == (
        "module main.outer#A does not match signature main.Pointed of parameter "
        "A: it owes the law 'left_unit' of main.Pointed, and main.outer#A is "
        "known by main.Restated alone, whose laws do not include it; a module "
        "known by its signature satisfies exactly the laws that signature states"
    )


def test_a_concrete_caller_argument_breaking_the_law_is_refused() -> None:
    broken = _pointed("Pointed").replace(
        "export define unit() : Int !{} =\n        return 0",
        "export define unit() : Int !{} =\n        return 1",
    )
    with pytest.raises(ModuleError) as caught:
        loads(broken)
    assert caught.value.diagnostic.message.startswith(
        "module main.Ints does not satisfy the laws of signature main.Pointed: law "
        "'left_unit' fails"
    )


def test_a_functor_ascribed_a_signature_with_laws_owes_them_at_each_application() -> (
    None
):
    source = _model("Model").replace(
        "module Twice(A : Model)\n", "module Twice(A : Model) : Model\n"
    )
    program = loads(source)
    assert program.qiec is not None
    reports = check_signature_laws(interpret_source(source), program.qiec)
    assert sorted({(report.instance, report.law) for report in reports}) == [
        ("main.Inc", "fixed"),
        ("main.Twice(main.Inc)", "fixed"),
    ]
