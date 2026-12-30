"""Every entry point accepts a module exactly when it is well formed.

`quivers.dsl.check_flat_program` is the one check: ``qvr test`` (the
runner), ``qvr check``, `quivers.dsl.load`, ``qvr lock`` and ``qvr build``
accept the same modules. Each source below is refused (or, for a control,
accepted) by every entry point with the same message, so dropping one of
the checks from one entry point fails a test here.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from quivers.cli import main
from quivers.cli.check import check_file
from quivers.dsl import CompileError, check_flat_program, load
from quivers.dsl.compiler._checked_verdicts import using_checked_verdicts
from quivers.dsl.modules import ModuleError, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.packages.workspace import Workspace
from quivers.testing.runner import ModuleReport, run_module

from tests.packages._support import write_package

THEORY = """theory Absorbing
    sorts V
    operations
        meet : V, V -> V
        join : V, V -> V
    equations
        meet_absorb : meet(x, join(x, y)) = x

define good_join(x : Bool, y : Bool) : Bool !{} =
    if x then
        return true
    else
        return y
"""

BROKEN_MODEL = (
    THEORY
    + """
define bad_meet(x : Bool, y : Bool) : Bool !{} =
    return false

model Broken of Absorbing
    V = Bool
    meet = bad_meet
    join = good_join

test "trivial" =
    expect good_join(true, false)
"""
)

LAWFUL_MODEL = (
    THEORY
    + """
define good_meet(x : Bool, y : Bool) : Bool !{} =
    return x && y

model Lattice of Absorbing
    V = Bool
    meet = good_meet
    join = good_join

test "trivial" =
    expect good_join(true, false)
"""
)

MODEL_REFUSAL = (
    "model 'Broken' of 'Absorbing' violates the law 'meet_absorb' at x = true, "
    "y = false: the left side is false and the right side is true"
)

THEORIES = """theory Looped
    sorts V
    operations
        step : V -> V
        twice : V -> V
    equations
        unfold : twice(x) = step(step(x))

theory Stacked
    sorts V
    operations
        step : V -> V
        stack : V -> V
    equations
        expand : stack(x) = step(step(step(x)))
"""

UNESTABLISHED_VIEW = (
    THEORIES
    + """
view tie : Looped -> Stacked
    V => V
    step => step
    twice => stack

define one() : Int !{} =
    return 1

test "trivial" =
    expect one() == 1
"""
)

VIEW_REFUSAL = "view 'tie' does not establish the equation 'unfold' of 'Looped'"

ASSUMED_VIEW = UNESTABLISHED_VIEW.replace(
    "    twice => stack\n", "    twice => stack\n    assume unfold\n"
)

SELECTION = """signature Shape
    family Rows : FinSet
    family Cols : FinSet

module Sums(S : Shape)
    export define col_sums(m : Real[S.Rows, S.Cols]) : Real[S.Cols] !{} =
        return for c : S.Cols. sum over r : S.Rows. m[c, r]
"""

SELECTION_REFUSAL = (
    "the index selects the axis S.Cols of this tensor's axes [S.Rows, S.Cols] "
    "after passing S.Rows"
)
"""The refusal's own text; its code, ``qiec-axis``, is a field of each report."""

ROWS = """signature Shape
    family Rows : FinSet
    family Cols : FinSet

module Sums(S : Shape)
    export define row_sums(m : Real[S.Rows, S.Cols]) : Real[S.Rows] !{} =
        return for r : S.Rows. sum over c : S.Cols. m[r, c]

module Square : Shape
    export family Rows : Type = Fin 2
    export family Cols : Type = Fin 2

module F = Sums(Square)

define run() : Real[Fin 2] !{} =
    F.row_sums([[1.0, 2.0], [3.0, 4.0]])

test "row sums of [[1, 2], [3, 4]] are [3, 7]" [numbers=float64] =
    expect run() == [3.0, 7.0] within 1e-12
"""

WEIGHTS = """import std.strings as S

signature Protocol
    alphabet Input
    alphabet Response
    relation answer [algebra=markov]
        input Input
        output Response
    relation task [algebra=markov]
        input Response
        output Input

module Run(P : Protocol)
    relation run = join(P.answer, P.task, 0, 1, keep_shared=true)

    export define probability(record : String, w : run.Weights) : Real !{} =
        let lim <- S.limits()
        run.weight(run.any0, run.tape1_split(record), run.tape2_split(record), w, lim)

module Attempts : Protocol
    export object Input : {offer, idle}
    export object Response : {failure, success, nothing}
    export relation answer [algebra=markov]
        input Input
        output Response
        state ready
        initial ready [weight=1.0]
        arc ready -> ready [labels=(offer, failure), weight=miss]
        arc ready -> ready [labels=(offer, success), weight=hit]
        arc ready -> ready [labels=(idle, nothing), weight=1.0]
        final ready [weight=1.0]
    export relation task [algebra=markov]
        input Response
        output Input
        state open, closed
        initial open [weight=1.0]
        arc open -> open [labels=(failure, offer), weight=1.0]
        arc open -> closed [labels=(success, offer), weight=1.0]
        arc closed -> closed [labels=(nothing, idle), weight=1.0]
        final open [weight=1.0]
        final closed [weight=1.0]

module Played = Run(Attempts)

define played(record : String) : Real !{} =
    Played.probability(record, {miss = 0.5, hit = 0.5})

test "the generic runner gives the attempts task's law" [numbers=float64] =
    expect played("failure success nothing") == 0.25 within 1e-12
    expect played("success failure nothing") == 0.0 within 1e-12
"""

WEIGHTS_REFUSAL = (
    "relation 'answer' differs from the signature: [qiec-relation-signature] "
    "expected weights {}"
)

LENDER = """export instance random : Random

export define draw() : Real !{random} =
    let u <- perform random.sample[Real](site("u"), Uniform(low=0.0, high=1.0))
    return u

export define half() : Real !{} =
    return 0.5
"""

OWN_PROGRAM = (
    LENDER
    + """
object Once : FinSet 1

program own() : Once -> Real 1
    let u <- draw()
    return u

test "a program runs a computation that performs its own instance" [numbers=float64, seed=3] =
    expect own() < 1.0
"""
)

PURE_IMPORTER = """import lender as L

test "an importer of a module that declares an instance" [numbers=float64] =
    expect L.half() == 0.5 within 1e-12
"""

DRAWING_IMPORTER = """import lender as L

object Once : FinSet 1

program imported() : Once -> Real 1
    let u <- L.draw()
    return u

test "an importer's program draws through the imported instance" [numbers=float64, seed=3] =
    expect imported() < 1.0
"""

IMPORTED_INSTANCE_REFUSAL = (
    "call to 'L.draw' performs on instance `L.random : Random`, "
    "which the program's row cannot carry"
)


STRAY_RULE = """import std.syntax.lambda as L
open L

judgment Typed(ctx : Context[Type] in, t : Term in, ty : Type out)
    rule constant : |- Typed(ctx, Const(n, A), A)

judgment Head(t : Term in, h : Term out)
    rule stray : |- Typed(ctx, Const(n, A), A)
"""

STRAY_REFUSAL = (
    "judgment 'Head', rule 'stray': a rule of 'Head' concludes 'Head', not 'Typed'"
)


SIZED_BY_DATA = """object Row : FinSet _
object Out : Real 1

define double(x : Real) : Real !{} =
    return x + x

define doubled[n : Nat](xs : Real[Fin n]) : Real[Fin n] !{} =
    let ys <- traverse(xs, x -> double(x))
    return ys

export program fit(x : Real[Fin Row], y : Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let d <- doubled(x)
    let mu = b * d
    observe y : Row <- Normal(loc=mu, scale=1.0)
    return b
"""

INCONSISTENT_DATA = "cannot infer extents from x, y: inconsistent natural-number shape equations for Row"


ACROSS_PARAMETERS = """signature Carrier
    family T : Type

module Swap(A : Carrier, B : Carrier)
    export define across(x : A.T) : B.T !{} =
        return x
"""

ACROSS_REFUSAL = "computation body returns A.T, expected B.T"

CONCRETE_USE = """signature Carrier
    family T : Type

module Leak(A : Carrier)
    export define count(x : A.T) : Int !{} =
        return x
"""

CONCRETE_REFUSAL = "[qiec-type] computation body returns A.T, expected Int"

ABSTRACTION_NOTE = "is used as a concrete type"


def _write(directory: Path, name: str, source: str) -> Path:
    path = directory / name
    path.write_text(source, encoding="utf-8")
    return path


def _tested(path: Path) -> ModuleReport:
    return run_module(path, None, roots=(path.parent,))


def _check_errors(path: Path) -> list[str]:
    return [
        diagnostic.message
        for diagnostic in check_file(path, roots=(path.parent,))
        if diagnostic.severity == "error"
    ]


def _load_refusal(path: Path) -> str:
    with pytest.raises((CompileError, ModuleError, QiecDiagnosticError)) as refusal:
        load(path, roots=(path.parent,))
    return str(refusal.value)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (BROKEN_MODEL, MODEL_REFUSAL),
        (UNESTABLISHED_VIEW, VIEW_REFUSAL),
        (SELECTION, SELECTION_REFUSAL),
        (WEIGHTS, WEIGHTS_REFUSAL),
    ],
    ids=[
        "a model that breaks its theory",
        "a view that does not establish an equation",
        "a functor body that selects an axis by an abstract type",
        "a module whose relation has weights its signature does not",
    ],
)
def test_every_entry_point_refuses_with_one_message(
    tmp_path: Path, source: str, message: str
) -> None:
    path = _write(tmp_path, "subject.qvr", source)
    report = _tested(path)
    assert not report.ok
    assert message in report.error
    assert report.results == ()
    assert any(message in error for error in _check_errors(path))
    assert message in _load_refusal(path)


def test_a_program_sized_by_its_data_is_checked_on_the_data_it_runs_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path, "subject.qvr", SIZED_BY_DATA)
    assert _check_errors(path) == []
    assert _tested(path).ok
    rows = {"x": [1.0, 2.0, 3.0], "y": [2.0, 4.1, 6.0]}
    load(path, roots=(path.parent,), data=rows)
    bound = ["--data", "x=[1.0, 2.0, 3.0]", "--data", "y=[2.0, 4.1, 6.0]"]
    assert main(["run", str(path), "fit", *bound, "--seed", "1"]) == 0
    assert "fit = " in capsys.readouterr().out
    short = {"x": [1.0, 2.0, 3.0], "y": [2.0, 4.1]}
    with pytest.raises(CompileError) as refusal:
        load(path, roots=(path.parent,), data=short)
    assert INCONSISTENT_DATA in str(refusal.value)
    unequal = ["--data", "x=[1.0, 2.0, 3.0]", "--data", "y=[2.0, 4.1]"]
    assert main(["run", str(path), "fit", *unequal, "--seed", "1"]) != 0
    assert INCONSISTENT_DATA in capsys.readouterr().err


def test_a_judgment_refused_by_the_core_and_the_statements_is_reported_once(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, "subject.qvr", STRAY_RULE)
    assert STRAY_REFUSAL in _load_refusal(path)
    assert STRAY_REFUSAL in _tested(path).error
    errors = [
        diagnostic
        for diagnostic in check_file(path, roots=(path.parent,))
        if diagnostic.severity == "error"
    ]
    assert [(error.line, error.col, error.message) for error in errors] == [
        (8, 4, STRAY_REFUSAL)
    ]


@pytest.mark.parametrize(
    ("source", "code", "message", "noted"),
    [
        (CONCRETE_USE, "module-abstraction", CONCRETE_REFUSAL, True),
        (ACROSS_PARAMETERS, "qiec-type", ACROSS_REFUSAL, False),
        (SELECTION, "qiec-axis", SELECTION_REFUSAL, False),
    ],
    ids=[
        "generic code using one parameter's family as a concrete type",
        "generic code relating the families of two parameters",
        "generic code selecting axes out of their order",
    ],
)
def test_a_generic_refusal_is_an_abstraction_only_when_it_uses_a_family_concretely(
    tmp_path: Path, source: str, code: str, message: str, noted: bool
) -> None:
    path = _write(tmp_path, "subject.qvr", source)
    with pytest.raises((ModuleError, QiecDiagnosticError)) as refusal:
        load(path, roots=(path.parent,))
    assert refusal.value.code == code
    assert message in str(refusal.value)
    assert (ABSTRACTION_NOTE in str(refusal.value)) is noted
    report = _tested(path)
    assert message in report.error
    assert (ABSTRACTION_NOTE in report.error) is noted
    errors = [
        diagnostic
        for diagnostic in check_file(path, roots=(path.parent,))
        if diagnostic.severity == "error"
    ]
    assert [diagnostic.code for diagnostic in errors] == [code]
    assert message in errors[0].message
    assert (ABSTRACTION_NOTE in errors[0].message) is noted


@pytest.mark.parametrize(
    ("source", "message"),
    [(BROKEN_MODEL, MODEL_REFUSAL), (LAWFUL_MODEL, "")],
    ids=["a model that breaks its theory", "a lawful model"],
)
def test_qvr_run_runs_only_a_module_the_check_accepts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    source: str,
    message: str,
) -> None:
    path = _write(tmp_path, "subject.qvr", source)
    status = main(["run", str(path), "good_join", "true", "false"])
    captured = capsys.readouterr()
    if message:
        assert status != 0
        assert message in captured.out + captured.err
    else:
        assert status == 0, captured.err
        assert captured.out == "good_join = True : Bool\n"


def test_a_module_without_tests_is_checked_by_the_test_runner(tmp_path: Path) -> None:
    path = _write(tmp_path, "selection.qvr", SELECTION)
    report = _tested(path)
    assert not report.ok
    assert report.error.startswith("QiecDiagnosticError: ")
    assert SELECTION_REFUSAL in report.error


@pytest.mark.parametrize(
    "source",
    [LAWFUL_MODEL, ASSUMED_VIEW, ROWS],
    ids=[
        "a lawful model",
        "a view that assumes its equation",
        "a functor body that selects axes in their written order",
    ],
)
def test_every_entry_point_accepts_a_well_formed_module(
    tmp_path: Path, source: str
) -> None:
    path = _write(tmp_path, "subject.qvr", source)
    report = _tested(path)
    assert report.ok, report.error
    assert [result.status for result in report.results] == ["passed"]
    assert _check_errors(path) == []
    load(path, roots=(tmp_path,))


def test_the_test_runner_reports_each_equation_a_model_satisfies(
    tmp_path: Path,
) -> None:
    report = _tested(_write(tmp_path, "lattice.qvr", LAWFUL_MODEL))
    assert [
        (law.instance, law.signature, law.law, law.status, law.exhaustive)
        for law in report.laws
    ] == [("Lattice", "Absorbing", "meet_absorb", "checked", True)]


def test_a_module_without_tests_reports_its_model_laws(tmp_path: Path) -> None:
    source = LAWFUL_MODEL.split('test "trivial"')[0]
    report = _tested(_write(tmp_path, "lattice.qvr", source))
    assert report.ok, report.error
    assert report.results == ()
    assert [(law.instance, law.law) for law in report.laws] == [
        ("Lattice", "meet_absorb")
    ]


@pytest.mark.parametrize(
    ("source", "name"),
    [(OWN_PROGRAM, "lender.qvr"), (PURE_IMPORTER, "borrower.qvr")],
    ids=["the declaring module's own program", "a pure importer"],
)
def test_a_module_declared_instance_is_accepted_alike_by_every_entry_point(
    tmp_path: Path, source: str, name: str
) -> None:
    _write(tmp_path, "lender.qvr", OWN_PROGRAM)
    path = _write(tmp_path, name, source)
    report = _tested(path)
    assert report.ok, report.error
    assert [result.status for result in report.results] == ["passed"]
    assert _check_errors(path) == []
    load(path, roots=(tmp_path,))


def test_an_importer_program_performing_an_imported_instance_is_refused_alike(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "lender.qvr", LENDER)
    path = _write(tmp_path, "drawer.qvr", DRAWING_IMPORTER)
    report = _tested(path)
    assert not report.ok
    assert f"drawer.qvr:6:4: [qiec-program] {IMPORTED_INSTANCE_REFUSAL}" in report.error
    assert IMPORTED_INSTANCE_REFUSAL in _check_errors(path)
    assert IMPORTED_INSTANCE_REFUSAL in _load_refusal(path)


class _Recording:
    """A provider of verdicts that keeps them and counts the checks it runs."""

    def __init__(self) -> None:
        self.kept: dict[str, str] = {}
        self.checks = 0

    def judged(self, key: str, judge: Callable[[], str]) -> str:
        if key not in self.kept:
            self.checks += 1
            self.kept[key] = judge()
        return self.kept[key]


@pytest.mark.parametrize(
    ("source", "status"),
    [
        (ASSUMED_VIEW, "assumed"),
        (
            UNESTABLISHED_VIEW.replace("step(step(step(x)))", "step(step(x))"),
            "established",
        ),
    ],
)
def test_view_obligations_keep_their_status_in_the_verdict_and_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], source: str, status: str
) -> None:
    path = _write(tmp_path, "subject.qvr", source)
    recording = _Recording()
    flat = interpret_source(source)
    with using_checked_verdicts(recording):
        first = check_flat_program(flat, module_name="m", file_path="m.qvr")
        again = check_flat_program(flat, module_name="m", file_path="m.qvr")
    assert recording.checks == 1
    assert again.laws == first.laws
    (law,) = first.laws
    assert law.status == status
    assert not law.exhaustive
    assert main(["test", str(path)]) == 0
    assert f"tie : Looped -> Stacked 'unfold' {status}" in capsys.readouterr().out


def test_a_passed_check_is_kept_and_a_refused_one_is_not() -> None:
    recording = _Recording()
    lawful = interpret_source(LAWFUL_MODEL)
    broken = interpret_source(BROKEN_MODEL)
    with using_checked_verdicts(recording):
        first = check_flat_program(lawful, module_name="m", file_path="m.qvr")
        again = check_flat_program(lawful, module_name="m", file_path="m.qvr")
        for _ in range(2):
            with pytest.raises(CompileError, match="violates the law 'meet_absorb'"):
                check_flat_program(broken, module_name="m", file_path="m.qvr")
    assert recording.checks == 3
    assert len(recording.kept) == 1
    assert again.laws == first.laws
    assert again.runtime is not None
    assert again.runtime == first.runtime


MANIFEST = """[package]
name = "{name}"
version = "0.1.0"
description = "a package"
quivers = ">=0.95"
source = "src"
modules = ["{name}"]
{dependencies}"""


def _package(directory: Path, name: str, source: str, dependencies: str = "") -> Path:
    return write_package(
        directory / name,
        MANIFEST.format(name=name, dependencies=dependencies),
        {f"src.{name}": source},
    )


@pytest.mark.parametrize("check", [False, True], ids=["qvr lock", "qvr lock --check"])
def test_a_package_does_not_lock_unless_its_own_source_loads(
    tmp_path: Path, check: bool
) -> None:
    root = _package(tmp_path, "lib", BROKEN_MODEL)
    with pytest.raises(CompileError, match="violates the law 'meet_absorb'"):
        Workspace(root).plan_lock(check=check)


def test_a_package_and_its_consumer_lock_when_its_source_loads(
    tmp_path: Path,
) -> None:
    library = _package(tmp_path, "lib", LAWFUL_MODEL)
    Workspace(library).lock(check=False)
    consumer = _package(
        tmp_path,
        "app",
        "define one() : Real !{} =\n    return 1.0\n",
        '\n[dependencies]\nlib = { path = "../lib" }\n',
    )
    lock = Workspace(consumer).lock(check=False)
    assert "lib" in [package.name for package in lock.packages]


def test_a_locked_package_does_not_build_once_its_source_breaks(
    tmp_path: Path,
) -> None:
    root = _package(tmp_path, "lib", LAWFUL_MODEL)
    Workspace(root).lock(check=False)
    (root / "src" / "lib.qvr").write_text(BROKEN_MODEL, encoding="utf-8")
    with pytest.raises(CompileError, match="violates the law 'meet_absorb'"):
        Workspace(root).build()
