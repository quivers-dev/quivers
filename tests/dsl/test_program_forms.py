"""A program is compiled from what it reaches.

An interpreter of typed terms that recurses at the types a pattern binds has
no first-order form: its terms hold functions, and a closure family exists
only at closed types. The programs below stand beside one. A program that
does not reach it compiles; one that does runs on the reference machine and
keeps the reason it cannot be fit.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.dsl.compiler import CompileError
from quivers.dsl.compiler._call_lowering import FirstOrderForms
from quivers.dsl.parser import parse
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.effects.checked_program import CheckedProgram
from quivers.inference.trace import trace
from quivers.qiec.elimination import EliminationError
from quivers.qiec.module import QiecModule, validate_module
from quivers.qiec._program_scope import program_scope
from quivers.testing.runner import run_module

INTERPRETER = """\
family Expr[A : Type, B : Type] : Type
    constructor Atom : (A -> B !{}) -> Expr[A, B]
    constructor Compose[M : Type] : Expr[A, M], Expr[M, B] -> Expr[A, B]

define run[A : Type, B : Type](term : Expr[A, B], x : A) : B !{} =
    case term
        Atom(f) =>
            f(x)
        Compose[M](left, right) =>
            let y <- run[A, M](left, x)
            run[M, B](right, y)

define double(x : Real) : Real !{} =
    return x + x

define fixture() : Real !{} =
    let term : Expr[Real, Real] = Atom(double)
    run[Real, Real](Compose(term, term), 1.0)
"""
"""The interpreter, with a caller at a closed type."""

READING = """\
object Trial : FinSet 1

record Reading {level : Real, trial : Int}

define level(reading : Reading) : Real !{} =
    return reading.level + 1.0
"""
"""A datum that is neither a number nor text, and a function reading it."""

APART = """
program apart(reading : Reading) : Trial -> Real 1
    let center = level(reading)
    let z : Trial <- sample Normal(loc=center, scale=1.0)
    return z
"""
"""A program that does not reach the interpreter."""

UNREAD = """
program unread(reading : Reading) : Trial -> Real 1
    let z : Trial <- sample Normal(loc=2.0, scale=1.0)
    return z
"""
"""A program that calls nothing, whose datum is still held at a type."""

REACHES = """
define interpreted(reading : Reading) : Real !{} =
    let base <- fixture()
    let own <- level(reading)
    return base + own

program reaches(reading : Reading) : Trial -> Real 1
    let center = interpreted(reading)
    let z : Trial <- sample Normal(loc=center, scale=1.0)
    return z
"""
"""A program that reaches the interpreter."""

SEEN = {"level": 1.5, "trial": 2}
"""A datum of the programs above."""


def _checked(source: str) -> QiecModule:
    """The checked module of a source.

    Parameters
    ----------
    source : str
        The source.

    Returns
    -------
    QiecModule
        The module.
    """
    return lower_qvr_to_qiec(parse(source))


def _density(source: str, program: str, center: float) -> None:
    """Assert that a program is compiled and scores its draw at a center.

    Parameters
    ----------
    source : str
        The source, which exports nothing.
    program : str
        The program to load.
    center : float
        The mean its draw has at the datum `SEEN`.
    """
    compiled = loads(f"{source}\nexport {program}\n").morphism
    assert isinstance(compiled, MonadicProgram)
    assert not isinstance(compiled, CheckedProgram)
    drawn = trace(compiled, torch.zeros(1, 1), {"reading": SEEN})
    value, joint = drawn.sites["z"].value, drawn.log_joint
    assert isinstance(value, torch.Tensor)
    assert joint is not None
    expected = torch.distributions.Normal(center, 1.0).log_prob(value).sum()
    assert joint.sum().item() == pytest.approx(expected.item(), abs=1e-6)


@pytest.mark.parametrize(
    ("program", "name", "center"), [(APART, "apart", 2.5), (UNREAD, "unread", 2.0)]
)
def test_a_program_beside_an_interpreter_it_does_not_reach_compiles(
    program: str, name: str, center: float
) -> None:
    _density(INTERPRETER + READING + program, name, center)


@pytest.mark.parametrize(
    ("program", "name", "center"), [(APART, "apart", 2.5), (UNREAD, "unread", 2.0)]
)
def test_a_program_beside_one_that_cannot_be_fit_compiles(
    program: str, name: str, center: float
) -> None:
    _density(INTERPRETER + READING + REACHES + program, name, center)


def test_a_program_that_reaches_the_interpreter_keeps_its_reason() -> None:
    source = INTERPRETER + READING + APART + REACHES + "\nexport reaches\n"
    loaded = loads(source)
    program = loaded.morphism
    assert isinstance(program, CheckedProgram)
    message = str(program.refusal)
    assert "program 'reaches' cannot be fit on the compiled runtime" in message
    assert "it reaches a computation with no first-order form" in message
    assert "calls template 'run' at [M, Real] for its binders [A, B]" in message
    assert "The program still runs on the reference machine" in message
    drawn = trace(program, torch.zeros(1, 1), {"reading": SEEN})
    value, joint = drawn.sites["z"].value, drawn.log_joint
    assert joint is not None
    held = torch.as_tensor(value, dtype=torch.float64)
    expected = torch.distributions.Normal(6.5, 1.0).log_prob(held).sum()
    assert joint.sum().item() == pytest.approx(expected.item(), abs=1e-6)


TERMS = """\
import std.data as D

family Expr[A : Type, B : Type] : Type
    constructor Atom : (A -> B !{}) -> Expr[A, B]
    constructor Compose[M : Type] : Expr[A, M], Expr[M, B] -> Expr[A, B]

define run[A : Type, B : Type](term : Expr[A, B], x : A) : B !{} =
    case term
        Atom(f) =>
            f(x)
        Compose[M](left, right) =>
            let y <- run[A, M](left, x)
            run[M, B](right, y)

record Binding {candidates : D.List[String]}

define eligible(x : Binding) : D.List[String] !{} =
    return x.candidates

define answer() : D.List[String] !{} =
    let term : Expr[Binding, D.List[String]] = Atom(eligible)
    run[Binding, D.List[String]](term, {candidates = D.Nil})

object Point : FinSet 1
"""
"""The interpreter at a record of a list, called by a test alone."""

CHECK = """
test "the term runs" =
    expect D.length[String](answer()) == 0
"""

LAW = """
export program timed(law : Sampleable[Real], duration : Real) : Point -> Int
    observe duration <- law
    let point = 0
    return point
"""

OBSERVED = """
define weight(x : Real) : Real !{} =
    return x * 2.0

export program closed(x : Real, y : Real) : Point -> Real 1
    let center <- weight(x)
    observe y <- Normal(loc=center, scale=1.0)
    return center
"""

CALLED = """
define weight(x : Real) : Real !{} =
    return x * 2.0

export program closed(x : Real) : Point -> Real 1
    let y <- weight(x)
    return y
"""

EVIDENCE = """
export program heard(evidence : D.List[Real], x : Real) : Point -> Real 1
    observe x <- Normal(loc=0.0, scale=1.0)
    return x
"""

HANDLED = """
export program placement[n : Nat](logits : Real[Fin n], selected : Fin n) : Point -> Int
    observe selected <- Categorical(logits=logits)
    let point = 0
    return point

define placed[n : Nat](logits : Real[Fin n], selected : Int) : Int * LogWeight !{} =
    handle score with weights.weigh in
        placement[n](logits, from_int[Fin n](selected))
"""


@pytest.mark.parametrize(
    "program",
    [
        pytest.param(LAW, id="a-law"),
        pytest.param(OBSERVED, id="numbers-observed"),
        pytest.param(CALLED, id="numbers-in-a-call"),
        pytest.param(EVIDENCE, id="a-list"),
        pytest.param(HANDLED, id="scored-under-a-handler"),
        pytest.param("", id="no-program"),
    ],
)
def test_a_module_loads_whatever_its_program_reads_beside_an_interpreter(
    tmp_path: Path, program: str
) -> None:
    path = tmp_path / "study.qvr"
    path.write_text("import std.weights as weights\n" + TERMS + program + CHECK)
    run = run_module(path, None, roots=(tmp_path,))
    assert run.error == ""
    assert [result.status for result in run.results] == ["passed"]


@pytest.mark.parametrize(
    "program",
    [
        pytest.param(OBSERVED, id="numbers-observed"),
        pytest.param(CALLED, id="numbers-in-a-call"),
        pytest.param(EVIDENCE, id="a-list"),
    ],
)
def test_a_program_beside_the_interpreter_can_be_fit(program: str) -> None:
    compiled = loads(TERMS + program).morphism
    assert isinstance(compiled, MonadicProgram)
    assert not isinstance(compiled, CheckedProgram)


def test_an_imported_fixture_is_no_part_of_a_program(tmp_path: Path) -> None:
    """The fixture of an imported module's test is not translated.

    The importing module compiles a test beside an imported program whose
    datum is held at a declared type.
    """
    (tmp_path / "terms.qvr").write_text(
        INTERPRETER.replace("define double", "export define double")
        + '\ntest "a composite runs" =\n    expect holds()\n'
        + "\ndefine holds() : Bool !{} =\n    let y <- fixture()\n    return y == 4.0\n"
    )
    (tmp_path / "readings.qvr").write_text(
        READING + APART.replace("program", "export program", 1)
    )
    (tmp_path / "study.qvr").write_text(
        "import terms as T\nimport readings as R\n\n"
        "define check() : Bool !{} =\n"
        "    let y <- T.double(1.5)\n    return y == 3.0\n\n"
        'test "a compiled test" [numbers=float64] =\n    expect check()\n'
    )
    run = run_module(tmp_path / "study.qvr", None, roots=(tmp_path,))
    assert run.error == ""
    assert [result.status for result in run.results] == ["passed"]


def test_the_scope_of_a_program_is_what_it_reaches() -> None:
    module = _checked(INTERPRETER + READING + APART + REACHES)
    apart = program_scope(module, "apart")
    validate_module(apart)
    assert {item.name for item in apart.computations} == {"apart", "level"}
    assert [item.name for item in apart.entries] == ["apart"]
    reaches = program_scope(module, "reaches")
    validate_module(reaches)
    assert {item.name for item in reaches.computations} == {
        "reaches",
        "interpreted",
        "level",
        "fixture",
        "double",
        "run",
    }


def test_a_name_that_is_no_program_has_no_scope() -> None:
    module = _checked(READING + APART)
    with pytest.raises(ValueError, match="has no program 'level'"):
        program_scope(module, "level")


def _names(module: QiecModule) -> set[str]:
    return {item.name for item in module.computations}


def test_the_programs_that_have_a_form_are_translated_together() -> None:
    """A program without a form takes no other program's with it."""
    beside = APART.replace("program apart", "program beside")
    source = INTERPRETER + READING + APART + beside + REACHES
    forms = FirstOrderForms(_checked(source), ("apart", "beside", "reaches"))
    assert forms.of("apart") is forms.of("apart")
    together = forms.of("apart").translated(True)
    assert forms.of("beside").translated(True) is together
    assert _names(together) == {"apart", "beside", "level"}
    assert forms.of("apart").at(True) is forms.of("beside").at(True)
    with pytest.raises(EliminationError, match="calls template 'run'"):
        forms.of("reaches").translated(True)
    with pytest.raises(EliminationError, match="calls template 'run'"):
        forms.of("reaches").at(True)


def test_forms_are_of_the_programs_they_were_made_for() -> None:
    forms = FirstOrderForms(
        _checked(INTERPRETER + READING + APART + REACHES), ("apart",)
    )
    assert _names(forms.of("apart").translated(True)) == {"apart", "level"}
    with pytest.raises(ValueError, match="'reaches' is not compiled"):
        forms.of("reaches")


LAWS = """\
instance random : Random
object Row : FinSet 3
object Class : FinSet 2

define centered(x : Real, by : Real) : Real !{} =
    return x - by

distribution Shifted(loc : Real) : Real
    define log_density(y : Real) : Real !{} =
        let z <- centered(y, loc)
        return -0.5 * z * z - 0.9189385332046727
    define sample() : Real !{random} =
        let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=1.0))
        return loc + e

program draws(mean : Real) : Row -> Real 1
    let mu <- sample Shifted(loc=mean)
    return mu

program mixes(pi : Real[Fin 2], emission : Real[Fin 2, Fin 2]) : Row -> Real 1
    marginalize z : Class <- Categorical(probs=pi)
        let row = emission[z]
        observe y : Row <- Categorical(probs=row)
    let total = sum(pi)
    return total
"""
"""A program that draws from a declared law, and one with a helper."""


def test_a_scope_keeps_the_laws_a_program_draws_from_and_its_helpers() -> None:
    module = _checked(LAWS)
    draws = program_scope(module, "draws")
    validate_module(draws)
    assert [law.name for law in draws.declared_families] == ["Shifted"]
    assert "centered" in {item.name for item in draws.computations}
    assert not any(
        item.origin.structural_path[:2] == ("programs", "mixes")
        for item in draws.computations
    )
    mixes = program_scope(module, "mixes")
    validate_module(mixes)
    assert mixes.declared_families == ()
    assert {item.name for item in mixes.computations} == {
        item.name
        for item in module.computations
        if item.origin.structural_path[:2] == ("programs", "mixes")
    }
    assert len(mixes.computations) == 2


def test_a_scope_that_is_the_whole_module_is_the_module() -> None:
    module = _checked(READING + APART)
    assert program_scope(module, "apart") is module


SUM_AXIS = """
family Side : Type
    constructor Left : Side
    constructor Right : Side

family Grid : Type
    constructor Grid : Real[<near : Side, far : Side>] -> Grid
"""
"""A family whose field is a tensor over a sum, which no program reads."""


def test_a_sum_that_only_a_declaration_mentions_is_declared() -> None:
    """A declaration no program reads still has its axes when it is translated."""
    source = SUM_AXIS + READING + UNREAD
    forms = FirstOrderForms(_checked(source), ("unread",))
    translated = forms.of("unread").translated(False)
    validate_module(translated)
    (grid,) = (item for item in translated.families if item.name == "Grid")
    (family,) = (
        item for item in translated.families if item.name.startswith("__Variant__")
    )
    assert set(family.constructors) <= {item.id for item in translated.constructors}
    assert set(grid.constructors) <= {item.id for item in translated.constructors}
    _density(source, "unread", 2.0)


HANDED = """
program timed({parameters}, duration : Real) : Trial -> Int
{lets}    observe duration <- {law}
    let point = 0
    return point
"""
"""A program that draws from a law, handed to it or made by a call."""

LAW_OF = """
define law_of(mu : Real) : Sampleable[Real] !{} =
    return LogNormal(loc=mu, scale=0.5)
"""
"""A law made from its location."""


@pytest.mark.parametrize(
    ("lets", "law"), [("", "law"), ("    let renamed = law\n", "renamed")]
)
def test_a_draw_from_a_law_a_parameter_holds_says_so(lets: str, law: str) -> None:
    """The refusal names the parameter and stands at the draw."""
    program = HANDED.format(parameters="law : Sampleable[Real]", lets=lets, law=law)
    source = f"object Trial : FinSet 1\n{program}\nexport timed\n"
    compiled = loads(source).morphism
    assert isinstance(compiled, CheckedProgram)
    refusal = compiled.refusal
    assert isinstance(refusal, CompileError)
    assert "from the law its parameter 'law' holds" in str(refusal)
    lines = source.splitlines()
    assert refusal.line == 1 + lines.index(f"    observe duration <- {law}")


def test_a_law_made_by_a_call_in_the_program_is_compiled() -> None:
    program = HANDED.format(
        parameters="mu : Real", lets="    let law <- law_of(mu)\n", law="law"
    )
    source = f"object Trial : FinSet 1\n{LAW_OF}{program}\nexport timed\n"
    compiled = loads(source).morphism
    assert isinstance(compiled, MonadicProgram)
    assert not isinstance(compiled, CheckedProgram)
    observed = {"mu": 0.2, "duration": torch.tensor([1.5])}
    joint = trace(compiled, torch.zeros(1, 1), observed).log_joint
    assert joint is not None
    expected = torch.distributions.LogNormal(0.2, 0.5).log_prob(torch.tensor(1.5))
    assert joint.sum().item() == pytest.approx(expected.item(), abs=1e-6)


def test_a_call_refused_before_the_draw_gives_the_reason() -> None:
    """The refusal is that of the first step with no compiled form."""
    program = HANDED.format(
        parameters="law : Sampleable[Real]",
        lets="    let base <- fixture()\n    score early = base\n",
        law="law",
    )
    source = f"{INTERPRETER}object Trial : FinSet 1\n{program}\nexport timed\n"
    compiled = loads(source).morphism
    assert isinstance(compiled, CheckedProgram)
    refusal = compiled.refusal
    assert isinstance(refusal, CompileError)
    assert "no first-order form" in str(refusal)
    assert refusal.line == 1 + source.splitlines().index("    let base <- fixture()")
