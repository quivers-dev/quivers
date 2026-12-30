"""Outside a persisting block, a process derives each request once.

A module's run-time and checking programs, and every module that imports
the same code, ask the meta phase for the same derivations. The process
keeps each derivation under the key the project store uses, so a later meta
phase whose derivations are all kept reads them instead of checking the meta
module and running handlers, with the same result as a fresh derivation.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path

import pytest

import quivers.dsl.meta.phase as phase
from quivers._values import HeldValue
from quivers.dsl import loads, parse
from quivers.dsl.meta import persisting_meta_library
from quivers.dsl.meta.phase import MetaExpansion, expand_meta
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.incremental import ArtifactStore, engine_identity
from quivers.qiec import QiecModule

SOURCE = """family Shape : Type deriving (Eq, Show)
    constructor Dot : Shape
    constructor Box : Int, Int -> Shape

export define same(x : Shape, y : Shape) : Bool !{} =
    let result <- Shape.eq(x, y)
    return result
"""


def _expand(source: str) -> MetaExpansion:
    """Run the meta phase of a source outside any persisting block.

    Parameters
    ----------
    source : str
        The module's source.

    Returns
    -------
    MetaExpansion
        The expansion.
    """
    return expand_meta(parse(source), module_name="shapes", file_path="shapes.qvr")


@pytest.fixture(autouse=True)
def fresh_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start each test with no derivation or check kept in the process.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores what the process kept afterwards.
    """
    monkeypatch.setattr(phase, "_DERIVED", OrderedDict())
    monkeypatch.setattr(phase, "_CHECKED", OrderedDict())


@pytest.fixture
def no_meta_check(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Make a check of the meta module, or a handler run, fail the test.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Installs the refusal.

    Returns
    -------
    Callable[[], None]
        Arms the refusal.
    """

    def refuse(*_args: object, **_kwargs: object) -> object:
        """Fail: the meta phase ran.

        Parameters
        ----------
        *_args : object
            Ignored.
        **_kwargs : object
            Ignored.

        Returns
        -------
        object
            Never returns.

        Raises
        ------
        AssertionError
            Always.
        """
        raise AssertionError("the meta phase ran instead of reading its derivations")

    def arm() -> None:
        """Install the refusal."""
        monkeypatch.setattr(phase, "_check_meta_module", refuse)
        monkeypatch.setattr(phase._MetaPhase, "_evaluate", refuse)

    return arm


def test_a_second_expansion_reads_the_derivations(
    no_meta_check: Callable[[], None],
) -> None:
    cold = _expand(SOURCE)
    assert len(phase._DERIVED) == 2
    no_meta_check()
    warm = _expand(SOURCE)
    assert warm.module == cold.module
    assert warm.generated == cold.generated


def test_moved_lines_read_the_derivations_at_their_new_site(
    no_meta_check: Callable[[], None],
) -> None:
    moved = "# a comment\n# and another\n\n" + SOURCE
    phase._DERIVED.clear()
    fresh = _expand(moved)
    phase._DERIVED.clear()
    _expand(SOURCE)
    no_meta_check()
    warm = _expand(moved)
    assert warm.module == fresh.module
    assert warm.generated == fresh.generated
    assert {item.provenance.site_line for item in warm.generated} == {4}


def test_a_changed_family_derives_afresh() -> None:
    _expand(SOURCE)
    changed = SOURCE.replace(
        "constructor Dot : Shape", "constructor Dot : Int -> Shape"
    )
    kept = _expand(changed)
    assert len(phase._DERIVED) == 4
    phase._DERIVED.clear()
    assert kept.module == _expand(changed).module


def test_a_module_with_a_splice_is_evaluated_each_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defined = (
        SOURCE
        + """
meta define nothing() : Seq[SynDecl] !{} =
    return SeqNil
"""
    )
    spliced = defined + "\n$nothing()\n"
    _expand(defined)
    kept = len(phase._DERIVED)
    _expand(spliced)
    assert len(phase._DERIVED) == kept
    evaluated: list[str] = []
    evaluate = phase._MetaPhase._evaluate

    def counted(self: phase._MetaPhase, *args: object, **kwargs: object) -> object:
        """Record one evaluation and make it.

        Parameters
        ----------
        self : phase._MetaPhase
            The run.
        *args : object
            The evaluation's arguments.
        **kwargs : object
            Its keyword arguments.

        Returns
        -------
        object
            The evaluation's value.
        """
        evaluated.append("run")
        return evaluate(self, *args, **kwargs)

    monkeypatch.setattr(phase._MetaPhase, "_evaluate", counted)
    _expand(spliced)
    assert evaluated


RULES = """meta define named(calculus : RuleSet) : RuleVerdict !{} =
    case calculus
        RuleSet(rules, _, _) =>
            case rules
                SeqNil =>
                    return RuleFails("none", "there is no rule")
                SeqCons(_, _) =>
                    return RulesHold

object Domain : FinSet 1

deduction Copy : Domain -> Domain
    atoms a, b
    static assert named(rules)
    rule copy : a |- b
"""

ASSERTIONS = [
    pytest.param("static assert 1 + 1 == 2\n", "assert", id="assertion"),
    pytest.param(RULES, "rules", id="rules"),
]


def _evaluations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the computations the meta phase evaluates from now on."""
    evaluated: list[str] = []
    evaluate = phase._MetaPhase._evaluate

    def counted(
        self: phase._MetaPhase,
        checked: QiecModule,
        name: str,
        arguments: tuple[HeldValue, ...],
        *,
        code: str,
        line: int,
        col: int,
    ) -> HeldValue:
        evaluated.append(name)
        return evaluate(self, checked, name, arguments, code=code, line=line, col=col)

    monkeypatch.setattr(phase._MetaPhase, "_evaluate", counted)
    return evaluated


@pytest.mark.parametrize(("stated", "judged"), ASSERTIONS)
def test_an_assertion_beside_kept_derivations_is_all_that_runs(
    stated: str, judged: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = SOURCE + "\n" + stated
    cold = _expand(source)
    kept = len(phase._DERIVED)
    assert kept == 2
    evaluated = _evaluations(monkeypatch)
    warm = _expand(source)
    assert [judged in name for name in evaluated] == [True]
    assert warm.module == cold.module
    assert warm.generated == cold.generated
    assert warm.assertions == cold.assertions
    assert len(phase._DERIVED) == kept


COLOUR = """family Colour : Type deriving (Eq)
    constructor Red : Colour
    constructor Mixed : Colour, Shape -> Colour

"""
"""A family the program that runs does not have, over one it has."""


@pytest.mark.parametrize("persisted", [False, True], ids=["process", "store"])
@pytest.mark.parametrize("stated", ["", "static assert 1 + 1 == 2\n"])
@pytest.mark.parametrize("before", [False, True], ids=["after", "before"])
def test_one_more_request_is_all_that_is_derived(
    persisted: bool,
    stated: str,
    before: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    source = (COLOUR + SOURCE if before else SOURCE + "\n" + COLOUR) + stated
    fresh = _expand(source)
    monkeypatch.setattr(phase, "_DERIVED", OrderedDict())
    with (
        persisting_meta_library(ArtifactStore(tmp_path), engine=engine_identity())
        if persisted
        else nullcontext()
    ):
        _expand(SOURCE)
        evaluated = _evaluations(monkeypatch)
        warm = _expand(source)
        assert sum("derive" in name for name in evaluated) == 1
        assert len(evaluated) == (2 if stated else 1)
        assert warm.module == fresh.module
        assert warm.generated == fresh.generated
        evaluated.clear()
        assert _expand(source).module == fresh.module
        assert len(evaluated) == (1 if stated else 0)


def test_a_false_assertion_beside_kept_derivations_is_refused() -> None:
    _expand(SOURCE)
    with pytest.raises(QiecDiagnosticError) as caught:
        _expand(SOURCE + "\nstatic assert 1 + 1 == 3\n")
    assert caught.value.code == "qiec-static-assert"


def test_an_instance_asked_for_twice_is_refused_at_every_expansion() -> None:
    """The first request is kept, and the second would read what it kept."""
    _expand(SOURCE.replace("deriving (Eq, Show)", "deriving (Fold)"))
    assert len(phase._DERIVED) == 1
    twice = SOURCE.replace("deriving (Eq, Show)", "deriving (Fold, Fold)")
    refusals: list[str] = []
    for _ in range(2):
        with pytest.raises(QiecDiagnosticError) as caught:
            _expand(twice)
        assert caught.value.code == "qiec-deriving"
        assert len(phase._DERIVED) == 1
        refusals.append(str(caught.value))
    assert "already has the instance" in refusals[0]
    assert refusals[0] == refusals[1]


PROBE = """meta define Probe(d : Desc, instances : Seq[String]) : Seq[SynDecl] !{} =
    case d
        Desc(family, parameters, _, _) =>
            let present <- seq_contains(instances, "helper")
            let name <- instance_name(family, "probe")
            let t <- family_type(family, parameters, (SeqNil : Seq[SynIndex]))
            let answer <- as_count(present)
            let declaration : SynDecl = DeclComputation(name, parameters, SeqCons(Param("x", t), SeqNil), TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueInt(answer)))
            return SeqCons(declaration, SeqNil)

meta define as_count(present : Bool) : Int !{} =
    if present then
        return 1
    else
        return 0

family Token : Type deriving (Probe)
    constructor Mark : Token
"""


def _probe_answer(expansion: MetaExpansion) -> str:
    """The body of the member the probe handler generated.

    Parameters
    ----------
    expansion : MetaExpansion
        The expansion of a module deriving the probe.

    Returns
    -------
    str
        The JSON of the generated computation's body.
    """
    (statement,) = [
        item.statement for item in expansion.generated if item.name == "Token.probe"
    ]
    return statement.body.model_dump_json()


def test_a_kept_membership_answer_that_no_longer_holds_is_derived_again() -> None:
    with_helper = PROBE + "\ndefine helper : Int !{} =\n    return 0\n"
    fresh = _probe_answer(_expand(with_helper))
    phase._DERIVED.clear()
    without = _probe_answer(_expand(PROBE))
    assert without != fresh
    assert _probe_answer(_expand(with_helper)) == fresh


@pytest.mark.parametrize("stored", [False, True], ids=["in-process", "in-a-store"])
def test_a_generated_family_is_derived_again_when_its_deduction_changes(
    stored: bool, tmp_path: Path
) -> None:
    """A clause for ``K.Item`` names a family with no declaration of its own,
    so its derivation is kept by the family as the deduction generates it.
    Mutation caught: a key on the module's own family declarations alone,
    which reads the first program's equality for the second's items."""
    program = """import std.semiring

object Domain : FinSet 1

deduction K[W = std.semiring.Boolean] : Domain -> Domain
    atoms {atoms}
    rule start : |- a

deriving (Eq) for K.Item
"""
    with (
        persisting_meta_library(
            ArtifactStore(tmp_path / "cache"), engine=engine_identity()
        )
        if stored
        else nullcontext()
    ):
        for atoms, count in (("a, b", 2), ("a, b, c", 3)):
            module = loads(program.format(atoms=atoms)).qiec
            assert module is not None
            items = next(item for item in module.families if item.name == "K.Item")
            assert len(items.constructors) == count
            assert "K.Item.eq" in {item.name for item in module.computations}


PAINTED = """meta define Named(d : Desc, instances : Seq[String]) : Seq[SynDecl] !{} =
    case d
        Desc(family, parameters, _, _) =>
            let name <- instance_name(family, "named")
            let t <- family_type(family, parameters, (SeqNil : Seq[SynIndex]))
            let answer <- chosen(Pale)
            let declaration : SynDecl = DeclComputation(name, parameters, SeqCons(Param("x", t), SeqNil), TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueInt(answer)))
            return SeqCons(declaration, SeqNil)

meta define chosen(p : Paint) : Int !{} =
    case p
        Pale =>
            return 1
        Dark =>
            return 0

family Paint : Type
    constructor Pale : Paint
    constructor Dark : Paint

family Token : Type deriving (Named, Eq)
    constructor Mark : Token
"""
"""A module's handler over the module's own data, beside a library handler."""


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("return 1", "return 7"),
        ("    constructor Dark", "    constructor Deep : Paint\n    constructor Dark"),
    ],
    ids=["code", "data"],
)
def test_only_a_modules_own_handler_is_keyed_on_what_the_module_declares(
    old: str, new: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert PAINTED.count(old) == 1
    edited = PAINTED.replace(old, new).replace(
        "        Dark =>\n",
        "        Dark | Deep =>\n" if "Deep" in new else "        Dark =>\n",
    )
    fresh = _expand(edited)
    monkeypatch.setattr(phase, "_DERIVED", OrderedDict())
    _expand(PAINTED)
    evaluated = _evaluations(monkeypatch)
    warm = _expand(edited)
    assert len(evaluated) == 1
    assert warm.module == fresh.module
    assert warm.generated == fresh.generated


TWICE = """
meta define twice(n : Int) : Int !{} =
    return n + n
"""
"""Meta code that no derivation of the module calls."""


@pytest.mark.parametrize("persisted", [False, True], ids=["process", "store"])
@pytest.mark.parametrize(
    ("source", "edited"),
    [
        (SOURCE, SOURCE + TWICE.replace("return n + n", 'return "n"')),
        (SOURCE + TWICE, SOURCE + TWICE.replace("return n + n", 'return "n"')),
        (
            PAINTED,
            PAINTED.replace(
                "    constructor Dark",
                "    constructor Deep : Paint\n    constructor Dark",
            ),
        ),
    ],
    ids=["added", "edited", "data"],
)
def test_meta_code_that_does_not_check_is_refused_beside_kept_derivations(
    source: str, edited: str, persisted: bool, tmp_path: Path
) -> None:
    with pytest.raises(QiecDiagnosticError) as fresh:
        _expand(edited)
    phase._DERIVED.clear()
    phase._CHECKED.clear()
    with (
        persisting_meta_library(ArtifactStore(tmp_path), engine=engine_identity())
        if persisted
        else nullcontext()
    ):
        _expand(source)
        for _ in range(2):
            with pytest.raises(QiecDiagnosticError) as caught:
                _expand(edited)
            assert caught.value.code == fresh.value.code
            assert str(caught.value) == str(fresh.value)


@pytest.mark.parametrize("persisted", [False, True], ids=["process", "store"])
def test_meta_code_is_checked_once(
    persisted: bool,
    monkeypatch: pytest.MonkeyPatch,
    no_meta_check: Callable[[], None],
    tmp_path: Path,
) -> None:
    with (
        persisting_meta_library(ArtifactStore(tmp_path), engine=engine_identity())
        if persisted
        else nullcontext()
    ):
        _expand(SOURCE)
        evaluated = _evaluations(monkeypatch)
        first = _expand(SOURCE + TWICE)
        assert evaluated == []
        no_meta_check()
        assert _expand(SOURCE + TWICE).module == first.module


def test_an_instance_at_a_parameters_family_is_kept_apart() -> None:
    """Of an instance at a family that stands for another, only the type is known."""
    module = parse(SOURCE)
    standing = module.with_(checking=True, deduction_families=("Shape",))
    fresh = expand_meta(standing, module_name="test", file_path="test.qvr")
    phase._DERIVED.clear()
    run = expand_meta(module, module_name="test", file_path="test.qvr")
    again = expand_meta(standing, module_name="test", file_path="test.qvr")
    assert again.module == fresh.module
    assert again.generated == fresh.generated
    assert again.generated != run.generated
    assert (
        expand_meta(module, module_name="test", file_path="test.qvr").generated
        == run.generated
    )
