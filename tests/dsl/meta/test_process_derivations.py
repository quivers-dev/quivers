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
from quivers.dsl import loads, parse
from quivers.dsl.meta import persisting_meta_library
from quivers.dsl.meta.phase import MetaExpansion, expand_meta
from quivers.incremental import ArtifactStore, engine_identity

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
    """Start each test with no derivation kept in the process.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores the process's derivations afterwards.
    """
    monkeypatch.setattr(phase, "_DERIVED", OrderedDict())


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
