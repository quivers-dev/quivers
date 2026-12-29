"""A search v0.98.0 bounded itself states the bound, and no other changes."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import SEMANTIC_HOPS, v0_98_0_to_v0_99_0 as hop
from quivers.cli.migrations._features import (
    Feature,
    IdentityProbe,
    RewriteExample,
    migrate_unit_with,
)
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_98_0_to_v0_99_0.judgment_budgets import FEATURE
from quivers.dsl import loads
from quivers.structural.patterns import from_term
from quivers.structural.signature import Term, bound_var
from quivers.structural.theories.judgments import ContextValue, JudgmentUndecided

REDEX, PREMISE = FEATURE.rewrites
EMPTY = ContextValue()
STAR = Term(op="Star")
IDENTITY = Term(op="Lam", args=(bound_var("Term", 0),))


def _migrate(
    directory: Path,
    files: dict[str, bytes],
    features: tuple[Feature, ...] = hop.FEATURES,
) -> dict[str, bytes]:
    """Migrate files as a unit.

    Parameters
    ----------
    directory : Path
        Where to write them.
    files : dict[str, bytes]
        The released sources by file name.
    features : tuple[Feature, ...]
        The features to run; the hop's by default.

    Returns
    -------
    dict[str, bytes]
        The migrated files by file name.
    """
    for name, source in files.items():
        (directory / name).write_bytes(source)
    result = migrate_unit_with(
        features,
        MigrationUnit.of(
            tuple((str(directory / name), source) for name, source in files.items())
        ),
        source_revision=hop.SOURCE_REVISION,
        target_revision=hop.TARGET_REVISION,
    )
    return {Path(item.path).name: item.source for item in result.files}


def test_the_hop_lists_the_row_and_says_what_it_changes() -> None:
    """The row is one of the hop's, and its reason states the bound."""
    assert FEATURE in hop.FEATURES
    reason = SEMANTIC_HOPS[(hop.SOURCE_REVISION, hop.TARGET_REVISION)]
    assert "judgment_budgets: " in reason and "budget=201" in reason


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_a_judgment_that_needs_no_budget_is_kept(
    probe: IdentityProbe, tmp_path: Path
) -> None:
    """A search that descends, or that nothing runs, keeps every byte."""
    assert _migrate(tmp_path, {"kept.qvr": probe.source}) == {"kept.qvr": probe.source}
    loads(probe.source.decode())


@pytest.mark.parametrize("example", FEATURE.rewrites, ids=lambda example: example.name)
def test_the_budget_is_written_where_the_compiler_needs_it(
    example: RewriteExample, tmp_path: Path
) -> None:
    """The file compiles with the row's budget and is refused without it."""
    migrated = _migrate(tmp_path, {"m.qvr": example.source})["m.qvr"]
    assert migrated == example.expected
    loads(migrated.decode())
    with pytest.raises(ValueError, match="has no bound"):
        loads(example.source.decode())
    others = tuple(feature for feature in hop.FEATURES if feature is not FEATURE)
    assert _migrate(tmp_path, {"m.qvr": example.source}, others) == {
        "m.qvr": example.source
    }


def test_the_migrated_search_returns_the_released_type(tmp_path: Path) -> None:
    """`(\\x. x) Star` contracts to `Star`, whose type is `O`."""
    migrated = _migrate(tmp_path, {"m.qvr": REDEX.source})["m.qvr"]
    system = loads(migrated.decode()).judgments["Ty"]
    redex = Term(op="App", args=(IDENTITY, STAR))
    assert system.infer("Ty", EMPTY, redex, None) == ((from_term(Term(op="O")),),)


def test_the_budget_is_the_released_depth(tmp_path: Path) -> None:
    """200 contractions and the typing of `Star` below them have height 201.

    The goal was at depth 0 and the typing of `Star` at depth 200, the last
    v0.98.0 derived; one more contraction puts it at 201.
    """
    migrated = _migrate(tmp_path, {"m.qvr": REDEX.source})["m.qvr"]
    system = loads(migrated.decode()).judgments["Ty"]
    term = STAR
    for _ in range(200):
        term = Term(op="App", args=(IDENTITY, term))
    goal = system.goal("Ty", EMPTY, term, None)
    assert len(system.derivations(goal, limit=1)) == 1
    deeper = Term(op="App", args=(IDENTITY, term))
    with pytest.raises(JudgmentUndecided, match="within its budget of height 201"):
        system.derivations(system.goal("Ty", EMPTY, deeper, None), limit=1)


def test_an_option_block_and_a_comment_are_kept(tmp_path: Path) -> None:
    """The option goes after the arguments, or before the first option."""
    head = b"judgment Eq(a : Type in, b : Type out)"
    spread = b"""judgment Eq(
    a : Type in,  # the source (a type)
    b : Type out,
)"""
    source = PREMISE.source.replace(head, b"#! Equal types.\n" + spread)
    migrated = _migrate(tmp_path, {"m.qvr": source})["m.qvr"]
    assert migrated == source.replace(spread, spread + b" [budget=201]")
    loads(migrated.decode())


def test_a_judgment_searched_from_another_file_states_its_budget(
    tmp_path: Path,
) -> None:
    """The declaring file is rewritten though it searches nothing itself."""
    marker = b"\nobject Word"
    head, rest = REDEX.source.split(marker)
    library = head.replace(b" [lexicon=G]", b"").replace(
        b"syntax Lambda", b"export syntax Lambda"
    )
    library = library.replace(b"judgment Ty", b"export judgment Ty")
    client = (
        b"import language as L\n"
        + marker
        + rest.replace(
            b"    lexicon\n",
            b"    semantics L.Ty\n        NP => O\n        S => O\n    lexicon\n",
        )
    )
    migrated = _migrate(tmp_path, {"language.qvr": library, "client.qvr": client})
    assert migrated["client.qvr"] == client
    assert migrated["language.qvr"] == library.replace(b"out)", b"out) [budget=201]")
