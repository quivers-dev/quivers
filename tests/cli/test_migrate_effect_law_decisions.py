"""The hop refuses an effect law the compiler now refuses."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, Feature, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.effect_law_decisions import FEATURE

_CUTS = {cut.name: cut for cut in FEATURE.cuts}


def _migrate(
    path: Path, source: bytes, features: tuple[Feature, ...] = hop.FEATURES
) -> bytes:
    path.write_bytes(source)
    unit = MigrationUnit.of(((str(path), source),))
    result = migrate_unit_with(
        features, unit, source_revision="v0.97.0", target_revision="HEAD"
    )
    return result.files[0].source


_PROBES = {probe.name: probe for probe in FEATURE.probes}


@pytest.mark.parametrize("name", sorted(_PROBES), ids=sorted(_PROBES))
def test_a_decided_or_assumed_law_migrates_unchanged(tmp_path: Path, name: str) -> None:
    probe = _PROBES[name]
    assert _migrate(tmp_path / f"{name.replace('-', '_')}.qvr", probe.source) == (
        probe.source
    )


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_a_law_the_compiler_refuses_is_refused_at_the_law(
    tmp_path: Path, cut: Cut
) -> None:
    """Refuse the law, quoting the compiler and naming what to write.

    Parameters
    ----------
    tmp_path
        A directory for the file.
    cut
        The released source and its expected diagnostic.
    """
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / f"{cut.name.replace('-', '_')}.qvr", cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert "is now decided when its module compiles" in message
    kind = "interchange" if cut.name.endswith("interchange") else "law"
    assert f"[qiec-effect-{kind}]" in message
    assert cut.replacement in message


def test_an_undecided_interchange_names_the_assumed_spelling(tmp_path: Path) -> None:
    cut = _CUTS["undecided-interchange"]
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "undecided.qvr", cut.source)
    message = str(caught.value)
    assert "line 74, column 1: a handler interchange is now decided" in message
    assert "its method cannot decide this one" in message
    assert "interchange sides change a handler installation" in message
    assert message.endswith(
        "make it a law the method decides, or state it as an axiom by writing "
        "`effect_law independent_cells [interchange=[cells_lr, cells_rl], assumed]`"
    )


def test_an_undecided_law_names_the_assumed_spelling(tmp_path: Path) -> None:
    cut = _CUTS["undecided-law"]
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "undecided_law.qvr", cut.source)
    message = str(caught.value)
    assert "line 42, column 1: an effect law is now decided" in message
    assert "cannot be decided for the listed handler `state`" in message
    assert "positional parameter types" in message
    assert message.endswith(
        "state it as an axiom by writing `effect_law read_after_write "
        "[instance=cell, operations=[write_cell, read_cell], left=write_read, "
        "right=handled_right, handlers=[state], assumed]`"
    )


@pytest.mark.parametrize(
    ("name", "finding"),
    [
        (
            "refuted-interchange",
            "is refuted: FiniteLawCounterexample(arguments=(False,)",
        ),
        (
            "refuted-law",
            "effect law `read_after_write` of instance `cell` is refuted by the "
            "listed handler `constant`",
        ),
    ],
)
def test_a_refuted_law_is_not_offered_assumed(
    tmp_path: Path, name: str, finding: str
) -> None:
    cut = _CUTS[name]
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / f"{name.replace('-', '_')}.qvr", cut.source)
    message = str(caught.value)
    assert "the compiler refuses this one even when it is assumed" in message
    assert finding in message
    assert message.endswith(
        "`assumed` admits only a law the method cannot decide: correct the "
        "law or remove it"
    )
    assert "state it as an axiom" not in message


def test_a_law_in_a_file_that_does_not_check_is_refused_as_unread(
    tmp_path: Path,
) -> None:
    source = _PROBES["decided-interchange"].source.replace(
        b"define cells_lr(a : Bool, b : Bool, new : Bool) : Bool !{} =",
        b"define cells_lr(a : Bool, b : Bool, new : Bool) : Real !{} =",
    )
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "unread.qvr", source)
    message = str(caught.value)
    assert "line 74, column 1: the hop reads whether each effect law" in message
    assert "and the program does not check:" in message


@pytest.mark.parametrize("name", sorted(_CUTS), ids=sorted(_CUTS))
def test_without_the_row_a_refused_law_would_migrate(tmp_path: Path, name: str) -> None:
    """The row, and nothing else in the hop, refuses each law."""
    cut = _CUTS[name]
    others = tuple(item for item in hop.FEATURES if item.name != FEATURE.name)
    path = tmp_path / f"{name.replace('-', '_')}.qvr"
    assert _migrate(path, cut.source, others) == cut.source


def test_the_row_rewrites_nothing() -> None:
    assert not FEATURE.rewrites
    assert FEATURE.semantic == ""
    assert not FEATURE.keywords


@pytest.mark.parametrize("model", ["experiment_parity", "experiment_threshold"])
def test_an_imported_law_is_checked_where_its_handler_is_installed(
    tmp_path: Path, model: str
) -> None:
    modules = Path(__file__).parents[1] / "fixtures" / "effect_modules"
    for name in (
        "discourse.qvr",
        "boolean_worlds.qvr",
        "threshold_worlds.qvr",
        "readouts.qvr",
    ):
        source = (modules / name).read_bytes()
        (tmp_path / name).write_bytes(source.replace(b", assumed]", b"]"))
    path = tmp_path / f"{model}.qvr"
    program = (modules / path.name).read_bytes()
    with pytest.raises(MigrationError, match="imported effect law") as caught:
        _migrate(path, program)
    assert "discourse.qvr" in str(caught.value)
    assert "stable_facts" in str(caught.value)
    assert b"assumed" not in (tmp_path / "discourse.qvr").read_bytes()
    (tmp_path / "discourse.qvr").write_bytes((modules / "discourse.qvr").read_bytes())
    assert _migrate(path, program) == program
