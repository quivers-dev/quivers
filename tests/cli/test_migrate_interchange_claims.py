"""The 0.98.0 hop refuses an interchange claim the compiler now refuses."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, Feature, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.interchange_claims import FEATURE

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


def test_a_decided_claim_migrates_unchanged(tmp_path: Path) -> None:
    (probe,) = FEATURE.probes
    assert _migrate(tmp_path / "decided.qvr", probe.source) == probe.source


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_a_claim_the_compiler_refuses_is_refused_at_the_claim(
    tmp_path: Path, cut: Cut
) -> None:
    """Refuse the claim, quoting the compiler and naming what to write.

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
    assert "an interchange claim is now decided when its module compiles" in message
    assert "[qiec-effect-interchange]" in message
    assert cut.replacement in message


def test_an_undecided_claim_names_the_assumed_spelling(tmp_path: Path) -> None:
    cut = _CUTS["undecided-interchange"]
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "undecided.qvr", cut.source)
    message = str(caught.value)
    assert "the finite method cannot decide this one" in message
    assert "interchange sides change a handler installation" in message
    assert message.endswith(
        "make it a claim the method decides, or state it as an axiom by writing "
        "`effect_law independent_cells [interchange=[cells_lr, cells_rl], assumed]`"
    )


def test_a_refuted_claim_is_not_offered_assumed(tmp_path: Path) -> None:
    cut = _CUTS["refuted-interchange"]
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "refuted.qvr", cut.source)
    message = str(caught.value)
    assert "the compiler refuses this one even when it is assumed" in message
    assert "is refuted: FiniteLawCounterexample(arguments=(False,)" in message
    assert message.endswith(
        "`assumed` admits only a claim the method cannot decide: correct the "
        "claim or remove it"
    )
    assert "state it as an axiom" not in message


def test_a_claim_in_a_file_that_does_not_check_is_refused_as_unread(
    tmp_path: Path,
) -> None:
    (probe,) = FEATURE.probes
    source = probe.source.replace(
        b"define cells_lr(a : Bool, b : Bool, new : Bool) : Bool !{} =",
        b"define cells_lr(a : Bool, b : Bool, new : Bool) : Real !{} =",
    )
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "unread.qvr", source)
    message = str(caught.value)
    assert "line 74, column 1: the hop reads whether each interchange claim" in message
    assert "and the program does not check:" in message


def test_without_the_row_an_undecided_claim_would_migrate(tmp_path: Path) -> None:
    """The row, and nothing else in the hop, refuses the undecided claim."""
    cut = _CUTS["undecided-interchange"]
    others = tuple(item for item in hop.FEATURES if item.name != FEATURE.name)
    assert _migrate(tmp_path / "unrefused.qvr", cut.source, others) == cut.source


def test_the_row_rewrites_nothing() -> None:
    assert not FEATURE.rewrites
    assert FEATURE.semantic == ""
    assert not FEATURE.keywords
