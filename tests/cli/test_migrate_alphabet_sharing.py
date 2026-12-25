"""Released sharing constraints migrate unchanged; ``with alphabet`` is new."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import IdentityProbe, migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.alphabet_sharing import FEATURE

_ALPHABET_CONSTRAINT = b"""signature Kernel
    alphabet Input

signature Task
    alphabet Input

module Run(K : Kernel, T : Task with alphabet Input = K.Input)
    export object Seen : K.Input
"""


def _migrate(path: Path, source: bytes) -> bytes:
    """Migrate one file over the hop."""
    path.write_bytes(source)
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(((str(path), source),)),
        source_revision="v0.97.0",
        target_revision="HEAD",
    )
    return result.files[0].source


@pytest.mark.parametrize("probe", FEATURE.probes, ids=lambda probe: probe.name)
def test_a_released_sharing_constraint_migrates_unchanged(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    """Each probe checks under v0.97.0's ``qvr check`` and at HEAD."""
    assert _migrate(tmp_path / "sharing.qvr", probe.source) == probe.source


def test_an_alphabet_constraint_is_not_a_released_source(tmp_path: Path) -> None:
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "sharing.qvr", _ALPHABET_CONSTRAINT)
    message = str(caught.value)
    assert message.startswith("source does not parse under v0.97.0: ")
    assert " at line 7, column " in message


def test_the_row_rewrites_nothing_and_adds_no_keyword() -> None:
    assert not FEATURE.rewrites
    assert not FEATURE.keywords
