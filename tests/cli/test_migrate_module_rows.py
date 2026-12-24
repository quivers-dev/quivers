"""The 0.98.0 hop's rows for modules: a refused name clash and two extensions."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import migrate_unit_with
from quivers.cli.migrations._unit import MigrationUnit
from tests.cli._release_0_98_support import feature

CLASH = """\
signature Law
    define rate() : Real !{}

module Race
    export define first() : Real !{} =
        return 1.0

record Race {position : Int, total : Real}
"""


def _migrate(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    unit = MigrationUnit.of(((str(path), path.read_bytes()),))
    result = migrate_unit_with(
        hop.FEATURES, unit, source_revision="v0.97.0", target_revision="HEAD"
    )
    return result.files[0].source.decode("utf-8")


def test_a_name_a_module_shares_is_refused_naming_both_declarations(
    tmp_path: Path,
) -> None:
    with pytest.raises(MigrationError) as caught:
        _migrate(tmp_path / "clash.qvr", CLASH)
    # The row's refusal comes first; the rows that read the file's names
    # refuse it too, since its graph does not resolve, and are listed after.
    message = str(caught.value)
    assert message.startswith(
        "line 8, column 7: 'Race' names both a module, declared at line 4, and a "
        "record; the name of a module names nothing else in its scope; rename one "
        "of the two declarations and every use of it instead; and "
    )
    assert "error[module-alias-clash]" in message


def test_distinct_names_migrate_unchanged(tmp_path: Path) -> None:
    text = CLASH.replace("record Race", "record Racing")
    assert _migrate(tmp_path / "distinct.qvr", text) == text


@pytest.mark.parametrize(
    "name", ["module_application_arguments", "family_item_objects"]
)
def test_the_released_form_migrates_unchanged(tmp_path: Path, name: str) -> None:
    (probe,) = feature(name).probes
    text = probe.source.decode("utf-8")
    assert _migrate(tmp_path / f"{name}.qvr", text) == text
