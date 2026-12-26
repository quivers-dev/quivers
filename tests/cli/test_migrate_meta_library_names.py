"""The hop refuses a declaration that takes a new name of the meta library."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, migrate_unit_with
from quivers.cli.migrations._unit import FileMigrationError, MigrationUnit
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from tests.cli._release_0_98_support import feature

FAMILY = "family RuleSet : Type\n    constructor Rules : Int -> RuleSet\n"
DERIVING = "\nfamily Color : Type deriving (Fold)\n    constructor Red : Color\n"


def _migrated(tmp_path: Path, files: dict[str, str]) -> dict[str, str]:
    """Migrate the files of one directory together."""
    for name, source in files.items():
        (tmp_path / name).write_text(source, encoding="utf-8")
    result = migrate_unit_with(
        hop.FEATURES,
        MigrationUnit.of(
            tuple(
                (str(tmp_path / name), source.encode())
                for name, source in files.items()
            )
        ),
        source_revision=hop.SOURCE_REVISION,
        target_revision=hop.TARGET_REVISION,
    )
    return {Path(file.path).name: file.source.decode() for file in result.files}


@pytest.mark.parametrize(
    "cut",
    feature("meta_library_names").cuts,
    ids=[cut.name for cut in feature("meta_library_names").cuts],
)
def test_a_clash_the_compiler_refuses_is_refused_at_the_declaration(
    tmp_path: Path, cut: Cut
) -> None:
    source = cut.source.decode()
    with pytest.raises(QiecDiagnosticError, match="qiec-meta-name") as compiled:
        loads(source)
    assert f":{cut.line}:{cut.column - 1}:" in str(compiled.value)
    with pytest.raises(MigrationError) as refused:
        _migrated(tmp_path, {"clash.qvr": source})
    assert f"line {cut.line}, column {cut.column}: " in str(refused.value)
    assert cut.replacement in str(refused.value)


def test_a_constructor_named_like_a_computed_condition_is_refused(
    tmp_path: Path,
) -> None:
    source = (
        "family Mine : Type\n    constructor RuleComputed : Int -> Mine\n" + DERIVING
    )
    with pytest.raises(QiecDiagnosticError, match="qiec-meta-name"):
        loads(source)
    with pytest.raises(MigrationError, match="'RuleComputed'"):
        _migrated(tmp_path, {"clash.qvr": source})


@pytest.mark.parametrize(
    "source",
    [probe.source.decode() for probe in feature("meta_library_names").probes]
    + [
        "module Mine\n    family RuleSet : Type\n"
        "        constructor Rules : Int -> RuleSet\n" + DERIVING
    ],
    ids=["no-meta-phase", "run-time-computation", "module-body"],
)
def test_a_name_the_library_does_not_meet_stays(tmp_path: Path, source: str) -> None:
    assert _migrated(tmp_path, {"kept.qvr": source}) == {"kept.qvr": source}
    loads(source)


def test_an_imported_module_with_a_meta_phase_brings_the_library(
    tmp_path: Path,
) -> None:
    files = {"Lib.qvr": DERIVING, "Main.qvr": "import Lib\n\n" + FAMILY}
    with pytest.raises(QiecDiagnosticError, match="qiec-meta-name"):
        loads(files["Main.qvr"], modules={"Lib": DERIVING})
    with pytest.raises(FileMigrationError, match="line 3, column 1: 'RuleSet'") as (
        refused
    ):
        _migrated(tmp_path, files)
    assert Path(refused.value.path).name == "Main.qvr"


def test_a_clashing_name_of_an_imported_module_stays(tmp_path: Path) -> None:
    files = {"Lib.qvr": FAMILY, "Main.qvr": "import Lib\n" + DERIVING}
    assert _migrated(tmp_path, files) == files
    loads(files["Main.qvr"], modules={"Lib": FAMILY})
