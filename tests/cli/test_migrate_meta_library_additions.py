"""A declaration that takes a name the meta library adds is refused.

The hop refuses it at the declaration, as the compiler does, and leaves every
other released source as written.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import v0_98_0_to_v0_99_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, Feature, IdentityProbe
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_98_0_to_v0_99_0.meta_library_names import (
    GAINED_COMPUTATIONS,
    GAINED_FAMILIES,
)
from quivers.dsl import loads
from quivers.dsl.meta.library import meta_library
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_RELEASED_NAMES = (
    Path(__file__).resolve().parent / "fixtures/released-v0.98.0/meta-library-names.txt"
)


def _feature(name: str) -> Feature:
    """The hop's feature of a name."""
    (found,) = (feature for feature in hop.FEATURES if feature.name == name)
    return found


def _migrated(tmp_path: Path, source: bytes) -> bytes:
    """One file migrated in a unit of its own."""
    path = tmp_path / "file.qvr"
    path.write_bytes(source)
    result = hop.migrate_unit(MigrationUnit.of(((str(path), source),)))
    (file,) = result.files
    return file.source


@pytest.mark.parametrize(
    "probe",
    [
        *_feature("meta_library_names").probes,
    ],
    ids=lambda probe: probe.name,
)
def test_a_released_source_is_unchanged_and_compiles(
    tmp_path: Path, probe: IdentityProbe
) -> None:
    assert _migrated(tmp_path, probe.source) == probe.source
    loads(probe.source.decode())


@pytest.mark.parametrize(
    "cut", _feature("meta_library_names").cuts, ids=lambda cut: cut.name
)
def test_a_new_library_name_is_refused_at_its_declaration(
    tmp_path: Path, cut: Cut
) -> None:
    with pytest.raises(QiecDiagnosticError, match="qiec-meta-name") as compiled:
        loads(cut.source.decode())
    assert f":{cut.line}:{cut.column - 1}:" in str(compiled.value)
    with pytest.raises(MigrationError) as refused:
        _migrated(tmp_path, cut.source)
    assert f"line {cut.line}, column {cut.column}: " in str(refused.value)
    assert cut.replacement in str(refused.value)


def test_the_hop_lists_every_name_the_library_gained() -> None:
    """The names are the library's now, less those of the released library.

    The fixture's first line names the commit of the release, and the rest
    is the output of::

        for f in prelude rules deriving ornaments; do
            git show v0.98.0:src/quivers/dsl/meta/$f.qvr
        done | python -c 'import sys
        from quivers.dsl import parse
        from quivers.dsl.meta.library import declared_names
        print(*sorted({name for statement in parse(sys.stdin.buffer.read()).statements
            for name in declared_names(statement)}), sep="\\n")'
    """
    commit, *names = _RELEASED_NAMES.read_text().splitlines()
    assert commit.startswith("# ")
    assert names == sorted(set(names)) and "apply_instance" in names
    gained = meta_library().names - set(names)
    assert gained == {*GAINED_FAMILIES, *GAINED_COMPUTATIONS}
