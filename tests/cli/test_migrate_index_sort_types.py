"""The hop keeps an axis over an index sort, and a name with two readings is refused.

The compared values were recorded by running the same sources with the
published ``quivers`` 0.97.0 package.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, IdentityProbe, tree_signature
from quivers.cli.migrations._unit import MigrationUnit
from quivers.cli.migrations.v0_97_0_to_v0_98_0.index_sort_types import FEATURE
from quivers.dsl import loads
from tests.cli._migration_support import parse_at

_RECORDED = json.loads(
    (
        Path(__file__).resolve().parent
        / "fixtures/released-v0.97.0/index-sort-axes.json"
    ).read_text(encoding="utf-8")
)


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_an_axis_over_an_index_sort_keeps_its_source(probe: IdentityProbe) -> None:
    """Migrate the axes and selections unchanged, tree for tree.

    Parameters
    ----------
    probe
        The released source.
    """
    assert hop.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(hop.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(hop.TARGET_REVISION, probe.source))


def test_an_axis_computation_keeps_its_released_value() -> None:
    assert _RECORDED["package"] == "quivers 0.97.0"
    released = _RECORDED["axis"]
    migrated = hop.migrate(released["source"].encode()).decode()
    value = loads(migrated).run("main").value
    assert isinstance(value, torch.Tensor)
    assert value.item() == released["value"]


def test_an_observed_program_keeps_its_released_value_and_density() -> None:
    released = _RECORDED["program"]
    migrated = hop.migrate(released["source"].encode()).decode()
    result = loads(migrated).run("p", data={"y": 0.5}, seed=0)
    assert isinstance(result.value, torch.Tensor)
    assert result.value.item() == released["value"]
    assert result.log_joint is not None
    assert result.log_joint.item() == released["log_joint"]


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_a_name_with_two_readings_is_refused_where_written(cut: Cut) -> None:
    """Refuse the bare name, whose released reading was settled by precedence.

    Parameters
    ----------
    cut
        The released source and its expected diagnostic.
    """
    with pytest.raises(MigrationError) as caught:
        hop.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}: " in message
    assert cut.replacement in message


def test_an_imported_sort_leaves_a_name_of_the_file_to_its_family(
    tmp_path: Path,
) -> None:
    """A sort of another file does not compete with the file's own family."""
    head, body = FEATURE.cuts[0].source.split(b"\n\n", 1)
    files = (
        (str(tmp_path / "sorts.qvr"), b"export " + head + b"\n"),
        (str(tmp_path / "reader.qvr"), b"import sorts (Dir)\n\n" + body),
    )
    migrated = hop.migrate_unit(MigrationUnit.of(files))
    assert [item.source for item in migrated.files] == [text for _, text in files]


def test_a_shared_name_the_compiler_can_tell_apart_is_kept() -> None:
    """The gate only asks the compiler, which reads the qualified name."""
    ambiguous = FEATURE.cuts[0].source
    qualified = ambiguous.replace(b"let m = Fwd", b"let m = Mode.Fwd")
    assert qualified != ambiguous
    assert hop.migrate(qualified) == qualified
