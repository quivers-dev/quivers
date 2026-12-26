"""Read the release's fixtures in the contexts used by their tests."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

_MODULES = Path("tests/fixtures/modules")


def fixture_root(file: Path) -> Path | None:
    """The explicit search root of a loose module fixture, when applicable."""
    for directory in file.parents:
        if directory.parts[-len(_MODULES.parts) :] == _MODULES.parts:
            return directory
    return None


def assemble_fragments(root: Path) -> None:
    """Construct the projection module as test_layers_projection does.

    Run only on the exported revision. The join remains a test in its own
    right, while the rows fragment has no standalone meaning.
    """
    fixtures = root / "tests/experiments/fixtures"
    join = fixtures / "annotation-join.qvr"
    rows = fixtures / "annotation-model-rows.qvr"
    if rows.is_file() and join.is_file():
        rows.write_bytes(join.read_bytes() + b"\n" + rows.read_bytes())


def migration_units(
    units: Sequence[tuple[str, ...]], selected: Sequence[tuple[str, ...]]
) -> list[tuple[str, ...]]:
    """Include the modules needed by a shard's explicitly rooted examples.

    The release pins a count per shard. Keep each comparison on its original
    shard, staging the fixture's imports alongside it for migration and replay.
    """
    related = [
        unit
        for unit in units
        if any(Path(file).is_relative_to(_MODULES) for file in unit)
    ]
    if not any(unit in related for unit in selected):
        return list(selected)
    merged = tuple(file for unit in related for file in unit)
    return [unit for unit in selected if unit not in related] + [merged]
