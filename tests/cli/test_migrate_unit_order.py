"""A run migrates each unit once, whatever reads it.

A unit that reads units not yet migrated waits for them, and migrating one
of those can migrate others of them. A finished unit is migrated again only
under a new fact about one of its files.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from quivers.cli.migrate import _migrate_all, _walk_inputs
from quivers.cli.migrations import compose_unit_migration
from quivers.cli.migrations._unit import MigrationUnit, UnitMigration


def _module(name: str, imports: tuple[str, ...]) -> str:
    """A literate module that adds one to the sum of the modules it imports."""
    head = "".join(f"import {item} as {item.upper()}\n" for item in imports)
    lets = "".join(
        f"    let from_{item} <- {item.upper()}.{item}()\n" for item in imports
    )
    total = " + ".join(("1.0", *(f"from_{item}" for item in imports)))
    return (
        f"---\ntitle: {name}\n---\n\nA module.\n\n```qvr\n{head}"
        f"export define {name}() : Real !{{}} =\n{lets}    return {total}\n```\n"
    )


def _completed(
    folder: Path, modules: dict[str, tuple[str, ...]]
) -> tuple[Counter[str], dict[str, str]]:
    """Migrate modules in one run, each a unit, counting completed migrations.

    Parameters
    ----------
    folder : Path
        Where the modules are written, each a page and so a unit of its own.
    modules : dict[str, tuple[str, ...]]
        Each module's name and the modules it imports, in the order the run
        is given them.

    Returns
    -------
    tuple[Counter[str], dict[str, str]]
        How often each module's migration completed, and its migrated text.
    """
    for name, imports in modules.items():
        (folder / f"{name}.qvr.md").write_text(_module(name, imports), encoding="utf-8")
    compose = compose_unit_migration("v0.98.0", "HEAD")
    completed: Counter[str] = Counter()

    def migrate(unit: MigrationUnit) -> UnitMigration:
        result = compose(unit)
        (page,) = unit.files
        completed[Path(page.path).name.partition(".")[0]] += 1
        return result

    inputs = _walk_inputs(str(folder / f"{name}.qvr.md") for name in modules)
    migrated, _notes = _migrate_all(
        inputs,
        {item.source: item.source.read_bytes() for item in inputs},
        migrate,
        (str(folder),),
    )
    return completed, {
        path.name.partition(".")[0]: data.decode() for path, data in migrated.items()
    }


_SHARED = {"a": ("b", "c"), "b": ("c",), "c": ()}
"""``a`` waits for ``b`` and ``c``, and ``b`` is migrated after ``c``."""

_CHAIN = {f"m{place}": (f"m{place + 1}",) for place in range(7)} | {"m7": ()}
"""Eight modules, each importing the next."""


@pytest.mark.parametrize("modules", [_SHARED, _CHAIN], ids=["shared", "chain"])
def test_each_unit_is_migrated_once(
    tmp_path: Path, modules: dict[str, tuple[str, ...]]
) -> None:
    completed, migrated = _completed(tmp_path, modules)
    assert completed == dict.fromkeys(modules, 1)
    assert migrated == {
        name: _module(name, imports) for name, imports in modules.items()
    }
