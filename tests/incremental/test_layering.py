"""The language layer never loads the incremental or command-line layers.

`quivers.incremental` re-exports its pipeline, identity, fit cache, and
migration gate, which import `quivers.dsl` and `quivers.cli.migrations`. Were
`quivers.dsl` to load either layer while it initializes, importing
`quivers.incremental` first would cycle; each check runs in a fresh
interpreter so no earlier import hides one.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest

import quivers

SOURCE = Path(quivers.__file__).resolve().parents[1]

PACKAGES = (
    "quivers.incremental",
    "quivers.cli",
    "quivers.cli.migrations",
    "quivers.dsl",
    "quivers.dsl.meta",
    "quivers.testing",
)


def _fresh(code: str) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ, PYTHONPATH=str(SOURCE))
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )


def test_the_language_layer_loads_neither_upper_layer() -> None:
    completed = _fresh(
        "import sys, quivers.dsl\n"
        "print(sorted(name for name in sys.modules\n"
        "    if name.startswith(('quivers.incremental', 'quivers.cli'))))"
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[]"


def test_the_grammar_manifest_is_a_leaf() -> None:
    completed = _fresh(
        "import sys, quivers._grammar_manifest\n"
        "print(sorted(name for name in sys.modules\n"
        "    if name.startswith(('quivers.incremental', 'quivers.cli'))))"
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[]"


@pytest.mark.parametrize("package", PACKAGES)
def test_each_package_imports_first_in_a_fresh_interpreter(package: str) -> None:
    completed = _fresh(f"import {package}")
    assert completed.returncode == 0, completed.stderr


def _module_imports(path: Path) -> set[str]:
    """The modules a source file imports at its top level.

    Parameters
    ----------
    path : Path
        The source file.

    Returns
    -------
    set[str]
        The imported modules, ``from M import n`` read as both ``M`` and
        ``M.n``.
    """
    found: set[str] = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def _source_of(module: str) -> Path | None:
    """The source file of a Quivers module, if it has one.

    Parameters
    ----------
    module : str
        A dotted module name.

    Returns
    -------
    Path | None
        Its ``.py`` file or package ``__init__.py``.
    """
    relative = Path(*module.split("."))
    for candidate in (
        SOURCE / relative.with_suffix(".py"),
        SOURCE / relative / "__init__.py",
    ):
        if candidate.is_file():
            return candidate
    return None


def test_the_structural_substrate_imports_no_engine() -> None:
    """`quivers.structural` stays below the agenda engine that imports it.

    `quivers.qiec.rules` and `quivers.stochastic.agenda` read signatures
    from `quivers.structural`, so nothing the package's ``__init__`` loads,
    followed through the package's own modules, may import the engine or
    the theories built on it (`quivers.structural.theories`), which would
    cycle back through the kernel.
    """
    seen: set[str] = set()
    pending = ["quivers.structural"]
    upward: list[tuple[str, str]] = []
    while pending:
        module = pending.pop()
        if module in seen:
            continue
        seen.add(module)
        path = _source_of(module)
        if path is None:
            continue
        for imported in _module_imports(path):
            if imported.startswith(
                ("quivers.stochastic", "quivers.structural.theories")
            ):
                upward.append((module, imported))
            elif imported.startswith("quivers.structural"):
                pending.append(imported)
    assert not upward, upward


@pytest.mark.parametrize(
    "module",
    [
        "quivers.qiec.rules",
        "quivers.stochastic.agenda",
        "quivers.structural.signature",
        "quivers.structural.theories",
        "quivers.structural.theories.judgments",
    ],
)
def test_each_side_of_the_engine_imports_first(module: str) -> None:
    completed = _fresh(f"import {module}")
    assert completed.returncode == 0, completed.stderr
