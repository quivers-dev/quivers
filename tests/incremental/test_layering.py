"""The language layer never loads the incremental or command-line layers.

`quivers.incremental` re-exports its pipeline, identity, fit cache, and
migration gate, which import `quivers.dsl` and `quivers.cli.migrations`. Were
`quivers.dsl` to load either layer while it initializes, importing
`quivers.incremental` first would cycle; each check runs in a fresh
interpreter so no earlier import hides one.
"""

from __future__ import annotations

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
