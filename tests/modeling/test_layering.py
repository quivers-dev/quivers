"""The modeling layer imports nothing from the layers built on it.

`quivers.cli` and `quivers.incremental` both import `quivers.modeling`; a
fit reads a project's kept lowerings through the `ProgramLowerings` a
command installs, never by importing those layers.
"""

from __future__ import annotations

import ast
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_ABOVE = ("quivers.cli", "quivers.incremental")


def _upward_imports(path: Path) -> list[str]:
    """The imports of a higher layer in a source file, wherever they sit.

    Parameters
    ----------
    path : Path
        A Python source file.

    Returns
    -------
    list of str
        Each import of `quivers.cli` or `quivers.incremental`, or of a module
        inside them, as ``file:line module``.
    """
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules = [node.module]
        else:
            continue
        for module in modules:
            if any(module == top or module.startswith(top + ".") for top in _ABOVE):
                found.append(f"{path.name}:{node.lineno} {module}")
    return found


def test_modeling_imports_neither_cli_nor_incremental() -> None:
    package = _ROOT / "src" / "quivers" / "modeling"
    found = [
        site for path in sorted(package.rglob("*.py")) for site in _upward_imports(path)
    ]
    assert found == []


def test_the_scan_sees_an_import_inside_a_function(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    source.write_text(
        "import quivers.modeling\n"
        "import quivers.cli.run as run\n"
        "def f():\n"
        "    from quivers.incremental.engine import engine_identity\n"
        "    from quivers.incremental_extra import x\n",
        encoding="utf-8",
    )
    assert _upward_imports(source) == [
        "module.py:2 quivers.cli.run",
        "module.py:4 quivers.incremental.engine",
    ]
