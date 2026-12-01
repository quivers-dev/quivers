"""Content hashes of tests and of the code they test, and the pass cache.

A test is identified by its own content, and the code it checks by the
content of the module's code alone: `module_digest` hashes the module's
statements and never its tests (`Module.tests`), so adding, editing, or
removing a test leaves the code's hash unchanged, while `declaration_digest`
hashes one test declaration. Both hash the declarations' structure and
ignore where they sit in the file, so moving a declaration or reformatting
around it changes neither.

`ResultCache` remembers each pass under the pair of hashes and the test's
settings: a test whose content, module code, and settings are unchanged
since it last passed is not run again. A failure is never cached.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import didactic.api as dx

from quivers.dsl.ast_nodes import Module
from quivers.dsl.ast_nodes.testing import TestDecl

type Json = str | int | float | bool | None | list["Json"] | dict[str, "Json"]
"""JSON data."""

_POSITIONS = frozenset({"line", "col"})
"""The keys that locate a node and are not part of its content."""

CACHE_REVISION = "1"
"""The revision of the runner's semantics; a cached pass from another is
not trusted."""


def _strip(data: Json) -> Json:
    """Drop source positions from dumped AST data.

    Parameters
    ----------
    data : Json
        The dump.

    Returns
    -------
    Json
        The same data without ``line`` and ``col`` keys.
    """
    if isinstance(data, dict):
        return {
            key: _strip(value) for key, value in data.items() if key not in _POSITIONS
        }
    if isinstance(data, list):
        return [_strip(item) for item in data]
    return data


def content_digest(node: dx.Model) -> str:
    """The SHA-256 of an AST node's content, positions excluded.

    Parameters
    ----------
    node : dx.Model
        The node.

    Returns
    -------
    str
        The hex digest of its canonical JSON with sorted keys.
    """
    data = _strip(json.loads(node.model_dump_json()))
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def module_digest(module: Module) -> str:
    """The content hash of a module's code, its tests excluded.

    Parameters
    ----------
    module : Module
        The parsed module.

    Returns
    -------
    str
        The hash of its statements.
    """
    return content_digest(Module(statements=module.statements))


def declaration_digest(test: TestDecl) -> str:
    """The content hash of one test declaration.

    Parameters
    ----------
    test : TestDecl
        The declaration.

    Returns
    -------
    str
        The hash of its kind, title, body, variables, options, subject and
        doc comment.
    """
    return content_digest(test)


class ResultCache:
    """Passes remembered by content hash, one small file per pass.

    Parameters
    ----------
    root : Path | None
        The directory; ``$XDG_CACHE_HOME/quivers/tests`` (or
        ``~/.cache/quivers/tests``) when ``None``.
    """

    def __init__(self, root: Path | None = None) -> None:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        self.root = root if root is not None else base / "quivers" / "tests"

    def _path(self, test: str, module: str, settings: str) -> Path:
        """The file a pass is recorded in.

        Parameters
        ----------
        test : str
            The test's hash.
        module : str
            The module code's hash.
        settings : str
            The test's settings, serialized.

        Returns
        -------
        Path
            The file.
        """
        key = hashlib.sha256(
            "\0".join((CACHE_REVISION, test, module, settings)).encode("utf-8")
        ).hexdigest()
        return self.root / key[:2] / f"{key}.pass"

    def passed(self, test: str, module: str, settings: str) -> bool:
        """Whether this test passed against this code with these settings.

        Parameters
        ----------
        test : str
            The test's hash.
        module : str
            The module code's hash.
        settings : str
            The test's settings, serialized.

        Returns
        -------
        bool
            Whether a pass is recorded.
        """
        return self._path(test, module, settings).is_file()

    def record(self, test: str, module: str, settings: str) -> None:
        """Remember a pass.

        Parameters
        ----------
        test : str
            The test's hash.
        module : str
            The module code's hash.
        settings : str
            The test's settings, serialized.
        """
        path = self._path(test, module, settings)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{test}\n{module}\n")


__all__ = [
    "CACHE_REVISION",
    "ResultCache",
    "content_digest",
    "module_digest",
    "declaration_digest",
]
