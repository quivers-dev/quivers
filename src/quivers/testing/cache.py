"""Content hashes of tests and of the code they test, and the pass cache.

The code a test checks is identified by its content: `code_digest` is the
module digest of [`module_hashes`][quivers.qiec.content_hash.module_hashes]
over the checked module's own declarations, which is invariant under
renaming, reordering, and reformatting, and never includes a test (tests are
not part of `Module.statements`, and the computations the runner adds to
type a property's variables are left out). A test is identified by its own
content: `declaration_digest` hashes a test declaration's structure, its
source positions excluded, under the same digest
([`tagged_digest`][quivers.qiec.content_hash.tagged_digest]). Editing a test
thus leaves the code's hash unchanged, and editing the code leaves every
test's hash unchanged.

`ResultCache` remembers each pass under the pair of hashes, the test's
settings, and the engine that ran it
([`engine_identity`][quivers.incremental.engine.engine_identity]): a test whose
content, code, and settings are unchanged since it last passed under the same
engine is not run again. A failure is never cached.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from quivers.dsl.ast_nodes.testing import TestDecl
from quivers._engine_files import store_usable
from quivers.incremental.engine import engine_identity
from quivers.qiec.content_hash import (
    CoreJson,
    content_digest,
    module_hashes,
    tagged_digest,
)
from quivers.qiec.module import QiecModule

_POSITIONS = frozenset({"line", "col", "flat_line"})
"""The keys that locate a node and are not part of its content."""

RUNNER_PREFIX = "__test_binders_"
"""The name prefix of the computations the runner adds to a checked module
to type a property's variables."""

CACHE_REVISION = "2"
"""The revision of the runner's semantics; a cached pass from another is
not trusted."""


def _strip(data: CoreJson) -> CoreJson:
    """Drop source positions from dumped AST data.

    Parameters
    ----------
    data : CoreJson
        The dump.

    Returns
    -------
    CoreJson
        The same data without ``line`` and ``col`` keys.
    """
    if isinstance(data, dict):
        return {
            key: _strip(value) for key, value in data.items() if key not in _POSITIONS
        }
    if isinstance(data, list):
        return [_strip(item) for item in data]
    return data


def declaration_digest(test: TestDecl) -> str:
    """The content hash of one test declaration.

    Parameters
    ----------
    test : TestDecl
        The declaration.

    Returns
    -------
    str
        The digest of its kind, title, body, variables, options, subject and
        doc comment, its source positions excluded.
    """
    return tagged_digest("test", _strip(json.loads(test.model_dump_json())))


def code_digest(module: QiecModule) -> str:
    """The content hash of a checked module's code.

    Parameters
    ----------
    module : QiecModule
        The checked module, possibly with the runner's binder computations.

    Returns
    -------
    str
        The digest of the multiset of its declarations' kinds and content
        hashes, the runner's computations left out.
    """
    hashes = module_hashes(module)
    form: list[CoreJson] = [
        [identity.kind, identity.hash]
        for identity in sorted(
            hashes.declarations, key=lambda identity: (identity.kind, identity.hash)
        )
        if not identity.name.startswith(RUNNER_PREFIX)
    ]
    return tagged_digest("module", form)


class ResultCache:
    """Passes remembered by content hash, one small file per pass.

    Parameters
    ----------
    root : Path | None
        The directory; ``$XDG_CACHE_HOME/quivers/tests`` (or
        ``~/.cache/quivers/tests``) when ``None``.
    engine : str | None
        The digest of the engine that runs the tests; `engine_identity` when
        ``None``. A pass under another engine is not found.
    """

    def __init__(self, root: Path | None = None, engine: str | None = None) -> None:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        self.root = root if root is not None else base / "quivers" / "tests"
        self.engine = engine_identity() if engine is None else engine

    def _path(self, test: str, module: str, settings: str) -> Path:
        """The file a pass is recorded in.

        Parameters
        ----------
        test : str
            The test's hash.
        module : str
            The code's hash.
        settings : str
            The test's settings, serialized.

        Returns
        -------
        Path
            The file.
        """
        key = content_digest(
            "\0".join((CACHE_REVISION, self.engine, test, module, settings)).encode(
                "utf-8"
            )
        )
        return self.root / key[:2] / f"{key}.pass"

    def passed(self, test: str, module: str, settings: str) -> bool:
        """Whether this test passed against this code with these settings.

        Parameters
        ----------
        test : str
            The test's hash.
        module : str
            The code's hash.
        settings : str
            The test's settings, serialized.

        Returns
        -------
        bool
            Whether a pass is recorded, and this process runs the engine it was
            recorded for.
        """
        path = self._path(test, module, settings)
        return path.is_file() and store_usable("read test-pass")

    def record(self, test: str, module: str, settings: str) -> None:
        """Remember a pass, unless this process's code may differ from its engine.

        Parameters
        ----------
        test : str
            The test's hash.
        module : str
            The code's hash.
        settings : str
            The test's settings, serialized.
        """
        if not store_usable("write test-pass"):
            return
        path = self._path(test, module, settings)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{test}\n{module}\n")


__all__ = [
    "CACHE_REVISION",
    "RUNNER_PREFIX",
    "ResultCache",
    "code_digest",
    "declaration_digest",
]
