"""Canonical-fixed-point tests for the ``.qvr`` source emitter.

Every ``.qvr`` file in the repo corpus and every compiled fenced
```qvr block in the docs is pushed through ``parse -> emit -> parse ->
emit``. The second parse must succeed and the two emitted texts must
be byte-identical: ``module_to_source`` is a canonical fixed point of
the parse/emit pair.

Run with::

    pytest tests/test_emit_roundtrip.py

QVR corpus
----------

* ``docs/examples/source/**/*.qvr``
* ``tests/benchmarks/models/**/*.qvr``
* ``regression.qvr`` at the repo root

Doc blocks
----------

The round-trip suite uses the source collected by ``tests/test_doc_blocks.py``.
Illustrative fragments are excluded, cumulative blocks are joined, and
source includes are expanded before parsing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import parse
from quivers.dsl.emit import module_to_source
from quivers.incremental.migration_gate import corpus_files
from tests.test_doc_blocks import _QVR_BLOCKS

_REPO_ROOT = Path(__file__).resolve().parent.parent
_QVR_ROOTS = (
    _REPO_ROOT / "docs" / "examples" / "source",
    _REPO_ROOT / "tests" / "benchmarks" / "models",
)
_QVR_FILES = (_REPO_ROOT / "regression.qvr",)


def _collect_qvr_files() -> list[Path]:
    files = list(corpus_files(str(root) for root in _QVR_ROOTS))
    files.extend(f for f in _QVR_FILES if f.is_file())
    return files


_CORPUS_FILES = _collect_qvr_files()


def _assert_roundtrip(source: str) -> None:
    """parse -> emit -> parse -> emit; the second parse must succeed
    and the two emitted texts must be byte-identical."""
    first = module_to_source(parse(source))
    second = module_to_source(parse(first))
    assert second == first


@pytest.mark.parametrize(
    "path",
    _CORPUS_FILES,
    ids=[str(p.relative_to(_REPO_ROOT)) for p in _CORPUS_FILES],
)
def test_qvr_file_roundtrip(path: Path) -> None:
    _assert_roundtrip(path.read_text())


@pytest.mark.parametrize(
    "source",
    [source for _, _, _, source in _QVR_BLOCKS],
    ids=[f"{path}:blk{index}" for path, index, _, _ in _QVR_BLOCKS],
)
def test_qvr_doc_block_roundtrip(source: str) -> None:
    _assert_roundtrip(source)
