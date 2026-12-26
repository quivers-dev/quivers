"""Migrating migrated text over the hop into this release is the identity.

A file the hop has already rewritten is read again as the CLI reads it:
one that no longer parses at v0.97.0 is left as written, and one that
parses at both revisions goes through every row again and must come back
byte for byte. The sample is the meta library, a standard-library module
whose quoted code the hop rewrites, and the examples, guides and
fixtures the hop's rows rewrote, among them each concatenation the hop
wrapped in ``reindex_axis``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrate import _migrate_all, _walk_inputs
from quivers.cli.migrations import compose_unit_migration
from quivers.dsl.meta.library import LIBRARY_DIRECTORY

_REPOSITORY = Path(__file__).resolve().parents[2]
_SAMPLE: tuple[Path, ...] = (
    LIBRARY_DIRECTORY / "prelude.qvr",
    LIBRARY_DIRECTORY / "deriving.qvr",
    _REPOSITORY / "src/quivers/stdlib/std/syntax/typed_lambda/derive.qvr",
    _REPOSITORY / "docs/examples/lstm-lm.md",
    _REPOSITORY / "docs/examples/qiec/ranked-weighted-answer-module.qvr",
    _REPOSITORY / "docs/examples/qiec/variational-parsing-bottleneck.qvr",
    _REPOSITORY / "docs/examples/source/lstm_lm.qvr",
    _REPOSITORY / "docs/examples/source/referent_judgments.qvr",
    _REPOSITORY / "docs/examples/source/schema_chart_parser.qvr",
    _REPOSITORY / "docs/examples/source/tree_categorical.qvr",
    _REPOSITORY / "docs/examples/source/wmcfg.qvr",
    _REPOSITORY / "docs/guides/dsl-programs-and-lets.md",
    _REPOSITORY / "docs/reference/qvr/declared-distributions.md",
    _REPOSITORY / "tests/transpile/fixtures/let_expressions/let_concat_slice.qvr",
    _REPOSITORY
    / "tests/transpile/fixtures/let_expressions/let_concat_slice_matrix.qvr",
)


def _migrated_again(paths: tuple[Path, ...]) -> tuple[dict[Path, bytes], set[str]]:
    """Migrate files over the hop as ``qvr migrate --from v0.97.0`` reads them.

    Parameters
    ----------
    paths : tuple[Path, ...]
        The files, named directly as the CLI's arguments.

    Returns
    -------
    tuple[dict[Path, bytes], set[str]]
        Each file's migrated text, nothing written, and the paths the
        migration left as written because they no longer parse at v0.97.0.
    """
    inputs = _walk_inputs(str(path) for path in paths)
    sources = {item.source: item.source.read_bytes() for item in inputs}
    migrated, notes = _migrate_all(
        inputs, sources, compose_unit_migration("v0.97.0", "HEAD")
    )
    settled = {note.path for note in notes if "already migrated" in note.message}
    return migrated, settled


@pytest.mark.parametrize(
    "path", _SAMPLE, ids=[str(path.relative_to(_REPOSITORY)) for path in _SAMPLE]
)
def test_migrated_text_migrates_to_itself(path: Path) -> None:
    migrated, _settled = _migrated_again((path,))

    assert migrated[path] == path.read_bytes()


_WRAPPED: tuple[Path, ...] = (
    _REPOSITORY / "docs/examples/source/lstm_lm.qvr",
    _REPOSITORY / "tests/transpile/fixtures/let_expressions/let_concat_slice.qvr",
    _REPOSITORY
    / "tests/transpile/fixtures/let_expressions/let_concat_slice_matrix.qvr",
)


@pytest.mark.parametrize(
    "path", _WRAPPED, ids=[str(path.relative_to(_REPOSITORY)) for path in _WRAPPED]
)
def test_a_wrapped_concatenation_is_read_again_by_the_rows(path: Path) -> None:
    """The identity covers the rows, not only the already-migrated check.

    Each file holds a concatenation the hop wrapped in ``reindex_axis`` and
    still parses at v0.97.0, so the concatenation row reads the wrapped
    call a second time and must keep its wrapper as written.
    """
    assert b"reindex_axis[Fin " in path.read_bytes()

    migrated, settled = _migrated_again((path,))

    assert str(path) not in settled
    assert migrated[path] == path.read_bytes()
