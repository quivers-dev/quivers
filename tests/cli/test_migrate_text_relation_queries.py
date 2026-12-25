"""Released text relation queries migrate to the record-typed members.

Every rewrite and refusal the feature declares is checked through the
whole release hop, the released files that used the queries migrate either to
the files in the tree or to source that compiles.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import MigrationError, compose_migration
from quivers.cli.migrations import v0_85_0_to_v0_86_0 as release
from quivers.cli.migrations._features import Cut, RewriteExample
from quivers.dsl import loads

_ROOT = Path(__file__).resolve().parents[2]
_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "text_relation_queries"
)
_RELEASED = Path(__file__).resolve().parent / "fixtures" / "released-v0.84.0"
"""The sources of release 0.84.0 that used the removed members, byte for byte,
each at its repository path with the suffix ``.released``."""


@pytest.mark.parametrize("example", _FEATURE.rewrites, ids=lambda item: item.name)
def test_every_rewrite_migrates_exactly(example: RewriteExample) -> None:
    assert release.migrate(example.source) == example.expected


@pytest.mark.parametrize("cut", _FEATURE.cuts, ids=lambda item: item.name)
def test_every_refusal_names_its_location_and_replacement(cut: Cut) -> None:
    with pytest.raises(MigrationError) as error:
        release.migrate(cut.source)
    message = str(error.value)
    assert message.startswith(f"line {cut.line}, column {cut.column}:")
    assert cut.replacement in message


def test_a_file_without_released_queries_is_unchanged() -> None:
    source = b"define score(w : Real) : Real !{} =\n    return w\n"
    assert release.migrate(source) == source


def _released(path: str) -> bytes:
    """A file's bytes in release 0.84.0.

    Parameters
    ----------
    path : str
        The path from the repository root.

    Returns
    -------
    bytes
        Its released bytes.
    """
    return (_RELEASED / f"{path}.released").read_bytes()


@pytest.mark.parametrize(
    "path",
    [
        "tests/experiments/fixtures/layers-spelling.qvr",
        "docs/examples/qiec/noisy-deletion-channel.qvr",
    ],
)
def test_released_sources_migrate_to_the_sources_in_the_tree(path: str) -> None:
    assert release.migrate(_released(path)) == (_ROOT / path).read_bytes()


@pytest.mark.parametrize(
    "path",
    [
        "docs/examples/qiec/name-phylogeny.qvr",
        "demos/noisy-parser/noisy_parser.qvr",
    ],
)
def test_released_sources_migrate_to_sources_that_compile(path: str) -> None:
    migrated = release.migrate(_released(path))
    assert b"pair_weight" not in migrated
    assert b"conditional_log_prob" not in migrated
    current = compose_migration(release.TARGET_REVISION, "HEAD")(migrated)
    loads(current.decode("utf-8"))


@pytest.mark.parametrize(
    "revision", ["v0.79.0", "v0.80.0", "v0.81.0", "v0.82.0", "v0.83.0", "v0.84.0"]
)
def test_a_source_of_every_released_grammar_reaches_head_rewritten(
    revision: str,
) -> None:
    # the released grammars 0.79 through 0.83 are one grammar and 0.84 only
    # extends it, so the released file is source of each, and the chain
    # carries it through the hop to 0.84, the release hop to 0.85, and the
    # identity to the working grammar
    path = "tests/experiments/fixtures/layers-spelling.qvr"
    migrated = compose_migration(revision, "HEAD")(_released(path))
    assert migrated == (_ROOT / path).read_bytes()
