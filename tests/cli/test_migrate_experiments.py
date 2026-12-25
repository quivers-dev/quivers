"""The release hop leaves experiments' words as names and migrates literate modules.

An identity probe in the feature module shows each clause word used as a
name; these tests cover what probes cannot: that the hop's Markdown
migration reads a literate module's example fences as the example
declarations they spell, keeps a literate module's prose byte for byte, and
leaves an ``{experiment}`` directive alone. An example the hop cannot read
(the released grammar predates examples) is listed for review.
"""

from __future__ import annotations

from pathlib import Path

from quivers.cli._markdown_migration import migrate_markdown

from tests.cli._migration_support import migrate_release


def _no_package(files: tuple[tuple[str, str], ...]) -> tuple[str, ...]:
    """A page here has no ``compile: file`` blocks to migrate together."""
    raise AssertionError(f"unexpected package files {files!r}")


DOCUMENT = """# A literate module

```qvr
define data(seed : Int) : Int !{} =
    return seed
```

Prose that mentions {qvr:ref}`data`.

```qvr example
expect data(3) == 3
```

```{experiment} run
:hash: 00
```
"""


def _rename_seed(source: bytes) -> bytes:
    return source.replace(b"seed", b"start")


def test_a_literate_module_migrates_its_code_and_examples_and_keeps_its_prose() -> None:
    result = migrate_markdown(
        DOCUMENT,
        _rename_seed,
        path=Path("doc.qvr.md"),
        literate=True,
        migrate_package=_no_package,
    )
    assert [(item.line, item.mode, item.status) for item in result.outcomes] == [
        (3, "cumulative", "migrated"),
        (10, "example", "unchanged"),
    ]
    assert result.text == DOCUMENT.replace(
        "data(seed : Int) : Int !{} =\n    return seed",
        "data(start : Int) : Int !{} =\n    return start",
    )


def test_an_example_whose_header_a_migration_rewrites_is_listed_for_review() -> None:
    def rewrite_header(source: bytes) -> bytes:
        return source.replace(b'example "block"', b'example "other"')

    result = migrate_markdown(
        DOCUMENT,
        rewrite_header,
        path=Path("doc.qvr.md"),
        literate=True,
        migrate_package=_no_package,
    )
    example = result.outcomes[1]
    assert (example.line, example.status) == (10, "review")
    assert "rewrites the example header" in example.detail
    assert result.text == DOCUMENT


def test_the_release_hop_passes_a_literate_module_through() -> None:
    result = migrate_markdown(
        DOCUMENT,
        migrate_release,
        path=Path("doc.qvr.md"),
        literate=True,
        migrate_package=_no_package,
    )
    assert result.text == DOCUMENT
    assert [(item.mode, item.status) for item in result.outcomes] == [
        ("cumulative", "unchanged"),
        ("example", "review"),
    ]
    assert "does not parse under v0.72.0" in result.outcomes[1].detail
