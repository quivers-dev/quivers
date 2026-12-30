"""A migration checks each distinct state of its sources once.

A check made of the same sources stands for another only when no release reads
the program otherwise, and a changed source, of the file or of one it reads,
is always checked.
"""

from __future__ import annotations

import pytest

from quivers.cli.migrations import compose_unit_migration
from quivers.cli.migrations._features import RewriteExample
from quivers.cli.migrations._unit import CheckedFile, MigrationUnit
from quivers.cli.migrations.v0_98_0_to_v0_99_0.search_orders import FEATURE

_RELEASED = "v0.98.0"

_NUMBERS = """object Row : FinSet 2
define doubled(x : Real) : Real !{} =
    return 2.0 * x
define both(x : Real[Fin 2], y : Real[Fin 2]) : Real[Fin 4] !{} =
    return concat(x, y)
"""


def _counted(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str | None, str, bytes]]:
    """Record the release, file and source of every check made afresh.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        The test's patches.

    Returns
    -------
    list[tuple[str | None, str, bytes]]
        The record, filled as checks are made.
    """
    made: list[tuple[str | None, str, bytes]] = []
    check = MigrationUnit._check

    def counted(self: MigrationUnit, path: str) -> CheckedFile:
        made.append((self.revision, path, self.source(path)))
        return check(self, path)

    monkeypatch.setattr(MigrationUnit, "_check", counted)
    return made


def test_two_hops_check_an_unchanged_source_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second hop takes the check the first made of what it wrote."""
    made = _counted(monkeypatch)
    result = compose_unit_migration("v0.97.0", "HEAD")(
        MigrationUnit.of((("numbers.qvr", _NUMBERS.encode()),))
    )
    sources = [source for _release, _path, source in made]
    assert result.files[0].source in sources
    assert len(sources) == len(set(sources))


_SAMPLES_AT_FINITE = """object Row : FinSet 3
program place : Row -> Row
    let k <- sample Poisson(rate=2.0)
    return k
export place
"""
_FITS_FINITE = """object Row : FinSet 3
program place(p : Real[Fin 3]) : Row -> Row
    let k <- sample Categorical(probs=softmax(p))
    return k
export place
"""
_VECTOR_AT_ONE = """object Row : FinSet 3
program place : Row -> Real 1
    let v <- sample MultivariateNormal(loc=m, scale_tril=L)
    return v
export place
"""


def _found(checked: CheckedFile) -> tuple[str | None, str, str]:
    """What a hop reads from a check of a program's codomain and draws."""
    return checked.failure, repr(checked.codomains), repr(checked.draws)


@pytest.mark.parametrize(
    "source",
    [_SAMPLES_AT_FINITE, _FITS_FINITE, _VECTOR_AT_ONE],
    ids=["accepted-there", "compared-here", "sized-there"],
)
def test_a_program_a_release_reads_otherwise_is_checked_at_each(source: str) -> None:
    """The check at the release does not stand for the compiler's own."""
    unit = MigrationUnit.of((("place.qvr", source.encode()),), revision=_RELEASED)
    released = _found(unit.checked("place.qvr"))
    current = _found(unit.at("v0.99.0").checked("place.qvr"))
    alone = MigrationUnit.of((("place.qvr", source.encode()),))
    assert current == _found(alone.checked("place.qvr"))
    assert released != current


@pytest.mark.parametrize("example", FEATURE.rewrites, ids=lambda example: example.name)
def test_a_search_without_an_order_is_checked_at_each(example: RewriteExample) -> None:
    """The release accepts the call that the compiler refuses."""
    unit = MigrationUnit.of((("m.qvr", example.source),), revision=_RELEASED)
    assert unit.checked("m.qvr").failure is None
    refused = unit.at("v0.99.0").checked("m.qvr").failure
    assert refused is not None and "passes 4 argument" in refused


def test_a_program_with_a_type_parameter_is_checked_at_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A draw of one compares a codomain without reporting that it fits."""
    source = """object Row : FinSet 3
program same[A : Type](x : A) : Row -> A
    return x
program place(v : Real) : Row -> Real 3
    let w <- program same[Real](v)
    let z <- sample Normal(loc=w, scale=1.0) [over=Row]
    return z
export place
"""
    made = _counted(monkeypatch)
    unit = MigrationUnit.of((("place.qvr", source.encode()),), revision=_RELEASED)
    assert unit.checked("place.qvr").failure is None
    unit.at("v0.99.0").checked("place.qvr")
    assert [release for release, _path, _source in made] == [_RELEASED, "v0.99.0"]


_LIBRARY = """export define size() : Real !{} =
    return 2.0
"""
_CLIENT = """import sizes as S
define twice() : Real !{} =
    let n <- S.size()
    return 2.0 * n
"""


def test_a_change_of_an_imported_file_is_checked_in_its_importer() -> None:
    """The importer's own text is the same, and what it reads is not."""
    unit = MigrationUnit.of(
        (("sizes.qvr", _LIBRARY.encode()), ("twice.qvr", _CLIENT.encode()))
    )
    assert unit.checked("twice.qvr").failure is None
    changed = unit.with_sources(
        (
            (
                "sizes.qvr",
                _LIBRARY.replace("Real", "Bool").replace("2.0", "true").encode(),
            ),
            ("twice.qvr", _CLIENT.encode()),
        )
    )
    assert changed.checked("twice.qvr").failure is not None


def test_a_refused_program_is_checked_at_each_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refusal may come before a comparison a release would have accepted."""
    source = "define wrong() : Real !{} =\n    return true\n"
    made = _counted(monkeypatch)
    unit = MigrationUnit.of((("wrong.qvr", source.encode()),), revision=_RELEASED)
    assert unit.checked("wrong.qvr").failure is not None
    assert unit.at("v0.99.0").checked("wrong.qvr").failure is not None
    assert len(made) == 2
