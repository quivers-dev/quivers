"""Released annotated event draws keep their event through the release hop.

Released, an annotation on a draw whose arguments fix the event named the
variate's axes when the event had the annotated object's extent. The working
reading makes it the plate; the hop states the released event with ``over``.
Every rewrite, identity probe and refusal the feature declares is checked
through the whole release hop, and each released file that wrote such a draw
migrates to the file in the tree, whose checked site has the released event.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.migrations import MigrationError
from quivers.cli.migrations import v0_85_0_to_v0_86_0 as release
from quivers.cli.migrations import v0_98_0_to_v0_99_0 as current
from quivers.cli.migrations._features import Cut, IdentityProbe, RewriteExample
from quivers.dsl import loads

_ROOT = Path(__file__).resolve().parents[2]
_FEATURE = next(
    feature for feature in release.FEATURES if feature.name == "annotated_event_draws"
)
_RELEASED = Path(__file__).resolve().parent / "fixtures" / "released-v0.84.0"
"""Release 0.84.0's sources of the affected files, byte for byte, each at its
repository path with the suffix ``.released``."""

_FIXTURES = {
    "tests/transpile/fixtures/steps/sample_wishart_covariance.qvr": ("sigma", 2),
    "tests/transpile/fixtures/steps/sample_wishart_precision.qvr": ("sigma", 2),
    "tests/transpile/fixtures/steps/sample_inverse_wishart_factor.qvr": ("sigma", 2),
}
"""Each released file whose draw the hop rewrites, its site and event rank."""


@pytest.mark.parametrize("example", _FEATURE.rewrites, ids=lambda item: item.name)
def test_every_rewrite_migrates_exactly(example: RewriteExample) -> None:
    """A declared rewrite gives exactly its expected bytes.

    Parameters
    ----------
    example : RewriteExample
        The rewrite.
    """
    assert release.migrate(example.source) == example.expected


@pytest.mark.parametrize("probe", _FEATURE.probes, ids=lambda item: item.name)
def test_every_probe_migrates_unchanged(probe: IdentityProbe) -> None:
    """A draw whose reading did not change passes through byte for byte.

    Parameters
    ----------
    probe : IdentityProbe
        The probe.
    """
    assert release.migrate(probe.source) == probe.source


@pytest.mark.parametrize("cut", _FEATURE.cuts, ids=lambda item: item.name)
def test_every_refusal_names_its_location_and_replacement(cut: Cut) -> None:
    """A draw the hop cannot read is refused at its argument, naming the fix.

    Parameters
    ----------
    cut : Cut
        The refusal.
    """
    with pytest.raises(MigrationError) as error:
        release.migrate(cut.source)
    message = str(error.value)
    assert message.startswith(f"line {cut.line}, column {cut.column}:")
    assert cut.replacement in message


@pytest.mark.parametrize("example", _FEATURE.rewrites, ids=lambda item: item.name)
def test_each_rewritten_draw_keeps_the_released_event(example: RewriteExample) -> None:
    """The rewritten draw's checked site has the annotated axes as its event.

    Unmigrated, the same draw's annotation is now its plate, so the rewrite
    is what keeps the released meaning.

    Parameters
    ----------
    example : RewriteExample
        The rewrite.
    """
    migrated = loads(current.migrate(example.expected).decode()).qiec
    unmigrated = loads(current.migrate(example.source).decode()).qiec
    assert migrated is not None and unmigrated is not None
    for after, before in zip(
        migrated.entries[0].sites, unmigrated.entries[0].sites, strict=True
    ):
        if after.event and not after.batch:
            names = {axis.name for axis in after.event}
            assert names <= {"Dim", "K"}
            assert before.batch, f"{before.name} kept its event unmigrated"


@pytest.mark.parametrize(
    "objects", (b"export object K : FinSet 3", b"object K, Other : FinSet 3")
)
def test_exported_programs_read_all_declared_object_names(objects: bytes) -> None:
    source = (
        objects
        + b"""
object One : FinSet 1
export program p : One -> One
    let w : K <- sample Dirichlet(concentration=[1.0, 2.0, 3.0])
    return w
"""
    )
    migrated = release.migrate(source)
    assert migrated == source.replace(b"3.0])", b"3.0]) [over=K]")
    checked = loads(current.migrate(migrated).decode()).qiec
    assert checked is not None
    (site,) = checked.entries[0].sites
    assert site.batch == ()
    assert [axis.name for axis in site.event] == ["K"]


def test_nested_module_reads_its_own_objects_extent() -> None:
    source = b"""object K : FinSet 4
object One : FinSet 1
export module M
    object K : FinSet 3
    export program p : One -> One
        let w : K <- sample Dirichlet(concentration=[1.0, 2.0, 3.0])
        return w
"""
    migrated = release.migrate(source)
    assert migrated == source.replace(b"3.0])", b"3.0]) [over=K]")
    checked = loads(current.migrate(migrated).decode()).qiec
    assert checked is not None
    (site,) = (site for entry in checked.entries for site in entry.sites)
    assert site.batch == ()
    (axis,) = site.event
    assert axis.size.value == 3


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


@pytest.mark.parametrize("path", sorted(_FIXTURES))
def test_released_files_migrate_to_the_files_in_the_tree(path: str) -> None:
    """A released file that wrote such a draw migrates to the tree's file.

    Parameters
    ----------
    path : str
        The file.
    """
    assert (
        current.migrate(release.migrate(_released(path))) == (_ROOT / path).read_bytes()
    )


@pytest.mark.parametrize("path", sorted(_FIXTURES))
def test_released_files_keep_their_released_event(path: str) -> None:
    """The migrated file draws one matrix over the annotated axis, as released.

    Parameters
    ----------
    path : str
        The file.
    """
    site_name, rank = _FIXTURES[path]
    checked = loads(current.migrate(release.migrate(_released(path))).decode()).qiec
    assert checked is not None
    (site,) = [site for site in checked.entries[0].sites if site.name == site_name]
    assert site.batch == ()
    assert [axis.name for axis in site.event] == ["Dim"] * rank
