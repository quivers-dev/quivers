"""The syntax-binders feature of the open release hop keeps released meaning.

A featured category and a rule telescope, the released forms the new ones
share a spelling with, parse to the same tree at both revisions and
migrate byte for byte; a scope and a scoped binder sort do not parse at
the released revision, so no released file can hold them.
"""

import pytest

from quivers.cli.migrations import v0_95_0_to_v0_96_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.cli.migrations.v0_95_0_to_v0_96_0.syntax_binders import FEATURE
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_every_released_form_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    """Migrate a released deduction unchanged.

    Parameters
    ----------
    probe
        A released deduction.
    """
    assert release.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(release.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(release.TARGET_REVISION, probe.source))


@pytest.mark.parametrize(
    "line",
    [
        "    rule r : need(All(x. A[x])) |- done",
        "    rule r : need(All(x y. A[y, x])) |- done",
        "    rule r[T : Logic.Term[N]] : need(A[T]) |- done",
    ],
)
def test_the_new_forms_parse_only_at_the_working_revision(line: str) -> None:
    """A scope and a scoped binder sort are new surface.

    Parameters
    ----------
    line
        A rule written with a new form.
    """
    source = f"""object Domain : FinSet 1

deduction G : Domain -> Domain [start=done]
    atoms need, done
{line}
""".encode()
    with pytest.raises(MigrationError):
        parse_at(release.SOURCE_REVISION, source)
    parse_at(release.TARGET_REVISION, source)


def test_the_feature_rewrites_and_cuts_nothing() -> None:
    assert not FEATURE.vertex_collectors
    assert not FEATURE.file_collectors
    assert not FEATURE.rewrites
    assert not FEATURE.cuts
    assert not FEATURE.keywords
    assert FEATURE.semantic == ""
