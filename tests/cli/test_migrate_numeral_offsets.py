"""The numeral-offsets feature of the open release hop keeps released meaning.

A coproduct written as a pattern argument, the released form the new one
shares a spelling with, parses to the same tree at both revisions and
migrates byte for byte; a variable plus a numeral does not parse at the
released revision, so no released file can hold it.
"""

import pytest

from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.cli.migrations.v0_96_0_to_v0_97_0.numeral_offsets import FEATURE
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
        "    rule r : need(N) |- need(N + 1)",
        "    rule r : need(N + 2) |- need(N)",
    ],
)
def test_the_new_form_parses_only_at_the_working_revision(line: str) -> None:
    """A variable plus a numeral is new surface.

    Parameters
    ----------
    line
        A rule written with the new form.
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
