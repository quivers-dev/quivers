"""The open release hop refuses a dotted pattern label through an import."""

import pytest

from quivers.cli.migrations import v0_95_0_to_v0_96_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, IdentityProbe, tree_signature
from quivers.cli.migrations.v0_95_0_to_v0_96_0.qualified_pattern_heads import FEATURE
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_label_through_no_import_keeps_its_source(probe: IdentityProbe) -> None:
    """Migrate a rule whose labels are undotted or name no import.

    Parameters
    ----------
    probe
        A rule with an undotted label and a syntax member label.
    """
    assert release.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(release.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(release.TARGET_REVISION, probe.source))


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_a_label_through_an_import_is_refused_where_written(cut: Cut) -> None:
    """Refuse the label, at its position, with what to write instead.

    Parameters
    ----------
    cut
        The released source and its expected diagnostic.
    """
    with pytest.raises(MigrationError) as caught:
        release.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert "is a path through the import 'P'" in message
    assert cut.replacement in message


def test_a_module_own_name_shadows_an_import_path() -> None:
    """A label whose first segment the file declares names no import."""
    source = b"""import std.semiring
import logic

object logic : FinSet 1

deduction G[W = std.semiring.Boolean] : logic -> logic [start=done]
    atoms need, done
    rule r : need(logic.Conj(A)) |- done
"""
    assert release.migrate(source) == source
