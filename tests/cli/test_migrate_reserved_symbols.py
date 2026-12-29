"""The open release hop refuses a deduction symbol named as a provided value."""

import pytest

from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, IdentityProbe, tree_signature
from quivers.cli.migrations.v0_96_0_to_v0_97_0._deductions import RESERVED_MEMBERS
from quivers.cli.migrations.v0_96_0_to_v0_97_0.reserved_symbols import FEATURE
from quivers.cli.migrations.v0_98_0_to_v0_99_0.deduction_charts import RETIRED_MEMBERS
from quivers.dsl.deduction_interface import PROGRAM_MEMBERS
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_symbol_beside_a_family_or_helper_keeps_its_source(
    probe: IdentityProbe,
) -> None:
    """Migrate symbols named as a family and as hidden helpers unchanged.

    Parameters
    ----------
    probe
        The released source.
    """
    assert release.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(release.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(release.TARGET_REVISION, probe.source))


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_a_symbol_named_as_a_provided_value_is_refused_where_declared(
    cut: Cut,
) -> None:
    """Refuse an atom, an applied symbol, an item constructor and a binder.

    Parameters
    ----------
    cut
        The released source and its expected diagnostic.
    """
    with pytest.raises(MigrationError) as caught:
        release.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert "a deduction provides; both are values below the deduction" in message
    assert cut.replacement in message


def test_the_reserved_names_are_the_values_a_program_names() -> None:
    """Pin the snapshot to the compiler's table, so a newly reserved name
    comes with a migration, and so does a retired one."""
    assert {
        name: description
        for name, description in RESERVED_MEMBERS.items()
        if name not in RETIRED_MEMBERS
    } == {
        name: member.description
        for name, member in PROGRAM_MEMBERS.items()
        if member.reserved
    }


def test_the_feature_rewrites_nothing() -> None:
    assert not FEATURE.rewrites
    assert FEATURE.semantic == ""
