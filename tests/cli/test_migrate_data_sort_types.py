"""The open release hop deletes the sort options v0.96.0 ignored."""

import pytest

from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import (
    Cut,
    IdentityProbe,
    RewriteExample,
    tree_signature,
)
from quivers.cli.migrations.v0_96_0_to_v0_97_0.data_sort_types import FEATURE
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_the_options_both_revisions_read_keep_their_source(
    probe: IdentityProbe,
) -> None:
    """Migrate ``dim`` and ``vocab`` unchanged.

    Parameters
    ----------
    probe
        The released source.
    """
    assert release.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(release.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(release.TARGET_REVISION, probe.source))


@pytest.mark.parametrize(
    "example", FEATURE.rewrites, ids=[item.name for item in FEATURE.rewrites]
)
def test_an_ignored_option_is_deleted(example: RewriteExample) -> None:
    """Delete the ignored options, and an emptied block.

    Parameters
    ----------
    example
        The released source and the expected output.
    """
    assert release.migrate(example.source) == example.expected


@pytest.mark.parametrize(
    "example", FEATURE.rewrites, ids=[item.name for item in FEATURE.rewrites]
)
def test_the_working_compiler_refuses_the_source_and_loads_the_output(
    example: RewriteExample,
) -> None:
    """The rewrite is what makes the released syntax load.

    Parameters
    ----------
    example
        The released source and the expected output.
    """
    with pytest.raises(QiecDiagnosticError, match="unknown option"):
        loads(example.source.decode())
    assert loads(example.expected.decode()).qiec is not None


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_a_stated_type_is_refused_with_both_readings(cut: Cut) -> None:
    """Refuse the ``type`` option, which v0.96.0 ignored.

    Parameters
    ----------
    cut
        The released source and its expected diagnostic.
    """
    with pytest.raises(MigrationError) as caught:
        release.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert "was ignored at v0.96.0" in message
    assert cut.replacement in message
