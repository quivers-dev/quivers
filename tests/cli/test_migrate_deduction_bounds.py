"""The deduction-bounds feature of the open release hop.

A computation parameter bounded by ``Deduction extends S``, an unbounded
``Deduction`` parameter and a functor parameter bounded by a signature
parse to the same tree at both revisions and migrate byte for byte; a
bound with a semiring bracket does not parse at the released revision, so
no released file can hold it; and a functor parameter bounded by a
deduction signature, which no application satisfies, is refused at its
name.
"""

import pytest

from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, IdentityProbe, tree_signature
from quivers.cli.migrations.v0_96_0_to_v0_97_0.deduction_bounds import FEATURE
from quivers.dsl import loads
from quivers.dsl.modules import ModuleError
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_every_released_form_keeps_its_bytes_and_tree(probe: IdentityProbe) -> None:
    """Migrate a released bound unchanged.

    Parameters
    ----------
    probe
        A released bound.
    """
    assert release.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(release.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(release.TARGET_REVISION, probe.source))


@pytest.mark.parametrize(
    "source",
    [
        b"define f(module K : Deduction[W = std.semiring.Boolean] extends Core) "
        b": Int !{} =\n    return 0\n",
        b"module U(K : Deduction[W = Counting] extends Core)\n"
        b"    export define f() : Int !{} =\n        return 0\n",
    ],
    ids=["computation-parameter", "functor-parameter"],
)
def test_the_new_form_parses_only_at_the_working_revision(source: bytes) -> None:
    """A bound with a semiring bracket is new surface.

    Parameters
    ----------
    source
        A program written with the new form.
    """
    with pytest.raises(MigrationError):
        parse_at(release.SOURCE_REVISION, source)
    parse_at(release.TARGET_REVISION, source)


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_a_functor_parameter_bounded_by_a_deduction_is_refused(cut: Cut) -> None:
    """Refuse the parameter at its name, naming the computation parameter.

    Parameters
    ----------
    cut
        The released source and its expected diagnostic.
    """
    with pytest.raises(MigrationError) as caught:
        release.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert "a functor takes modules and a deduction is not one" in message
    assert cut.replacement in message


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_the_working_compiler_refuses_the_same_declaration(cut: Cut) -> None:
    """The hop refuses what the working compiler refuses.

    Parameters
    ----------
    cut
        The released source.
    """
    with pytest.raises(ModuleError, match="bounded by a deduction signature"):
        loads(cut.source.decode())


def test_the_feature_rewrites_nothing() -> None:
    assert not FEATURE.file_collectors
    assert not FEATURE.rewrites
    assert not FEATURE.keywords
    assert FEATURE.semantic == ""
