"""A released interpretation of a lexical span deduction still folds its span
proofs, under the Boolean semiring as under any other.
"""

import pytest

from quivers.cli.migrations import v0_96_0_to_v0_97_0 as release
from quivers.cli.migrations._features import IdentityProbe, tree_signature
from quivers.cli.migrations.v0_96_0_to_v0_97_0.lexical_interpretations import (
    BOOLEAN_SPAN_INTERPRETATION,
    FEATURE,
)
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.types import TypeApplication
from tests.cli._migration_support import parse_at


@pytest.mark.parametrize(
    "probe", FEATURE.probes, ids=[item.name for item in FEATURE.probes]
)
def test_a_span_interpretation_keeps_its_source(probe: IdentityProbe) -> None:
    """Migrate the interpretation unchanged.

    Parameters
    ----------
    probe
        The released source.
    """
    assert release.migrate(probe.source) == probe.source
    assert tree_signature(
        parse_at(release.SOURCE_REVISION, probe.source)
    ) == tree_signature(parse_at(release.TARGET_REVISION, probe.source))


def test_the_boolean_interpretation_folds_indexed_span_proofs() -> None:
    """The fold takes a span proof indexed by its two positions, category
    and form. Mutation caught: a Boolean lexical deduction routed to the
    certificate fold, which takes a certificate and no indices."""
    checked = loads(BOOLEAN_SPAN_INTERPRETATION.decode()).qiec
    assert checked is not None
    (fold,) = [item for item in checked.computations if item.name == "evidence"]
    assert len(fold.telescope) == 4
    (parameter,) = fold.parameters
    assert isinstance(parameter.type, TypeApplication)
    assert parameter.type.constructor.name == "Mix.SpanProof"


def test_a_lexical_leaf_clause_is_no_clause_of_a_span_interpretation() -> None:
    source = BOOLEAN_SPAN_INTERPRETATION.replace(
        b"axiom span = is_x", b"axiom lexical = is_x"
    )
    with pytest.raises(QiecDiagnosticError, match="unknown axiom 'lexical'"):
        loads(source.decode())
