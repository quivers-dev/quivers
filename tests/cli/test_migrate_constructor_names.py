"""A rule's variable named by a constructor in scope is refused where it stands."""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut
from quivers.dsl import parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.emit import _emit_object_expr
from tests.cli._chain_support import at_head
from tests.cli._release_0_98_support import feature


@pytest.mark.parametrize(
    "cut", feature("constructor_names").cuts, ids=lambda cut: cut.name
)
def test_a_constructor_out_of_its_slot_is_refused_where_it_stands(cut: Cut) -> None:
    with pytest.raises(MigrationError) as caught:
        hop.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}:" in message
    assert cut.replacement in message


def _rule(source: str) -> str:
    """The items of a source's one rule once its names are read, as text."""
    (deduction,) = [
        statement
        for statement in compose_deductions(parse(source)).statements
        if isinstance(statement, DeductionDecl)
    ]
    (rule,) = deduction.rules
    return ", ".join(map(_emit_object_expr, (*rule.premises, rule.conclusion)))


@pytest.mark.parametrize(
    ("written", "read"),
    [
        ("has(I, N)", "has(I, Cat::N)"),
        ("has(I, Over(X, N))", "has(I, Cat::Over(X, Cat::N))"),
        ("has(I, X)", "has(I, X)"),
    ],
)
def test_a_constructor_in_a_slot_of_its_type_is_read_as_released(
    written: str, read: str
) -> None:
    """v0.97.0's own composition of the rule gives the texts in ``read``."""
    source = feature("constructor_names").cuts[0].source.decode()
    source = source.replace("has(I, Plain)", written)
    assert _rule(at_head(hop.migrate(source.encode()).decode())) == f"{read}, {read}"
