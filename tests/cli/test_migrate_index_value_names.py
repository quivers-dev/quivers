"""A constraint's index value that is also a variable is refused at the constraint."""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0, v0_98_0_to_v0_99_0
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut
from quivers.cli.migrations._index_value_names import INDEX_VALUE_NAMES
from quivers.dsl import parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.deduction_composition import CompositionError, compose_deductions

HOPS = {"v0.97.0": v0_97_0_to_v0_98_0, "v0.98.0": v0_98_0_to_v0_99_0}

_WHERE = INDEX_VALUE_NAMES[0].source


def _rules(source: bytes) -> set[str]:
    """The names of the rules of the file's deduction."""
    composed = compose_deductions(parse(source.decode()))
    (deduction,) = (
        item
        for item in composed.statements
        if isinstance(item, DeductionDecl) and item.name == "G"
    )
    return {rule.name for rule in deduction.rules}


@pytest.mark.parametrize("cut", INDEX_VALUE_NAMES, ids=lambda cut: cut.name)
@pytest.mark.parametrize("release", HOPS)
def test_the_name_is_refused_at_its_constraint(release: str, cut: Cut) -> None:
    with pytest.raises(MigrationError) as caught:
        HOPS[release].migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}: 'Fwd' is an index value" in message
    assert cut.replacement in message


@pytest.mark.parametrize("cut", INDEX_VALUE_NAMES, ids=lambda cut: cut.name)
def test_the_compiler_refuses_the_same_constraint(cut: Cut) -> None:
    with pytest.raises(CompositionError, match="'Fwd' is an index value") as caught:
        _rules(cut.source)
    assert (caught.value.line, caught.value.col + 1) == (cut.line, cut.column)


@pytest.mark.parametrize(
    ("source", "rules"),
    [
        (
            _WHERE.replace(b"S, NP, span, w", b"S, NP, span, w, Fwd, Bwd").replace(
                b"span(I, K, e(X, Fwd)) |- span(I, K, X)",
                b"span(I, K, e), span(K, J, Fwd) |- span(I, J, S)",
            ),
            {"apply_Fwd"},
        ),
        (_WHERE.replace(b"e(X, Fwd)", b"e(X, Z)"), {"apply_Fwd"}),
        (_WHERE.replace(b"where e == Fwd", b"where e == Bwd"), {"apply_Bwd"}),
        (_WHERE.replace(b"e in Dir] where e == Fwd", b"e in {Fwd}]"), {"apply_Fwd"}),
        (
            _WHERE.replace(b"e(X, Fwd)", b"e(X, Y)").replace(
                b"e in Dir] where e == Fwd", b"e in {Bwd}] where Y == Fwd"
            ),
            {"apply_Bwd_Y_Fwd"},
        ),
        (
            _WHERE.replace(b"[e : Dir]", b"[Fwd : Dir]")
            .replace(b"e(X, Fwd)", b"Fwd(X, Y)")
            .replace(b"e in Dir] where e == Fwd", b"Fwd in Dir] where Fwd == Bwd"),
            {"apply_Bwd"},
        ),
    ],
    ids=[
        "an-atom",
        "renamed",
        "another-value",
        "in-a-set",
        "a-value-no-pattern-binds",
        "a-parameter-of-the-name",
    ],
)
@pytest.mark.parametrize("release", HOPS)
def test_a_constraint_with_one_reading_is_kept(
    release: str, source: bytes, rules: set[str]
) -> None:
    assert HOPS[release].migrate(source) == source
    assert _rules(source) == rules
