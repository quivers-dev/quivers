"""The hop keeps the arguments of released draws, which are now expressions."""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut, IdentityProbe, tree_signature
from quivers.cli.migrations.v0_97_0_to_v0_98_0.draw_argument_values import FEATURE
from tests.cli._migration_support import parse_at

_SAME_NODE = {
    "named_draw_arg": "let_named_argument",
    "family_call_arg": "let_call",
    "bracket_index_arg": "let_index",
    "list_arg": "let_list",
    "signed_number": "let_literal",
    "object_atom": "let_var",
}
"""Each released argument's rule, and the expression rule of its spelling."""

_SAME_FIELD = {
    ("named_draw_arg", "parameter"): "name",
    ("family_call_arg", "family"): "func",
    ("bracket_index_arg", "name"): "array",
    ("bracket_index_arg", "index"): "indices",
}
"""Each released field with another name in the expression's rule."""


def _draws(revision: str, source: bytes) -> set[tuple[str, str, int, int, str]]:
    """The labelled edges of a program's draws, read as expressions.

    A name is its own node below an argument at v0.97.0 and a variable
    holding a name at the working revision, so a variable is read as the
    name at its span, and the edge between the two is left out.

    Parameters
    ----------
    revision
        The grammar revision that parses the source.
    source
        The released source.

    Returns
    -------
    set[tuple[str, str, int, int, str]]
        Each edge's field, its parent's rule, its child's span and rule,
        for the edges from a drawing step down.
    """
    rows = {row for row in tree_signature(parse_at(revision, source)) if row[0]}
    steps = {"sample_step", "observe_step", "marginalize_step"}
    spans = {(row[5], row[6]) for row in rows if row[4] in steps}

    def kind(name: str) -> str:
        named = _SAME_NODE.get(name, name)
        return "name" if named in {"identifier", "let_var"} else named

    return {
        (
            _SAME_FIELD.get((row[1], row[0]), row[0]),
            kind(row[1]),
            *row[5:7],
            kind(row[4]),
        )
        for row in rows
        if any(low <= row[2] and row[3] <= high for low, high in spans)
        and kind(row[1]) != "name"
    }


@pytest.mark.parametrize(
    ("name", "probe"),
    [
        pytest.param(feature.name, probe, id=f"{feature.name}.{probe.name}")
        for feature in hop.FEATURES
        for probe in feature.probes
        if feature.name == FEATURE.name or not probe.reshaped
    ],
)
def test_a_released_draw_keeps_its_arguments(name: str, probe: IdentityProbe) -> None:
    """Every kept draw of the hop has its arguments, part for part.

    Parameters
    ----------
    name
        The row the source is a probe of.
    probe
        The released source.
    """
    if name == FEATURE.name:
        assert hop.migrate(probe.source) == probe.source
    if probe.name == "negative-numbers":
        return
    released = _draws(hop.SOURCE_REVISION, probe.source)
    assert released == _draws(hop.TARGET_REVISION, probe.source)
    assert released or name != FEATURE.name


def test_a_negative_number_is_a_negation() -> None:
    """The span that was a signed number is a negation of the number in it."""
    source = FEATURE.probes[1].source
    span = (source.index(b"-1.5"), source.index(b"-1.5") + 4)
    released, working = (
        {(row[4], row[5], row[6]) for row in tree_signature(parse_at(revision, source))}
        for revision in (hop.SOURCE_REVISION, hop.TARGET_REVISION)
    )
    assert ("signed_number", *span) in released
    assert {("let_unary", *span), ("let_literal", span[0] + 1, span[1])} <= working


@pytest.mark.parametrize("cut", FEATURE.cuts, ids=[item.name for item in FEATURE.cuts])
def test_a_word_that_heads_an_argument_is_refused_where_written(cut: Cut) -> None:
    """Refuse the readings that v0.97.0 gave a word and an expression does not.

    Parameters
    ----------
    cut
        The released source and its expected diagnostic.
    """
    parse_at(hop.SOURCE_REVISION, cut.source)
    with pytest.raises(MigrationError) as caught:
        hop.migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}: " in message
    assert cut.replacement in message


def test_a_default_named_by_a_word_is_kept() -> None:
    """The default of a morphism is not a draw's argument."""
    source = b"object A : FinSet 2\n\nmorphism f : A -> A ~ Mixture(factor(1.0), 0.5)\n"
    parse_at(hop.SOURCE_REVISION, source)
    assert hop.migrate(source) == source


@pytest.mark.parametrize(
    "argument",
    [b"loc=w[i] + 1.0", b"loc=(m)", b"loc=-m", b"loc={a = 1.0}", b"loc=not b"],
)
def test_a_computed_argument_parses_only_at_the_working_revision(
    argument: bytes,
) -> None:
    """Refuse each expression at v0.97.0 and read it now.

    Parameters
    ----------
    argument
        The argument of the draw.
    """
    source = FEATURE.probes[1].source.replace(b"loc=-1.5", argument)
    with pytest.raises(MigrationError):
        parse_at(hop.SOURCE_REVISION, source)
    parse_at(hop.TARGET_REVISION, source)
