"""A value's binder named by a literal is refused where it is bound."""

from __future__ import annotations

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0, v0_98_0_to_v0_99_0
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations._features import Cut
from quivers.cli.migrations._literal_binders import LITERAL_BINDERS
from quivers.dsl.parser import ParseError, parse

HOPS = {"v0.97.0": v0_97_0_to_v0_98_0, "v0.98.0": v0_98_0_to_v0_99_0}


@pytest.mark.parametrize("cut", LITERAL_BINDERS, ids=lambda cut: cut.name)
@pytest.mark.parametrize("release", HOPS)
def test_a_literal_binder_is_refused_where_it_is_bound(release: str, cut: Cut) -> None:
    with pytest.raises(MigrationError) as caught:
        HOPS[release].migrate(cut.source)
    message = str(caught.value)
    assert f"line {cut.line}, column {cut.column}: this binds" in message
    assert cut.replacement in message


@pytest.mark.parametrize("cut", LITERAL_BINDERS, ids=lambda cut: cut.name)
def test_the_compiler_refuses_the_same_binder(cut: Cut) -> None:
    with pytest.raises(ParseError) as caught:
        parse(cut.source)
    assert f"at line {cut.line}, col {cut.column - 1}:" in str(caught.value)


@pytest.mark.parametrize(
    "source",
    [
        b"define f(factor : Real) : Real !{} =\n    return 1.0\n",
        b"define f(truth : Real) : Real !{} =\n    return truth\n",
        b"define f[true : Nat](x : Real[Fin true]) : Real !{} =\n    return sum(x)\n",
        b"define true(x : Real) : Real !{} =\n    return x\n",
    ],
    ids=["keyword", "longer-word", "static", "computation"],
)
@pytest.mark.parametrize("release", HOPS)
def test_a_name_that_can_be_read_is_kept(release: str, source: bytes) -> None:
    assert HOPS[release].migrate(source) == source


@pytest.mark.parametrize("release", HOPS)
def test_the_first_of_two_literal_binders_is_named(release: str) -> None:
    source = (
        b"define f(x : Real, true : Real, unit : Real) : Real !{} =\n    return x\n"
    )
    with pytest.raises(MigrationError, match="line 1, column 20: this binds 'true'"):
        HOPS[release].migrate(source)
