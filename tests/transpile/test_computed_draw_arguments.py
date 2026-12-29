"""A draw whose argument is computed, in a program drawn in place twice."""

from __future__ import annotations

import re

import pytest

from quivers.dsl.parser import parse
from quivers.transpile import UnsupportedConstruct, transpile

_SOURCE = """object One : FinSet 1

program pick(s : Real) : One -> Real 1
    let m = exp(s)
    let x <- sample Normal(loc=m, scale=1.0)
    let w = 2.0 * x
    return w

program outer(q : Real, r : Real) : One -> Real 1
    let y <- program pick(q)
    let z <- program pick(r)
    let both = y + z
    return both

export outer
"""

_WRITTEN_IN_THE_DRAW = _SOURCE.replace("    let m = exp(s)\n", "").replace(
    "loc=m", "loc=exp(s)"
)


@pytest.mark.parametrize("target", ("stan", "numpyro"))
def test_each_instance_reads_its_own_let(target: str) -> None:
    text = transpile(parse(_SOURCE), target=target).decode()
    assert "$" not in re.sub(r"\"[^\"\n]*\"", "", text)
    lines = text.splitlines()
    for site, argument in (("y____x", "q"), ("z____x", "r")):
        bound = {
            found.group(1)
            for line in lines
            if (found := re.search(rf"\b(\w+) = .*\bexp\({argument}\)", line))
        }
        (draw,) = (
            line
            for line in lines
            if re.search(rf"\b{site}\b", line) and re.search(r"[nN]ormal", line)
        )
        assert set(re.findall(r"\w+", draw)) & (bound | {argument}), text


@pytest.mark.parametrize("target", ("stan", "numpyro"))
def test_an_argument_computed_in_the_draw_is_refused_at_its_site(target: str) -> None:
    with pytest.raises(UnsupportedConstruct, match="Bind the value with a `let`") as (
        refusal
    ):
        transpile(parse(_WRITTEN_IN_THE_DRAW), target=target)
    assert "`y$x`" in str(refusal.value)
