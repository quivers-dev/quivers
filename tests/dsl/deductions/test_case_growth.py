"""A rule's match states the constructors it does not name once."""

import pytest

from quivers.dsl import loads
from quivers.qiec import CaseBranch, QiecModule
from quivers.qiec.elimination import nodes


def _rule_branches(extra: int) -> dict[str, int]:
    """How many branches the body of each rule instance has.

    Parameters
    ----------
    extra
        How many atoms the deduction declares that no rule mentions.

    Returns
    -------
    dict[str, int]
        The number of branches by the rule instance's computation.
    """
    unused = "".join(f", unused{position}" for position in range(extra))
    module = loads(
        "import std.semiring\n\nobject Token : FinSet 1\n\n"
        "deduction D[W = std.semiring.Boolean] : Token -> Token [start=done]\n"
        f"    atoms need, done, a{unused}\n"
        "    rule one : need(X), need(Y) |- done(X)\n"
        "    rule two : need(a), done(X) |- done(a)\n"
    ).qiec
    assert isinstance(module, QiecModule)
    return {
        item.name: sum(isinstance(node, CaseBranch) for node in nodes(item.body))
        for item in module.computations
        if "$chart_rule" in item.name
    }


@pytest.mark.parametrize("extra", (1, 24))
def test_a_rule_does_not_grow_with_the_constructors_it_does_not_name(extra) -> None:
    alone = _rule_branches(0)
    assert alone and _rule_branches(extra) == alone
