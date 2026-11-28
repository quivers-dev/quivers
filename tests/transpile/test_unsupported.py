"""Backends raise `UnsupportedConstruct` on QVR statements outside
their support tier."""

from __future__ import annotations

import pytest

from quivers.dsl.parser import parse
from quivers.transpile import (
    UnsupportedConstruct,
    transpile,
    unsupported_for,
)
from quivers.transpile._api import STAN_LIKE


# Programs containing constructs no current backend handles.
# Each fixture is paired with the kinds the backend should report.
_FIXTURES = [
    # Encoder declarations are outside STAN_LIKE.
    (
        "encoder",
        """\
object Resp : FinSet 1
encoder encode : Resp
program flip : Resp -> Resp
    sample theta <- Beta(concentration1=2.0, concentration0=2.0)
    observe y <- Bernoulli(probs=theta)
    return y
""",
        {"encoder_decl"},
    ),
]


# Per-target support tier. Each STAN_LIKE backend rejects
# `encoder_decl` because the kind is outside the frozenset.
_SUPPORT_TIER = {
    "stan": STAN_LIKE,
    "numpyro": STAN_LIKE,
    "pyro": STAN_LIKE,
    "pymc": STAN_LIKE,
}


@pytest.mark.parametrize(("name", "src", "expected_kinds"), _FIXTURES)
@pytest.mark.parametrize("target", ["stan", "numpyro", "pyro", "pymc"])
def test_unsupported_raises(
    name: str, src: str, expected_kinds: set[str], target: str
) -> None:
    """Every STAN_LIKE backend should reject `encoder_decl`."""
    try:
        module = parse(src)
    except Exception as exc:  # noqa: BLE001
        pytest.fail(
            f"fixture {name!r} did not parse cleanly: {type(exc).__name__}: {exc}"
        )
    with pytest.raises(UnsupportedConstruct) as exc_info:
        # `unsupported_for` enforces the public support-tier contract
        # documented in `quivers.transpile._api`; the Lower + Renderer
        # pipeline does not re-check the tier, so the rejection
        # boundary is the same documented helper the production
        # surface re-exports.
        unsupported_for(f"qvr-{target}", module, allow=_SUPPORT_TIER[target])
        transpile(module, target=target)
    assert expected_kinds.issubset(set(exc_info.value.kinds)), (
        f"expected {expected_kinds}, got {exc_info.value.kinds}"
    )


@pytest.mark.parametrize("target", ("stan", "pyro"))
@pytest.mark.parametrize("with_program", (False, True))
def test_authored_relation_declarations_have_registered_public_refusals(
    target, with_program
):
    source = """object Letters : FinSet 1
relation identity [algebra=markov, states=2]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0, 0), weight=one]
    final 1 [weight=one]
relation_score score_pair : Real [operation=pair_weight, relation=identity]
"""
    if with_program:
        source += """
object Likelihood : Real 1
program observed : Letters -> Likelihood
    let mass <- score_pair()
    score seen = log(mass)
    return seen
export observed
"""
    with pytest.raises(UnsupportedConstruct) as error:
        transpile(parse(source), target=target)
    assert tuple(error.value.kinds) == ("relation_decl", "relation_score_decl")
    assert error.value.module_has_program is with_program
    message = str(error.value)
    assert "weighted finite-state relation" in message
    assert "relation runtime provider" in message
    assert ("declares no `program`" in message) is (not with_program)


@pytest.mark.parametrize("target", ("stan", "pyro"))
def test_composed_transformed_and_graph_declarations_have_public_refusals(target):
    module = parse("""object Letters : FinSet 1
relation identity [algebra=markov, states=2]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0, 0), weight=one]
    final 1 [weight=one]
relation twice = compose(identity, identity)
relation reversed = invert(identity)
string_graph channel
    variable left : Letters
    variable right : Letters
    factor identity(left, right)
string_graph_score score_graph : Real [operation=tree_partition, graph=channel]
""")
    with pytest.raises(UnsupportedConstruct) as error:
        transpile(module, target=target)
    assert tuple(error.value.kinds) == (
        "relation_compose_decl",
        "relation_decl",
        "relation_transform_decl",
        "string_graph_decl",
        "string_graph_score_decl",
    )
    assert "finite-state composition that sums over the strings" in str(error.value)
    assert "finite-state transformation" in str(error.value)
    assert "graph of string-valued variables" in str(error.value)
    assert "string-graph runtime provider" in str(error.value)
