"""Distinguish retained target source from a second native derivative action."""

from fractions import Fraction
from hashlib import sha256

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import EffectDerivativeRequest, ExactJvp, Rational, dumps, loads
from quivers.qiec import effect_plan
from quivers.transpile import transpile
from tests.qiec.test_effect_output_jvp import (
    _DIRECTION,
    _POINT,
    _growth_source,
    _oracle,
)
from tests.qiec.test_effect_plan import _TARGET_SOURCE


@pytest.mark.parametrize("name", ("subject", "wrapper"))
def test_target_derivative_leaves_reachable_retained_reference_unresolved(
    name, monkeypatch
):
    source = _growth_source()
    if name == "wrapper":
        source += """
define wrapper(x : Real, base : Real) : Real !{} =
    subject(x, base)
"""
    plan = Compiler(parse(source)).effect_plan(name)
    assert plan.discharge.module is plan.bundle.module
    assert [
        (item.stage, item.obstacle.kind) for item in plan.stages if item.obstacle
    ] == [("reference", "growth")]

    exact = _record_exact_evaluations(monkeypatch)
    request = EffectDerivativeRequest(
        target="pyro",
        arguments=tuple(map(Rational.of, _POINT)),
        direction=tuple(map(Rational.of, _DIRECTION)),
    )
    receipt = plan.target_derivative_evidence(request)
    assert len(exact) == 1 and exact[0] is plan.bundle.module
    expected = tuple(map(Rational.of, _oracle(10, *_POINT, *_DIRECTION)))
    assert receipt.native_status == "unresolved"
    assert receipt.native_source == expected
    assert (
        receipt.native_staged == "qiec:target-stage:retained-reference:growth:subject"
    )
    assert receipt.native_obstacle is None
    assert receipt.external_derivative.missing == ("external derivative unverified",)
    code = transpile(parse(source), target="pyro")
    assert receipt.emission == plan.target_evidence("pyro")
    assert receipt.emission.projection == "source"
    assert sha256(code).hexdigest() == receipt.emission.artifact_digest
    assert (
        plan.verify_target_derivative_evidence(
            loads(dumps(receipt)), request=request, artifact=code
        )
        == receipt
    )

    # Previous checks serialized the exact source result twice.
    legacy = loads(dumps(receipt.with_(native_staged=receipt.native_source)))
    assert legacy.native_status == "checked"
    with pytest.raises(
        ValueError, match="disagrees with checked emission or derivatives"
    ):
        plan.verify_target_derivative_evidence(legacy, request=request, artifact=code)


def test_target_derivative_keeps_genuine_comparisons_and_source_emission(monkeypatch):
    parsed = parse(_TARGET_SOURCE + _growth_source())
    plan = Compiler(parsed).effect_plan("entry")
    assert any(item.kind == "growth" for item in plan.discharge.obstacles)
    exact = _record_exact_evaluations(monkeypatch)

    source = plan.check_target("pyro", arguments=(2,), direction=(3,))
    assert len(exact) == 2 and exact[0] is exact[1] is plan.bundle.module
    assert source.native_jvp.status == "checked"
    assert (
        source.native_jvp.source
        == source.native_jvp.staged
        == ExactJvp(Fraction(4), Fraction(12))
    )

    exact.clear()
    plan = Compiler(parse(_TARGET_SOURCE)).effect_plan("entry")
    staged = plan.check_target("stan", arguments=(2,), direction=(3,))
    assert len(exact) == 2 and exact[0] is plan.bundle.module
    assert exact[1] is plan.discharge.module and exact[1] is not exact[0]
    assert staged.native_jvp.status == "checked"
    assert (
        staged.native_jvp.source
        == staged.native_jvp.staged
        == ExactJvp(Fraction(4), Fraction(12))
    )


def _record_exact_evaluations(monkeypatch):
    original = effect_plan.exact_jvp
    graphs = []

    def observe(graph, *arguments, **options):
        graphs.append(graph)
        return original(graph, *arguments, **options)

    monkeypatch.setattr(effect_plan, "exact_jvp", observe)
    return graphs
