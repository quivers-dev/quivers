"""Verify actual finite-answer target artifacts and their addressed refusal."""

from dataclasses import replace
from itertools import product
from subprocess import run

import pytest

from quivers.dsl import parse
from quivers.qiec import (
    FiniteAlgebra,
    FiniteAlgebraLawError,
    FiniteEliminationWork,
    FiniteLawLimit,
    dumps,
    run_named,
)
from quivers.transpile import UnsupportedConstruct, transpile
from quivers.transpile import _entry
from tests.qiec.test_effect_ranked_elimination import _dual_source, _plan
from tests.qiec.test_ranked_weighted_addresses import _SOURCE, _fixture


def _boolean_case(rank):
    source = _SOURCE.replace("loop(2, seen)", f"loop({rank}, seen)")
    weights = (True, True, True)
    if rank == 1:
        source = source.replace(
            "let w2 <- weight(seen, true)", "let w2 <- zero_weight(seen, true)"
        )
        source += """
define zero_weight(seen : Bool, response : Bool) : Bool !{} =
    return false
"""
        weights = (True, True, False)
    branches = tuple(zip((False, True, True), weights, strict=True))
    terms = [
        any(bit for bit, _weight in path) and all(w for _bit, w in path)
        for path in product(branches, repeat=rank)
    ]
    return source, bool(sum(terms) % 2)


def _python_call(artifact, name):
    namespace = {}
    exec(artifact, namespace)
    return namespace[f"qiec_{name}"]()


@pytest.mark.parametrize("rank", (1, 2))
def test_finite_target_emits_only_the_original_named_answer(rank, monkeypatch):
    source, expected = _boolean_case(rank)
    assert expected is (rank == 1)
    plan, algebra = _fixture(source)
    original = dumps(plan.target_evidence("pyro"))
    ordinary_stan = plan.check_target("stan")
    assert ordinary_stan.projection is None
    assert any(
        kind.startswith("qiec:capability:handle:ranked")
        for kind in ordinary_stan.refusals
    )
    native = run_named(plan.bundle.module, "ranked")
    assert bool(native.value) is expected

    projections = []
    emit = _entry._emit_target

    def observe(ir, target):
        projections.append((target, ir.module))
        return emit(ir, target)

    with monkeypatch.context() as recorded:
        recorded.setattr(_entry, "_emit_target", observe)
        proof, artifact = plan.emit_ranked_weighted_observation(
            "pyro", algebra, observation="finite-answer"
        )
        checked, stan = plan.emit_ranked_weighted_observation(
            "stan", algebra, observation="finite-answer"
        )
    assert proof == checked
    assert proof.stage == "ranked-weighted-state-tabulation"
    assert proof.addresses.computation == plan.computation
    assert proof.tabulation.result.factor.cells == (expected,)
    if rank == 2:
        assert proof.tabulation.weighted_chain_state_cells == 5
        assert proof.tabulation.weighted_chain_work == FiniteEliminationWork(6, 9)
    assert _python_call(artifact, "ranked") is expected
    ordinary = transpile(parse(source), target="pyro")
    assert bool(_python_call(ordinary, "ranked")) is expected
    assert f"return {int(expected)};".encode() in stan
    assert [target for target, _module in projections] == ["pyro", "stan"]
    for _, module in projections:
        assert tuple((item.name, item.id.text) for item in module.computations) == (
            ("ranked", str(plan.computation)),
        )
        assert not module.handlers
    assert dumps(plan.target_evidence("pyro")) == original


@pytest.mark.parametrize("rank", (1, 2))
def test_actual_stan_compiler_accepts_the_selected_answer(rank, tmp_path):
    from tests.transpile._tools import require_tool

    source, expected = _boolean_case(rank)
    plan, algebra = _fixture(source)
    _, standalone = plan.emit_ranked_weighted_observation(
        "stan", algebra, observation="finite-answer"
    )
    path = tmp_path / "ranked_answer.stan"
    path.write_bytes(standalone)
    cpp = run(
        [require_tool("stanc"), "--print-cpp", str(path)],
        check=True,
        text=True,
        capture_output=True,
    )
    assert "qiec_ranked(" in cpp.stdout
    assert f"return {int(expected)};" in cpp.stdout


def test_equal_answer_does_not_admit_an_addressed_target_query(monkeypatch):
    plan, algebra = _fixture()
    report = plan.check_target("pyro")
    assert report.projection == "source" and not report.refusals
    _, native = plan.check_ranked_weighted_observation(
        algebra, observation="addressed-trace"
    )
    assert not bool(native.value)
    requests = [event for event in native.trace if event.event == "operation.requested"]
    assert [event.detail["address"][2] for event in requests] == [(), (0,), (1,), (2,)]

    def impossible(*args, **kwargs):
        pytest.fail("an unsupported query reached the emitter")

    monkeypatch.setattr(_entry, "_emit_target", impossible)
    with pytest.raises(UnsupportedConstruct) as refused:
        plan.emit_ranked_weighted_observation(
            "pyro", algebra, observation="addressed-trace"
        )
    assert refused.value.kinds == ["qiec:target-stage:ranked-addressed-trace:ranked"]
    with pytest.raises(FiniteAlgebraLawError, match="identity"):
        plan.emit_ranked_weighted_observation(
            "pyro", replace(algebra, one=algebra.zero), observation="finite-answer"
        )
    with pytest.raises(FiniteLawLimit, match="state cells"):
        plan.emit_ranked_weighted_observation(
            "pyro", algebra, observation="finite-answer", max_weighted_state_cells=4
        )


def test_finite_dual_coefficients_are_values_of_the_emitted_product():
    plan, lifted, names = _plan(_dual_source(), (False, False), (True, False))
    base = FiniteAlgebra(names["xor_bit"], names["both"], False, True)
    proof, artifact = plan.emit_ranked_weighted_observation(
        "pyro", lifted, observation="finite-answer", formal_base=base
    )
    # The rejected word contributes zero. The accepted word has weight epsilon.
    expected = (False, True)
    assert proof.formal_dual is not None
    assert (proof.formal_dual.primal, proof.formal_dual.tangent) == expected
    assert _python_call(artifact, "chain") == expected
    assert run_named(plan.bundle.module, "chain").value == expected
    with pytest.raises(UnsupportedConstruct) as refused:
        plan.emit_ranked_weighted_observation(
            "stan", lifted, observation="finite-answer", formal_base=base
        )
    assert any("tuple" in kind or "product" in kind for kind in refused.value.kinds)


def test_actual_webppl_compiler_runs_the_same_finite_answer(tmp_path):
    from tests.transpile._webppl import run_webppl

    source, expected = _boolean_case(1)
    plan, algebra = _fixture(source)
    _, artifact = plan.emit_ranked_weighted_observation(
        "webppl", algebra, observation="finite-answer"
    )
    path = tmp_path / "ranked_answer.wppl"
    path.write_bytes(artifact + b"\ndisplay(qiec_ranked(null, {}, {}, {}));\n")
    assert run_webppl(path).stdout.strip() == str(expected).lower()
