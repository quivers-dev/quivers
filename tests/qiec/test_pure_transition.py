"""Check address-inert transition sharing and its exact source action."""

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256

import pytest
import torch

from tests.qiec._encoding_digest import encoding_digest
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    ApplyPure,
    Bind,
    Call,
    ComputationId,
    DischargeObstacle,
    EffectLawBundle,
    EffectScalarObservationRequest,
    ExactJvp,
    KernelError,
    RuntimeConfiguration,
    RuntimeSelection,
    checked_effect_plan,
    discharge_computation,
    discharge_module,
    dumps,
    exact_jvp,
    loads,
    run_named,
    validate_module,
)
from quivers.qiec import discharge
from quivers.qiec.builtins import SCORE_ADD
from quivers.qiec.module import called_computations
from quivers.transpile import transpile
from quivers.transpile._api import UnsupportedConstruct

_HEAD = """\
effect Cell
    read : Real -> Real

instance cell : Cell

handler thread for Cell : Real -> Real with (s : Real) [coverage=total, forwards=none, implementation=authored]
    read(u : Real) resumes 1 =>
"""
_OBSERVE = """
instance score : Score

handler accumulate for Score : Real -> (Real * LogWeight) [coverage=total, implementation=foreign]
    add resumes 1

define mark(x : Real) : Real !{score} =
    perform score.add(weight(x))
    return x

define observed(s : Real, u : Real) : Real * LogWeight !{} =
    handle score with accumulate in
        let x <- caller(s, u)
        mark(x)
"""
_ALIASES = """
define pair(u : Real, s : Real) : Real * Real !{} =
    return (u + s, u + s)

define ordinary_pair(u : Real, s : Real) : Real * Real !{} =
    pair(u, s)
"""
_PROGRAM = """
object UnitInput : FinSet 1
object Output : Real 1

program measured(s : Real, u : Real) : UnitInput -> Output
    let mean <- caller(s, u)
    let output <- sample Normal(loc=mean, scale=1.0)
    return output

export measured
"""
_POINT = (Fraction(7, 4), Fraction(2))
_DIRECTION = (Fraction(1, 2), Fraction(3, 2))


def _source(requests, additions):
    lets = "".join(
        f"        let t{i} = {'s' if i == 0 else f't{i - 1}'} + u\n"
        for i in range(additions)
    )
    update = f"t{additions - 1}"
    calls = "".join(
        f"        let value{i} <- perform cell.read(u)\n" for i in range(requests)
    )
    return (
        _HEAD
        + lets
        + f"""        resume({update}) with ({update})

define caller(s : Real, u : Real) : Real !{{}} =
    handle cell with thread(s) in
"""
        + calls
        + f"        return value{requests - 1}\n"
    )


def _compiler(text):
    return Compiler(parse(text), module_name="pure-transition-control")


def _entry(module, name):
    return next(item for item in module.computations if item.name == name)


def _terms(body):
    pending = [body]
    while pending:
        term = pending.pop()
        yield term
        if isinstance(term, Bind):
            pending.extend((term.then, term.first))


def _mutate_owner(module, owner, update):
    def change(term):
        if isinstance(term, ApplyPure):
            return update(term)
        if isinstance(term, Bind):
            return term.with_(first=change(term.first), then=change(term.then))
        return term

    return module.with_(
        computations=tuple(
            item.with_(body=change(item.body)) if item.id == owner.id else item
            for item in module.computations
        )
    )


def _expected(requests, additions):
    s, u = _POINT
    ds, du = _DIRECTION
    return ExactJvp(s + requests * additions * u, ds + requests * additions * du)


@pytest.mark.parametrize(("requests", "additions"), ((2, 3), (5, 3), (5, 9), (48, 50)))
def test_default_sharing_checks_one_body_and_keeps_every_application(
    requests, additions, monkeypatch
):
    compiler = _compiler(_source(requests, additions))
    source = compiler.qiec_module
    assert source is not None
    owner = _entry(source, "caller")
    baseline = discharge_computation(owner, source)
    if requests == 48:
        assert isinstance(baseline, DischargeObstacle) and baseline.kind == "growth"
    else:
        assert not isinstance(baseline, DischargeObstacle)
        assert dumps(baseline.body).count("add_real") == requests * additions

    ordinary = discharge._discharged

    def disallow_expansion(computation, tables):
        assert computation.id != owner.id, "expanded the shared grade-one clause"
        return ordinary(computation, tables)

    monkeypatch.setattr(discharge, "_discharged", disallow_expansion)
    plan = compiler.effect_plan("caller")
    assert plan.discharge.obstacles == ()
    (rewrite,) = plan.discharge.rewrites
    (companion,) = rewrite.companions
    assert plan.stages[0].rewrite == rewrite
    assert rewrite.computation == owner.id and rewrite.method == "recursive-state"
    output = plan.discharge.module
    staged = _entry(output, "caller")
    (definition,) = (item for item in output.computations if item.id == companion)
    applications = tuple(
        term for term in _terms(staged.body) if isinstance(term, ApplyPure)
    )
    assert len(applications) == requests
    assert len({term.origin for term in applications}) == requests
    assert (
        {term.callee for term in applications}
        == called_computations(staged.body)
        == {companion}
    )
    assert not any(isinstance(term, Call) for term in _terms(staged.body))
    assert dumps(staged.body).count("add_real") == 0
    assert dumps(definition.body).count("add_real") == additions
    assert len(tuple(_terms(staged.body))) <= 6 * requests + 10
    assert len(tuple(_terms(definition.body))) == 2 * additions + 1
    payload = dumps(output)
    assert '"$schema":"qiec-json/v4"' in payload
    assert '"$type":"terms.ApplyPure"' in payload
    restored = loads(payload)
    assert dumps(restored) == payload
    expected = _expected(requests, additions)
    for candidate in (source, output, restored):
        assert exact_jvp(candidate, "caller", _POINT, _DIRECTION) == expected
    checked = plan.check_native_observation(
        EffectScalarObservationRequest(_POINT, _DIRECTION)
    )
    assert checked.comparison.source == checked.comparison.staged == expected
    assert checked.comparison.status == "checked"


def test_ordinary_call_mutation_shifts_the_outward_address_without_changing_value():
    source = _compiler(_source(4, 4) + _OBSERVE).qiec_module
    assert source is not None
    selected = discharge_module(source)
    staged = selected.module
    owner = _entry(staged, "caller")
    (rewrite,) = selected.rewrites
    (generated,) = rewrite.companions
    (definition,) = (item for item in staged.computations if item.id == generated)
    mutant = _mutate_owner(
        staged,
        owner,
        lambda app: Call(
            callee=app.callee,
            name=definition.name,
            arguments=app.arguments,
            static_arguments=(),
            result_type=app.result_type,
            effects=definition.type.effects,
            origin=app.origin,
        ),
    )
    validate_module(mutant)
    runtime = RuntimeConfiguration(
        selections=(
            RuntimeSelection(
                provider="core", options={"handlers": {"accumulate": {"kind": "score"}}}
            ),
        ),
    )
    expected = _expected(4, 4)
    addresses = []
    for graph in (source, staged, mutant):
        assert exact_jvp(graph, "caller", _POINT, _DIRECTION) == expected
        result = run_named(
            graph, "observed", tuple(map(float, _POINT)), runtime=runtime
        )
        assert (
            tuple(item.item() for item in result.value) == (float(expected.value),) * 2
        )
        (event,) = (
            item
            for item in result.trace
            if item.event == "operation.requested"
            and item.detail["operation"] == str(SCORE_ADD)
        )
        addresses.append(event.detail["address"])
    original, compact, wrong = addresses
    assert original == compact
    assert original[0] == wrong[0] and original[2] == wrong[2] == ()
    assert original[1] == (("call", "mark#2"),)
    assert wrong[1] == (("call", "mark#6"),)


def test_wire_rechecks_the_actual_named_body_and_rejects_a_stale_plan():
    compiler = _compiler(_source(3, 4) + _ALIASES)
    plan = compiler.effect_plan("caller")
    staged = plan.discharge.module
    owner = _entry(staged, "caller")
    (rewrite,) = plan.discharge.rewrites
    (companion,) = rewrite.companions
    pure_alias = _entry(staged, "pair")
    ordinary_alias = _entry(staged, "ordinary_pair")
    assert pure_alias.type == ordinary_alias.type

    wrong_owner = _mutate_owner(
        staged, owner, lambda app: app.with_(callee=ordinary_alias.id)
    )
    missing = _mutate_owner(
        staged, owner, lambda app: app.with_(callee=ComputationId.derive("missing"))
    )
    missing_operand = _mutate_owner(
        staged, owner, lambda app: app.with_(arguments=app.arguments[:-1])
    )
    wrong_body = staged.with_(
        computations=tuple(
            item.with_(body=ordinary_alias.body) if item.id == companion else item
            for item in staged.computations
        )
    )
    for graph, error in (
        (wrong_owner, "address-inert definition"),
        (missing, "unknown computation"),
        (missing_operand, "parameter value"),
        (wrong_body, "address-inert definition"),
    ):
        with pytest.raises(KernelError, match=error):
            validate_module(loads(dumps(graph)))

    swapped = _mutate_owner(staged, owner, lambda app: app.with_(callee=pure_alias.id))
    validate_module(swapped)
    assert exact_jvp(swapped, "caller", _POINT, _DIRECTION) != _expected(3, 4)
    tampered_plan = replace(plan, discharge=plan.discharge.with_(module=swapped))
    with pytest.raises(ValueError, match="plan's checked discharge"):
        tampered_plan.check_native_observation(
            EffectScalarObservationRequest(_POINT, _DIRECTION)
        )


def test_single_operation_keeps_the_legacy_rewrite_and_wire_shape():
    source = _compiler(_source(1, 7)).qiec_module
    assert source is not None
    original = _entry(source, "caller")
    staged = discharge_module(source)
    (rewrite,) = staged.rewrites
    assert rewrite.method == "handler-discharge" and rewrite.companions == ()
    assert _entry(staged.module, "caller") == discharge_computation(original, source)
    wire = dumps(staged.module)
    assert "ApplyPure" not in wire
    assert (
        encoding_digest(staged.module)
        == "c8f819aa2756ba5f35471c656de19f9d2c88604948b5eabc1011beb7e73877d8"
    )


def test_target_stages_keep_legacy_small_artifacts_and_execute_the_pyro_source():
    parsed = parse(_source(3, 4))
    plan = Compiler(parsed).effect_plan("caller")
    assert plan.stages[0].stage == "recursive-state"
    expected = _expected(3, 4)

    stan = plan.check_target("stan", arguments=_POINT, direction=_DIRECTION)
    (stage,) = stan.stages
    assert stan.projection == "discharged"
    assert stage.stage == "handler-discharge" and stage.rewrite.companions == ()
    assert stan.native_jvp.source == stan.native_jvp.staged == expected
    assert stan.external_derivative.missing == ("external derivative unverified",)
    stan_artifact = transpile(parsed, target="stan")
    assert (
        plan.target_evidence("stan").artifact_digest
        == sha256(stan_artifact).hexdigest()
        == "968e1ee8c16e23c41e3eb413e3cd1cd7b83084e3525866d8e48c3e7490cf5ae6"
    )

    pyro = plan.target_evidence("pyro")
    assert pyro.projection == "source"
    assert pyro.stages[0].stage == "source-handler"
    pyro_artifact = transpile(parsed, target="pyro")
    # Pyro embeds the finite-position, complex-number and loop runtime for this source too.
    assert (
        pyro.artifact_digest
        == sha256(pyro_artifact).hexdigest()
        == "5bb0c49b2015b1e3d34bdbbeb16648cd41d9102f162b13c906c6dd8cd7d7e000"
    )
    namespace = {}
    exec(pyro_artifact, namespace)
    assert namespace["qiec_caller"](*map(float, _POINT)) == float(expected.value)
    arguments = tuple(
        torch.tensor(float(item), dtype=torch.float64, requires_grad=True)
        for item in _POINT
    )
    value = namespace["qiec_caller"](*arguments)
    derivatives = torch.autograd.grad(value, arguments)
    assert tuple(item.item() for item in derivatives) == (1.0, 12.0)
    assert sum(
        item.item() * float(seed)
        for item, seed in zip(derivatives, _DIRECTION, strict=True)
    ) == float(expected.tangent)


def test_target_and_expression_bounds_refuse_unavailable_transition_projection():
    small = parse(_source(3, 4) + _PROGRAM)
    small_plan = Compiler(small).effect_plan("measured")
    small_report = small_plan.target_helper_evidence("stan")
    assert small_report.emission.projection == "program-plan"
    assert [row.stage for row in small_report.helpers] == ["handler-discharge"]
    assert b"target +=normal_lpdf(output | mean,1);" in transpile(small, target="stan")

    large = parse(_source(48, 50) + _PROGRAM)
    large_plan = Compiler(large).effect_plan("measured")
    with pytest.raises(UnsupportedConstruct) as error:
        transpile(large, target="stan")
    refusals = tuple(error.value.kinds)
    assert any("qiec:capability:handle:caller" in item for item in refusals)
    assert any("2048 statements" in item for item in refusals)
    assert large_plan.target_evidence("stan").refusals == refusals

    source = _compiler(_source(3, 4)).qiec_module
    assert source is not None
    compact = discharge_module(source).module
    owner = _entry(compact, "caller")
    orphaned = checked_effect_plan(
        EffectLawBundle(module=compact, obligations=()), owner.id
    )
    for target in ("stan", "pyro"):
        receipt = orphaned.target_evidence(target)
        assert receipt.refusals == ("qiec:capability:pure-application:caller",)
        assert receipt.projection is None and receipt.artifact_digest is None
