"""Check scope, value, gradients and occurrence work of shared scalar suffixes."""

from fractions import Fraction
from hashlib import sha256

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    REAL,
    AttachmentId,
    AttachmentRef,
    Bind,
    Call,
    ExactJvp,
    Handle,
    Return,
    SharedForkLimit,
    SharedForkUnsupported,
    Var,
    discharge_module,
    dumps,
    exact_jvp,
    loads,
    run_named,
    specialize_shared_fork,
    validate_module,
)
from quivers.qiec import shared_continuation
from tests.qiec.content_digests import content_digest

_HEAD = """\
effect Fork
    choose : Real -> Real

instance fork : Fork

handler combine for Fork : Real -> Real [coverage=total, forwards=none, implementation=authored]
    choose(x : Real) resumes omega =>
        let left <- resume(0.5 * x - 0.25)
        let right <- resume(0.5 * x + 0.25)
        return left * (0.5 + 0.5 * right)

define subject(x : Real, base : Real) : Real !{} =
    handle fork with combine in
"""


def _source(depth):
    steps = "".join(
        f"        let state_{i} <- perform fork.choose({variable})\n"
        for i in range(depth)
        for variable in ("x" if not i else f"state_{i - 1}",)
    )
    return _HEAD + steps + f"        return (state_{depth - 1} + base + 2.0) / 8.0\n"


def _module(source):
    return Compiler(parse(source), module_name="shared-omega").qiec_module


def _owner(module):
    return next(item for item in module.computations if item.name == "subject")


def _oracle(depth, x, base, dx, dbase):
    if depth == 0:
        return (x + base + 2) / 8, (dx + dbase) / 8
    lv, ld = _oracle(depth - 1, x / 2 - Fraction(1, 4), base, dx / 2, dbase)
    rv, rd = _oracle(depth - 1, x / 2 + Fraction(1, 4), base, dx / 2, dbase)
    return lv * (1 + rv) / 2, (ld * (1 + rv) + lv * rd) / 2


def _preorder(depth, path=()):
    if depth:
        yield path
        yield from _preorder(depth - 1, path + (0,))
        yield from _preorder(depth - 1, path + (1,))


def _shot_order(depth, level=0):
    if depth:
        for side in (0, 1):
            yield level, side
            yield from _shot_order(depth - 1, level + 1)


def _count_terms(body):
    pending, count = [body], 0
    while pending:
        term = pending.pop()
        count += 1
        if isinstance(term, Bind):
            pending.extend((term.first, term.then))
        else:
            assert isinstance(term, Call | Return)
    return count


@pytest.mark.parametrize("depth", (2, 6, 10))
def test_closed_growth_retains_linear_code_and_executes_every_occurrence(depth):
    module = _module(_source(depth))
    owner = _owner(module)
    discharger = discharge_module(module)
    if depth == 10:
        assert discharger.module is module
        assert discharger.obstacle(owner.name).kind == "growth"
    else:
        assert discharger.obstacle(owner.name) is None

    plan = specialize_shared_fork(module, owner.id)
    assert isinstance(owner.body, Handle)
    assert plan.computation == owner.id
    assert (plan.instance, plan.handler) == (owner.body.instance, owner.body.handler)
    assert plan.operation == module.handlers[0].clauses[0].operation
    assert plan.source_digest == content_digest(module)
    assert len(plan.companions) == depth == len(set(plan.sites))
    assert (plan.request_count, plan.shot_count, plan.leaf_count) == (
        2**depth - 1,
        2 ** (depth + 1) - 2,
        2**depth,
    )
    payload = dumps(plan.module)
    reduced = loads(payload)
    assert dumps(reduced) == payload
    assert _owner(reduced).id == owner.id
    bodies = (owner.id, *plan.companions)
    owned = {item.id: item.body for item in reduced.computations}
    assert (
        sum(_count_terms(owned[i]) for i in bodies)
        == plan.retained_terms
        == 7 * depth + 1
    )
    call_sites = []
    for parent, child in zip(bodies[:-1], bodies[1:], strict=True):
        body = owned[parent]
        assert isinstance(body, Bind) and isinstance(body.then, Bind)
        left, next_ = body.then.first, body.then.then
        assert isinstance(next_, Bind)
        right = next_.first
        assert isinstance(left, Call) and isinstance(right, Call)
        assert left.callee == right.callee == child
        call_sites.append((str(left.origin.site_id()), str(right.origin.site_id())))
    assert len({site for row in call_sites for site in row}) == 2 * depth

    point = tuple(
        torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in (0.2, 0.3)
    )
    first, second = (
        run_named(candidate, owner.name, point, fuel=200_000)
        for candidate in (module, reduced)
    )
    expected, dx = _oracle(depth, 0.2, 0.3, 1.0, 0.0)
    _, dbase = _oracle(depth, 0.2, 0.3, 0.0, 1.0)
    for result in (first, second):
        assert float(result.value.detach()) == pytest.approx(expected, rel=1e-13)
        gradient = torch.autograd.grad(result.value, point)
        assert tuple(float(item) for item in gradient) == pytest.approx(
            (dx, dbase), rel=1e-12
        )

    paths = tuple(_preorder(depth))
    addresses = tuple(
        e.detail["address"] for e in first.trace if e.event == "operation.requested"
    )
    assert tuple((address[0], address[2]) for address in addresses) == tuple(
        (str(plan.sites[len(path)]), path) for path in paths
    )
    assert sum(e.event == "resumption.invoked" for e in first.trace) == plan.shot_count
    residual_calls = [
        e.detail
        for e in second.trace
        if e.event == "call.entered"
        and e.detail["callee"] in {str(identity) for identity in plan.companions}
    ]
    assert (
        len(residual_calls)
        == len({e["serial"] for e in residual_calls})
        == plan.shot_count
    )
    assert (
        sum(e["callee"] == str(plan.companions[-1]) for e in residual_calls)
        == plan.leaf_count
    )
    assert tuple(e["site"] for e in residual_calls) == tuple(
        call_sites[level][side] for level, side in _shot_order(depth)
    )
    assert all(e.event != "operation.requested" for e in second.trace)


def test_exact_regular_derivative_and_reused_dynamic_shot_mutant():
    source = _module(_source(3))
    owner = _owner(source)
    plan = specialize_shared_fork(source, owner.id)
    point = Fraction(1, 8), Fraction(3, 16)
    direction = Fraction(-2), Fraction(3)
    independent = ExactJvp(*_oracle(3, *point, *direction))
    assert exact_jvp(source, owner.name, point, direction) == independent
    assert exact_jvp(plan.module, owner.name, point, direction) == independent

    transformed = _owner(plan.module)
    prefix = transformed.body
    first = prefix.then
    second = first.then
    wrong = prefix.with_(
        then=first.with_(
            then=second.with_(
                first=Return(value=Var(local=first.binder)),
            )
        )
    )
    mutant = plan.module.with_(
        computations=(
            transformed.with_(body=wrong),
            *(item for item in plan.module.computations if item.id != owner.id),
        )
    )
    validate_module(mutant)
    assert _count_terms(wrong) == _count_terms(prefix)
    actual = exact_jvp(mutant, owner.name, point, direction)
    assert actual.value != independent.value and actual.tangent != independent.tangent
    result = run_named(mutant, owner.name, (0.2, 0.3))
    assert sum(e.event == "call.entered" for e in result.trace) < plan.shot_count


def test_caps_are_independent_and_checked_before_relocation(monkeypatch):
    source = _module(_source(3))
    owner = _owner(source)
    plan = specialize_shared_fork(source, owner.id, max_terms=22, max_shots=14)
    assert (plan.retained_terms, plan.shot_count) == (22, 14)

    def forbidden(*_args):
        pytest.fail("companion relocation occurs only after both caps pass")

    monkeypatch.setattr(shared_continuation, "_relocate", forbidden)
    with pytest.raises(SharedForkLimit, match="22 retained terms"):
        specialize_shared_fork(source, owner.id, max_terms=21, max_shots=14)
    with pytest.raises(SharedForkLimit, match="13 dynamic shots"):
        specialize_shared_fork(source, owner.id, max_terms=22, max_shots=13)


@pytest.mark.parametrize(
    "unsupported", ("branch", "draw", "old-response", "attachment")
)
def test_refuses_nonadmitted_reachable_bodies(unsupported):
    text = _source(3)
    if unsupported == "branch":
        target = "        return (state_2 + base + 2.0) / 8.0\n"
        text = text.replace(
            target,
            "        if state_2 > 0.0 then\n    "
            + target
            + "        else\n            return 0.0\n",
        )
    elif unsupported == "draw":
        text = "instance random : Random\n\n" + text.replace(
            "define subject(x : Real, base : Real) : Real !{}",
            "define subject(x : Real, base : Real) : Real !{random}",
        ).replace(
            "        return (state_2",
            '        let draw <- perform random.sample[Bool](site("live"), Bernoulli(probs=0.5))\n'
            "        return (state_2",
        )
    elif unsupported == "old-response":
        text = text.replace("return (state_2", "return (state_0")
    source = _module(text)
    owner = _owner(source)
    if unsupported == "attachment":
        assert isinstance(owner.body, Handle)
        chain = owner.body.computation
        layer_2 = chain.then
        layer_3 = layer_2.then
        terminal = Return(
            value=AttachmentRef(
                attachment=AttachmentId.derive("fixture-mutable-real"),
                type=REAL,
            )
        )
        body = chain.with_(then=layer_2.with_(then=layer_3.with_(then=terminal)))
        source = source.with_(
            computations=(owner.with_(body=owner.body.with_(computation=body)),)
        )
        validate_module(source)
    with pytest.raises(SharedForkUnsupported, match="shared fork needs"):
        specialize_shared_fork(source, owner.id)


def test_projected_shared_suffixes_execute_in_emitted_pyro(monkeypatch):
    from quivers.qiec import EffectLawBundle, checked_effect_plan
    from quivers.transpile import _entry as target_entry

    depth = 10
    module = _module(_source(depth))
    owner = _owner(module)
    shared = specialize_shared_fork(module, owner.id)
    artifacts = []
    emit = target_entry._emit_target

    def capture(plan, target):
        artifact = emit(plan, target)
        artifacts.append(artifact)
        return artifact

    monkeypatch.setattr(target_entry, "_emit_target", capture)
    report = checked_effect_plan(
        EffectLawBundle(module=shared.module, obligations=()), owner.id
    ).target_evidence("pyro")
    assert report.refusals == ()
    (artifact,) = artifacts
    assert sha256(artifact).hexdigest() == report.artifact_digest
    assert report.external_derivative.missing == ("external derivative unverified",)
    namespace = {}
    exec(artifact, namespace)

    point = (0.25, -0.125)
    args = tuple(
        torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in point
    )
    actual = namespace["qiec_subject"](*args)
    value, dx = _oracle(depth, *point, 1.0, 0.0)
    _, dbase = _oracle(depth, *point, 0.0, 1.0)
    assert actual.item() == pytest.approx(value, rel=1e-13)
    assert tuple(
        item.item() for item in torch.autograd.grad(actual, args)
    ) == pytest.approx((dx, dbase), rel=1e-12)
