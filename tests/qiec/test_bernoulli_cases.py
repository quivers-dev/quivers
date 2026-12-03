"""Check addressed Bernoulli laws across runtime constructor selections."""

from argparse import Namespace
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
from math import log

import pytest
import torch

from quivers.cli.run import main as run_cli
from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import Compiler, parse
from quivers.qiec import (
    RANDOM_SAMPLE,
    BernoulliRowReplay,
    BernoulliTensorAxis,
    Bind,
    Case,
    EvaluationError,
    JvpBoundaryError,
    JvpLimit,
    JvpUnsupported,
    NumberDomain,
    Perform,
    SiteEstimator,
    plan_bernoulli_batch,
    plan_bernoulli_gradient,
    sample_program,
)
from quivers.transpile import UnsupportedConstruct, transpile

_SOURCE = """\
object UnitInput : FinSet 1
object Output : Real 1

family Mode : Type
    constructor Left : Real -> Mode
    constructor Right : Real -> Mode

effect Gate
    tune : Real -> Real

instance gate : Gate
instance random : Random

handler adjust for Gate : Real -> Real [coverage=total, forwards=none, implementation=authored]
    tune(v : Real) resumes 1 =>
        resume(0.25 + 0.5 * v)

define mode(s : Real) : Mode !{} =
    if s > 0.0 then
        return (Left(s) : Mode)
    else
        return (Right(s) : Mode)

define sample_once(prob : Real) : Bool !{random} =
    perform random.sample[Bool](site("shared"), Bernoulli(probs=prob))

define choose(route : Mode, p : Real, q : Real) : Real !{gate, random} =
    case route motive => Real
        Left(offset) =>
            let chance <- perform gate.tune(p)
            let draw <- sample_once(chance)
            if draw then
                return offset + p + 1.0
            else
                return offset + p
        Right(offset) =>
            let chance <- perform gate.tune(q)
            let draw <- sample_once(chance)
            if draw then
                return offset + q + 2.0
            else
                return offset + q

define selected(s : Real, p : Real, q : Real) : Real !{random} =
    let route <- mode(s)
    handle gate with adjust in
        choose(route, p, q)

program picked(s : Real, p : Real, q : Real) : UnitInput -> Output
    let picked_value <- selected(s, p, q)
    return picked_value

export picked
"""
_DISJOINT = _SOURCE.replace(
    "let draw <- sample_once(chance)\n            if draw then\n                return offset + p",
    'let draw <- perform random.sample[Bool](site("left"), Bernoulli(probs=chance))\n'
    "            if draw then\n                return offset + p",
).replace(
    "let draw <- sample_once(chance)\n            if draw then\n                return offset + q",
    'let draw <- perform random.sample[Bool](site("right"), Bernoulli(probs=chance))\n'
    "            if draw then\n                return offset + q",
)
_POINTS = (
    (Fraction(1, 2), Fraction(1, 4), Fraction(3, 4)),
    (Fraction(-1, 2), Fraction(1, 4), Fraction(3, 4)),
)
_DIRECTIONS = ((2, -1, 3), (-3, 2, -2))
_COTANGENTS = (2, -3)


def _entry(module, name):
    return next(item for item in module.computations if item.name == name)


def _policy(perform):
    assert isinstance(perform, Perform)
    assert perform.request.origin.static_site is not None
    return SiteEstimator(site=perform.request.origin.static_site, estimator="enumerate")


def _source_policies(module, disjoint):
    if not disjoint:
        return (_policy(_entry(module, "sample_once").body),)
    case = _entry(module, "choose").body
    assert isinstance(case, Case)
    policies = []
    for branch in case.branches:
        assert isinstance(branch.body, Bind)
        assert isinstance(branch.body.then, Bind)
        policies.append(_policy(branch.body.then.first))
    return tuple(policies)


def _compile(source):
    compiler = Compiler(parse(source), module_name="addressed-bernoulli-case")
    module = compiler.qiec_module
    assert module is not None
    plan = compiler.effect_plan("selected")
    assert plan.discharge.obstacles == ()
    owner = _entry(module, "selected")
    assert owner.id in {rewrite.computation for rewrite in plan.discharge.rewrites}
    return compiler, module, plan.discharge.module, owner.id


def _oracle(point, bit):
    s, p, q = point
    branch = 1 if s > 0 else 2
    parameter = p if branch == 1 else q
    probability = Fraction(1, 4) + parameter / 2
    mass = probability if bit else 1 - probability
    value = s + parameter + branch * bit
    slope = (1, int(branch == 1), int(branch == 2))
    score = (1 if bit else -1) / (2 * mass)
    score_gradient = (0, score if branch == 1 else 0, score if branch == 2 else 0)
    return mass, value, slope, score_gradient


def _dot(left, right):
    return sum(x * y for x, y in zip(left, right, strict=True))


def _gradient(output, inputs):
    return tuple(
        0 if value is None else value.item()
        for value in torch.autograd.grad(output, inputs, allow_unused=True)
    )


def _inputs(point):
    return tuple(
        torch.tensor(float(value), dtype=torch.float64, requires_grad=True)
        for value in point
    )


def _requests(trace):
    return [
        event.detail["address"]
        for event in trace
        if event.event == "operation.requested"
        and event.detail["operation"] == str(RANDOM_SAMPLE)
    ]


class _ReplayScores(TensorBackend):
    """Record the actual conditioned Boolean seen by differentiable scoring."""

    def __init__(self):
        self.values = []

    def sample(self, distribution, rng):
        pytest.fail("the inactive branch requested an unconditioned draw")

    def log_prob(self, distribution, value, keep_batch):
        self.values.append(bool(value))
        return super().log_prob(distribution, value, keep_batch)


@pytest.mark.parametrize("disjoint", (False, True))
def test_native_discharge_and_public_pyro_keep_selected_site_and_live_score(disjoint):
    pyro = pytest.importorskip("pyro")
    source = _DISJOINT if disjoint else _SOURCE
    compiler, raw, discharged, _ = _compile(source)
    report = compiler.effect_plan("picked").check_target("pyro")
    assert report.projection == "program-plan" and report.helper_projection == "source"
    assert report.refusals == ()
    assert report.external_derivative.missing == ("external derivative unverified",)
    with pytest.raises(
        UnsupportedConstruct, match="requires the `case` QIEC capability"
    ):
        transpile(parse(source), target="stan")
    namespace = {"pyro": pyro}
    exec(transpile(parse(source), target="pyro"), namespace)
    policies = _source_policies(raw, disjoint)
    for row, point in enumerate(_POINTS):
        label = ("left", "right")[row] if disjoint else "shared"
        static = str(policies[row if disjoint else 0].site)
        calls = (("call", "picked#1"), ("call", "selected#2"), ("call", "choose#4"))
        if not disjoint:
            calls += (("call", "sample_once#5"),)
        for bit in (False, True):
            mass, value, slope, score = _oracle(point, bit)
            for module in raw, discharged:
                arguments = _inputs(point)
                backend = _ReplayScores()
                run = sample_program(
                    module,
                    "picked",
                    data=dict(zip(("s", "p", "q"), arguments, strict=True)),
                    sites={label: bit},
                    distributions=backend,
                )
                assert _requests(run.result.trace) == [(static, calls, ())]
                assert backend.values == [bit]
                assert run.value.item() == value
                assert run.log_joint.item() == pytest.approx(log(mass))
                assert _gradient(run.value, arguments) == slope
                assert _gradient(run.log_joint, arguments) == pytest.approx(score)
            arguments = _inputs(point)
            observed = torch.tensor(float(bit), dtype=torch.float64)
            model = pyro.poutine.condition(namespace["model"], data={label: observed})
            trace = pyro.poutine.trace(model).get_trace(*arguments)
            sites = {
                name: node
                for name, node in trace.nodes.items()
                if node["type"] == "sample"
            }
            assert tuple(sites) == (label,)
            assert sites[label]["value"].item() == bit
            target_value = trace.nodes["_RETURN"]["value"]
            assert target_value.item() == value
            target_score = trace.log_prob_sum()
            assert target_score.item() == pytest.approx(log(mass))
            assert _gradient(target_value, arguments) == slope
            assert _gradient(target_score, arguments) == pytest.approx(score)


def test_scalar_enumeration_and_fixed_batch_joint_jvp_vjp():
    _, raw, discharged, owner = _compile(_SOURCE)
    policies = _source_policies(raw, False)
    local = (
        str(policies[0].site),
        (("call", "choose#2"), ("call", "sample_once#3")),
        (),
    )
    batch = plan_bernoulli_batch(discharged, owner, "Items", (), _POINTS, policies)
    assert batch.shape == (local,)
    reverse_rows = plan_bernoulli_batch(
        discharged, owner, "Items", (), _POINTS[::-1], policies
    )
    assert reverse_rows.shape == batch.shape
    assert reverse_rows.expected.values == batch.expected.values[::-1]
    with pytest.raises(JvpBoundaryError, match="input-dependent equality boundary"):
        plan_bernoulli_gradient(
            discharged, owner, (0, *_POINTS[0][1:]), (1, 0, 0), policies
        )

    expected = []
    slopes = []
    for point, direction in zip(_POINTS, _DIRECTIONS, strict=True):
        atoms = [_oracle(point, bit) for bit in (False, True)]
        expected.append(sum(mass * value for mass, value, _, _ in atoms))
        slopes.append(
            tuple(
                sum(
                    mass * (slope[i] + value * score[i])
                    for mass, value, slope, score in atoms
                )
                for i in range(len(point))
            )
        )
        scalar = plan_bernoulli_gradient(discharged, owner, point, direction, policies)
        assert scalar.paths == 2 and len(scalar.visits) == 1
        assert scalar.visits[0].address == local
        assert scalar.visits[0].probability == atoms[1][0]
        assert (scalar.exact.value, scalar.exact.tangent) == (
            expected[-1],
            _dot(direction, slopes[-1]),
        )
    assert batch.expected.values == tuple(expected)
    assert batch.expected.jvp((), _DIRECTIONS) == tuple(
        _dot(gradient, direction)
        for gradient, direction in zip(slopes, _DIRECTIONS, strict=True)
    )
    assert batch.expected.vjp(_COTANGENTS).rows == tuple(
        tuple(c * slope for slope in gradient)
        for c, gradient in zip(_COTANGENTS, slopes, strict=True)
    )

    total_mass = 0
    for bits in product((False, True), repeat=2):
        tapes = tuple(
            next(path.tape for path in paths if path.tape.choices == ((local, bit),))
            for bit, paths in zip(bits, batch.paths, strict=True)
        )
        assert tuple(tape.addresses for tape in tapes) == (
            (("Items", 0, local),),
            (("Items", 1, local),),
        )
        result = batch.replay(tapes)
        first, second = (
            _oracle(point, bit) for point, bit in zip(_POINTS, bits, strict=True)
        )
        assert result.probability == first[0] * second[0]
        assert result.linearization.values == (first[1], second[1])
        assert result.linearization.jvp((), _DIRECTIONS) == (
            _dot(first[2], _DIRECTIONS[0]),
            _dot(second[2], _DIRECTIONS[1]),
        )
        assert result.linearization.vjp(_COTANGENTS).rows == (
            tuple(_COTANGENTS[0] * x for x in first[2]),
            tuple(_COTANGENTS[1] * x for x in second[2]),
        )
        total_mass += result.probability
        wrong = replace(
            tapes[1], choices=(((local[0], local[1][1:], local[2]), bits[1]),)
        )
        with pytest.raises(ValueError, match="original addresses"):
            batch.replay((tapes[0], wrong))
    assert total_mass == 1


def test_disjoint_arms_are_scalar_but_refuse_a_fixed_batch():
    _, raw, discharged, owner = _compile(_DISJOINT)
    policies = _source_policies(raw, True)
    for point, policy in zip(_POINTS, policies, strict=True):
        plan = plan_bernoulli_gradient(discharged, owner, point, (1, 0, 0), (policy,))
        assert plan.visits[0].address == (str(policy.site), (("call", "choose#2"),), ())
        assert [visit.probability for visit in plan.visits] == [_oracle(point, True)[0]]
    with pytest.raises(JvpUnsupported, match="unreached sites"):
        plan_bernoulli_batch(discharged, owner, "Items", (), _POINTS, policies)


def _mutated_source(mutation):
    source = _SOURCE
    if mutation == "shift_address":
        source = source.replace(
            "define choose(",
            "define identity(x : Real) : Real !{} =\n    return x\n\ndefine choose(",
        ).replace(
            "let chance <- perform gate.tune(q)\n            let draw <- sample_once(chance)",
            "let chance <- perform gate.tune(q)\n"
            "            let same <- identity(chance)\n"
            "            let draw <- sample_once(same)",
        )
    elif mutation == "duplicate_draw":
        source = source.replace(
            "let chance <- perform gate.tune(q)\n            let draw <- sample_once(chance)",
            "let chance <- perform gate.tune(q)\n"
            "            let ignored <- sample_once(chance)\n"
            "            let draw <- sample_once(chance)",
        )
    else:
        source = source.replace("return (Right(s) : Mode)", "return (Left(s) : Mode)")
    return source


@pytest.mark.parametrize(
    "mutation", ("shift_address", "duplicate_draw", "select_wrong_case")
)
def test_reached_source_mutations_separate_addresses_and_measure(mutation):
    source = _mutated_source(mutation)
    _, raw, discharged, owner = _compile(source)
    policies = _source_policies(raw, False)
    right = _POINTS[1]
    chosen = plan_bernoulli_gradient(discharged, owner, right, (1, 0, 0), policies)
    if mutation == "select_wrong_case":
        assert chosen.paths == 2
        assert chosen.exact.value != sum(
            mass * value
            for mass, value, _, _ in (_oracle(right, bit) for bit in (False, True))
        )
        assert chosen.visits[0].probability == Fraction(3, 8)
        return
    if mutation == "shift_address":
        assert chosen.paths == 2
        assert chosen.visits[0].address[1][-1] == ("call", "sample_once#4")
        assert chosen.visits[0].probability == Fraction(5, 8)
    else:
        assert chosen.paths == 4
        assert {visit.address[1][-1] for visit in chosen.visits} == {
            ("call", "sample_once#3"),
            ("call", "sample_once#4"),
        }
        assert {visit.probability for visit in chosen.visits} == {Fraction(5, 8)}
    with pytest.raises(JvpUnsupported, match="same ordered draw addresses"):
        plan_bernoulli_batch(discharged, owner, "Items", (), _POINTS, policies)


def test_public_cli_replays_selected_constructor_site(tmp_path, capsys):
    path = tmp_path / "selected.qvr"
    path.write_text(_DISJOINT)
    args = Namespace(
        file=path,
        computation="picked",
        arguments=("-0.5", "0.25", "0.75"),
        site=("right=true",),
        json=True,
    )
    assert run_cli(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["value"] == 2.25 and result["log_joint"] == pytest.approx(
        log(Fraction(5, 8))
    )
    requests = [
        event["detail"]["address"]
        for event in result["trace"]
        if event["event"] == "operation.requested"
        and event["detail"]["operation"] == str(RANDOM_SAMPLE)
    ]
    assert len(requests) == 1 and requests[0][1][-1] == ["call", "choose#4"]
    record = tmp_path / "run.json"
    record.write_text(json.dumps(result))
    args.site = ()
    args.replay = str(record)
    assert run_cli(args) == 0
    replayed = json.loads(capsys.readouterr().out)
    assert replayed["value"] == result["value"]
    assert replayed["log_joint"] == result["log_joint"]

    args.replay = None
    args.site = ("right=true", "left=false")
    assert run_cli(args) == 1
    assert "left" in capsys.readouterr().out


def _tensor_case(source=_SOURCE, *, shared_arity=0):
    _, raw, module, identity = _compile(source)
    site = _source_policies(raw, False)[0].site
    address = (str(site), (("call", "choose#2"), ("call", "sample_once#3")), ())
    return BernoulliTensorAxis(module, identity, "Items", shared_arity), address


def _tapes_at(address, bits):
    return tuple(
        BernoulliRowReplay("Items", row, ((address, bit),))
        for row, bit in enumerate(bits)
    )


def _tensor(value):
    return torch.tensor(value, dtype=torch.float64)


@pytest.mark.parametrize("nrows", (4, 16, 64, 256))
def test_physical_cohorts_match_independent_joint_and_derivatives(nrows):
    axis, address = _tensor_case()
    points = _POINTS * (nrows // 2)
    rows = _tensor(points)
    shared = _tensor([])
    bits = (False, True, True, False) * (nrows // 4)
    tapes = _tapes_at(address, bits)
    atoms = [_oracle(point, bit) for point, bit in zip(points, bits, strict=True)]
    actual = axis.replay(shared, rows, tapes)
    assert actual.tapes == tapes
    assert [tape.addresses for tape in tapes] == [
        (("Items", row, address),) for row in range(nrows)
    ]
    assert (actual.source_passes, actual.source_steps, actual.lane_steps) == (
        4,
        100,
        25 * nrows,
    )
    torch.testing.assert_close(actual.values, _tensor([atom[1] for atom in atoms]))
    scores = _tensor([atom[0] for atom in atoms]).log()
    torch.testing.assert_close(actual.log_scores[:, 0], scores)
    torch.testing.assert_close(actual.log_scores.sum().exp(), scores.exp().prod())

    def replay(inputs):
        result = axis.replay(shared, inputs, tapes)
        return result.values, result.log_scores[:, 0]

    seeds = torch.arange(1, nrows * 3 + 1, dtype=torch.float64).reshape(nrows, 3) / 8
    value_partial = _tensor([atom[2] for atom in atoms])
    score_partial = _tensor([atom[3] for atom in atoms])
    _, (values, log_scores) = torch.func.jvp(replay, (rows,), (seeds,))
    torch.testing.assert_close(values, (seeds * value_partial).sum(1))
    torch.testing.assert_close(log_scores, (seeds * score_partial).sum(1))
    _, backward = torch.func.vjp(replay, rows)
    (row_adjoint,) = backward((seeds[:, 0], seeds[:, 2]))
    torch.testing.assert_close(
        row_adjoint, seeds[:, :1] * value_partial + seeds[:, 2:] * score_partial
    )
    with pytest.raises(ValueError, match="axis and address order"):
        axis.replay(shared, rows, tapes[::-1])


def test_physical_cohort_sampling_draws_once_in_original_row_order(monkeypatch):
    axis, address = _tensor_case()
    points = tuple(
        (s, Fraction(i + 1, 35), Fraction(31 - i, 35))
        for i, (s, _, _) in enumerate(_POINTS * 16)
    )
    rows = _tensor(points)
    expected_probs = _tensor([_oracle(point, True)[0] for point in points])
    bernoulli = torch.bernoulli
    draws = []

    def record(probs, *, generator):
        draws.append(probs.detach().clone())
        return bernoulli(probs, generator=generator)

    monkeypatch.setattr(torch, "bernoulli", record)
    seed = 53
    result = axis.sample(
        _tensor([]), rows, generator=torch.Generator().manual_seed(seed)
    )
    assert len(draws) == 1
    torch.testing.assert_close(draws[0], expected_probs)
    bits = tuple(
        bernoulli(expected_probs, generator=torch.Generator().manual_seed(seed))
        .bool()
        .tolist()
    )
    assert result.tapes == _tapes_at(address, bits)
    assert result.source_passes == 6
    assert result.source_steps == 138
    assert result.lane_steps == 44 * len(points)
    replay = axis.replay(_tensor([]), rows, result.tapes)
    torch.testing.assert_close(result.values, replay.values)
    torch.testing.assert_close(result.log_scores, replay.log_scores)


def test_physical_cohort_skips_partial_arms_and_empty_subsets():
    source = _SOURCE.replace("return offset + q + 2.0", "return offset + q + 2.0 / q")
    axis, address = _tensor_case(source)
    points = tuple((s, p, 0) for s, p, _ in _POINTS)
    rows = _tensor(points)
    selected = axis.replay(_tensor([]), rows, _tapes_at(address, (True, False)))
    torch.testing.assert_close(selected.values, _tensor([1.75, -0.5]))
    assert selected.source_passes == 2
    with pytest.raises(EvaluationError, match="div_real divides by zero"):
        axis.replay(_tensor([]), rows, _tapes_at(address, (True, True)))

    for row, bit in ((0, True), (1, False)):
        local = rows[row].expand(16, 3)
        only = axis.replay(_tensor([]), local, _tapes_at(address, (bit,) * 16))
        assert only.source_passes == 1
        assert only.lane_steps == 16 * only.source_steps
    with pytest.raises(ValueError, match="source arity"):
        axis.replay(_tensor([]), rows[:0], ())
    with pytest.raises(JvpBoundaryError, match="selector.*equality boundary"):
        axis.replay(
            _tensor([]), _tensor([(0, 0.25, 0.75)]), _tapes_at(address, (False,))
        )


def test_physical_cohorts_keep_shared_differentiation_and_total_fuel():
    source = _SOURCE.replace(
        "define selected(s : Real, p : Real, q : Real)",
        "define selected(p : Real, s : Real, q : Real)",
    ).replace("selected(s, p, q)", "selected(p, s, q)")
    _, raw, module, identity = _compile(source)
    axis, address = _tensor_case(source, shared_arity=1)
    shared = _tensor([0.25])
    rows = _tensor([(s, q) for s, _, q in _POINTS])
    tapes = _tapes_at(address, (True, False))

    def values_and_scores(s, x):
        result = axis.replay(s, x, tapes)
        return result.values, result.log_scores[:, 0]

    _, transpose = torch.func.vjp(values_and_scores, shared, rows)
    adjoint, local = transpose((_tensor([3, 4]), _tensor([2, 5])))
    torch.testing.assert_close(adjoint, _tensor([3 + 2 * Fraction(4, 3)]))
    torch.testing.assert_close(local, _tensor([[3, 0], [4, 4 - 5 * Fraction(4, 3)]]))
    actual = axis.replay(shared, rows, tapes)
    assert actual.source_passes == 2
    assert actual.lane_steps == actual.source_steps
    for count in (actual.source_steps - 1, actual.source_steps):
        limited = BernoulliTensorAxis(module, identity, "Items", 1, fuel=count)
        if count < actual.source_steps:
            with pytest.raises(JvpLimit):
                limited.replay(shared, rows, tapes)
        else:
            assert limited.replay(shared, rows, tapes).source_steps == count


def test_physical_cohorts_check_full_source_address_before_sampling():
    axis, address = _tensor_case(_mutated_source("shift_address"))
    rows = _tensor(_POINTS)
    shared = _tensor([])
    with pytest.raises(ValueError, match="original request order"):
        axis.replay(shared, rows, _tapes_at(address, (True, False)))
    generator = torch.Generator().manual_seed(17)
    initial = generator.get_state()
    with pytest.raises(JvpUnsupported, match="one common original draw address"):
        axis.sample(shared, rows, generator=generator)
    assert torch.equal(initial, generator.get_state())

    for source in (_DISJOINT, _mutated_source("duplicate_draw")):
        _, _, module, identity = _compile(source)
        with pytest.raises(JvpUnsupported, match="cannot enter call `mode`"):
            BernoulliTensorAxis(module, identity, "Items", 0)


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_physical_cohort_uses_the_native_probability_score_across_logit_clamps(dtype):
    source = _SOURCE.replace("resume(0.25 + 0.5 * v)", "resume(v)")
    axis, address = _tensor_case(source)
    _, raw, _, _ = _compile(source)
    epsilon = torch.finfo(dtype).eps
    probabilities = (
        2 * epsilon,
        epsilon,
        epsilon / 256,
        1 - 2 * epsilon,
        1 - epsilon,
        1 - epsilon / 2,
    )
    rows = torch.tensor(
        [[0.5, p, 0.75] for p in probabilities], dtype=dtype
    ).requires_grad_()
    bits = tuple(p < 0.5 for p in probabilities)
    mass = tuple(
        p if bit else 1 - p for p, bit in zip(probabilities, bits, strict=True)
    )
    slope = tuple((1 if bit else -1) / m for bit, m in zip(bits, mass, strict=True))
    result = axis.replay(rows.new_empty(0), rows, _tapes_at(address, bits))
    torch.testing.assert_close(
        result.log_scores[:, 0], rows.new_tensor([log(m) for m in mass])
    )
    (gradient,) = torch.autograd.grad(result.log_scores.sum(), rows)
    torch.testing.assert_close(gradient, rows.new_tensor([[0, g, 0] for g in slope]))

    for position, bit in enumerate(bits):
        point = rows[position].detach().requires_grad_()
        run = sample_program(
            raw,
            "picked",
            data=dict(zip(("s", "p", "q"), point, strict=True)),
            sites={"shared": bit},
            distributions=TensorBackend(),
            numbers=NumberDomain.of(point),
        )
        (native_gradient,) = torch.autograd.grad(run.log_joint, point)
        torch.testing.assert_close(run.log_joint, result.log_scores[position, 0])
        torch.testing.assert_close(native_gradient, gradient[position])


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_physical_cohort_refuses_unrepresentable_reached_score_slopes(dtype):
    axis, address = _tensor_case(_SOURCE.replace("resume(0.25 + 0.5 * v)", "resume(v)"))
    subnormal = torch.nextafter(
        torch.tensor(0.0, dtype=dtype), torch.tensor(1.0, dtype=dtype)
    )
    assert subnormal > 0 and torch.isfinite(subnormal.log())
    assert not torch.isfinite(subnormal.reciprocal())
    rows = torch.tensor(
        [[0.5, subnormal.item(), 0.75], [-0.5, subnormal.item(), 0.75]], dtype=dtype
    )
    shared = rows.new_empty(0)
    with pytest.raises(
        JvpUnsupported, match="score derivative.*outside working precision"
    ):
        axis.replay(shared, rows, _tapes_at(address, (True, False)))
    observed = axis.replay(shared, rows, _tapes_at(address, (False, False)))
    torch.testing.assert_close(observed.log_scores, rows.new_tensor([[0], [log(0.25)]]))
    generator = torch.Generator().manual_seed(17)
    initial = generator.get_state()
    with pytest.raises(
        JvpUnsupported, match="score derivative.*outside working precision"
    ):
        axis.sample(shared, rows, generator=generator)
    assert torch.equal(initial, generator.get_state())
    inactive = axis.sample(shared, rows[1:], generator=generator)
    assert inactive.source_passes == 2


def _disjoint_axis(source, points, *, distinct_sites=True, **options):
    _, raw, module, identity = _compile(source)
    policies = _source_policies(raw, distinct_sites)
    addresses = tuple(
        plan_bernoulli_gradient(
            module,
            identity,
            point,
            (1, 0, 0),
            (policies[int(point[0] < 0) if distinct_sites else 0],),
        )
        .visits[0]
        .address
        for point in points
    )
    return BernoulliTensorAxis(
        module, identity, "Items", 0, allow_disjoint_replay=True, **options
    ), addresses


def _disjoint_tapes(addresses, bits):
    return tuple(
        BernoulliRowReplay("Items", row, ((address, bit),))
        for row, (address, bit) in enumerate(zip(addresses, bits, strict=True))
    )


def test_disjoint_replay_matches_all_sixteen_original_addressed_histories():
    points = _POINTS + (
        (Fraction(-3, 8), Fraction(1, 8), Fraction(1, 2)),
        (Fraction(3, 8), Fraction(3, 4), Fraction(1, 4)),
    )
    axis, addresses = _disjoint_axis(_DISJOINT, points)
    assert addresses[0] == addresses[3] and addresses[1] == addresses[2]
    assert addresses[0][0] != addresses[1][0]
    assert addresses[0][1] == addresses[1][1] == (("call", "choose#2"),)
    rows = _tensor(points)
    shared = _tensor([])
    seeds = _tensor(((2, -1, 3), (-3, 2, -2), (1, 4, -7), (-2, -3, 4)))
    total_mass = Fraction(0)
    for bits in product((False, True), repeat=len(points)):
        tapes = _disjoint_tapes(addresses, bits)
        atoms = tuple(_oracle(p, b) for p, b in zip(points, bits, strict=True))
        expected_values = _tensor([atom[1] for atom in atoms])
        expected_log = _tensor([log(atom[0]) for atom in atoms])
        values_partial = _tensor([atom[2] for atom in atoms])
        score_partial = _tensor([atom[3] for atom in atoms])
        actual = axis.replay(shared, rows, tapes)
        assert actual.tapes == tapes
        assert actual.source_passes == len(
            {(p[0] > 0, bit) for p, bit in zip(points, bits, strict=True)}
        )
        torch.testing.assert_close(actual.values, expected_values)
        torch.testing.assert_close(actual.log_scores[:, 0], expected_log)

        def action(inputs):
            result = axis.replay(shared, inputs, tapes)
            return result.values, result.log_scores[:, 0]

        _, (values_tangent, score_tangent) = torch.func.jvp(action, (rows,), (seeds,))
        torch.testing.assert_close(values_tangent, (values_partial * seeds).sum(1))
        torch.testing.assert_close(score_tangent, (score_partial * seeds).sum(1))
        _, transpose = torch.func.vjp(action, rows)
        (adjoints,) = transpose((seeds[:, 0], seeds[:, 2]))
        torch.testing.assert_close(
            adjoints, values_partial * seeds[:, :1] + score_partial * seeds[:, 2:]
        )
        mass = Fraction(1)
        for atom in atoms:
            mass *= atom[0]
        total_mass += mass
    assert total_mass == 1


def test_disjoint_replay_uses_full_addresses_even_with_the_same_labels():
    source = _DISJOINT.replace('site("left")', 'site("reading")').replace(
        'site("right")', 'site("reading")'
    )
    axis, addresses = _disjoint_axis(source, _POINTS)
    assert addresses[0][0] != addresses[1][0]
    assert addresses[0][1:] == addresses[1][1:]
    shared = _tensor([])
    rows = _tensor(_POINTS)
    tapes = _disjoint_tapes(addresses, (True, True))
    assert axis.replay(shared, rows, tapes).tapes == tapes
    with pytest.raises(ValueError, match="original request order"):
        axis.replay(shared, rows, _disjoint_tapes(addresses[::-1], (True, True)))

    shifted, scoped = _disjoint_axis(
        _mutated_source("shift_address"), _POINTS, distinct_sites=False
    )
    # One lexical site also has distinct chronological call frames.
    assert scoped[0][0] == scoped[1][0] and scoped[0][1] != scoped[1][1]
    tapes = _disjoint_tapes(scoped, (True, False))
    assert shifted.replay(shared, rows, tapes).tapes == tapes
    with pytest.raises(ValueError, match="original request order"):
        shifted.replay(shared, rows, _disjoint_tapes(scoped[::-1], (True, False)))


def test_disjoint_replay_separates_equal_value_wrong_site_score_derivative():
    points = tuple((s, p, p) for s, p, _ in _POINTS)
    correct, addresses = _disjoint_axis(_DISJOINT, points)
    mutant, same_addresses = _disjoint_axis(
        _DISJOINT.replace(
            "let chance <- perform gate.tune(p)",
            "let chance <- perform gate.tune(q)",
            1,
        ),
        points,
    )
    assert addresses == same_addresses
    shared = _tensor([])
    rows = _tensor(points)
    tapes = _disjoint_tapes(addresses, (True, True))
    a = correct.replay(shared, rows, tapes)
    b = mutant.replay(shared, rows, tapes)
    assert a.tapes == b.tapes
    torch.testing.assert_close(a.values, b.values)
    torch.testing.assert_close(a.log_scores, b.log_scores)

    def slope(axis):
        _, tangent = torch.func.jvp(
            lambda x: axis.replay(shared, x, tapes).log_scores[:, 0],
            (rows,),
            (_tensor(((0, 1, 0), (0, 1, 0))),),
        )
        return tangent

    torch.testing.assert_close(slope(correct), _tensor((Fraction(4, 3), 0)))
    torch.testing.assert_close(slope(mutant), _tensor((0, 0)))


def test_disjoint_replay_preflights_cohorts_fuel_and_sampling(monkeypatch):
    axis, addresses = _disjoint_axis(_DISJOINT, _POINTS)
    shared = _tensor([])
    rows = _tensor(_POINTS * 2)
    bits = (False, False, True, True)
    tapes = _disjoint_tapes(addresses * 2, bits)
    original = axis.replay(shared, rows, tapes)
    assert original.source_passes == 4 and original.lane_steps == original.source_steps
    repeated = axis.replay(
        shared, rows.repeat(32, 1), _disjoint_tapes(addresses * 64, bits * 32)
    )
    assert repeated.source_passes == 4
    assert repeated.source_steps == original.source_steps
    assert repeated.lane_steps == 32 * original.lane_steps
    torch.testing.assert_close(repeated.values, original.values.repeat(32))
    torch.testing.assert_close(repeated.log_scores, original.log_scores.repeat(32, 1))
    limited, _ = _disjoint_axis(_DISJOINT, _POINTS, fuel=original.source_steps - 1)
    with pytest.raises(JvpLimit, match="budget of .* steps"):
        limited.replay(shared, rows, tapes)

    with pytest.raises(ValueError, match="each constructor cohort"):
        axis.replay(
            shared,
            rows,
            _disjoint_tapes((*addresses, addresses[1], addresses[1]), bits),
        )
    third = (addresses[0][0], addresses[0][1] + (("call", "wrong#3"),), ())
    with pytest.raises(ValueError, match="at most two original addresses"):
        axis.replay(
            shared, rows, _disjoint_tapes((*addresses, third, addresses[1]), bits)
        )
    with pytest.raises(ValueError, match="one addressed draw per row"):
        axis.replay(shared, rows, (replace(tapes[0], choices=()), *tapes[1:]))
    with pytest.raises(ValueError, match="axis and address order"):
        axis.replay(shared, rows, tapes[::-1])

    def unexpected_rng(*_args, **_kwargs):
        pytest.fail("disjoint replay must not sample")

    monkeypatch.setattr(torch, "bernoulli", unexpected_rng)
    generator = torch.Generator().manual_seed(17)
    state = generator.get_state()
    with pytest.raises(JvpUnsupported, match="supports replay only"):
        axis.sample(shared, rows, generator=generator)
    assert torch.equal(state, generator.get_state())
    axis.replay(shared, rows, tapes)


def test_disjoint_replay_keeps_the_selected_partial_branch_lazy():
    _, addresses = _disjoint_axis(_DISJOINT, _POINTS)
    source = _DISJOINT.replace("return offset + q + 2.0", "return offset + q + 2.0 / q")
    _, _, module, identity = _compile(source)
    axis = BernoulliTensorAxis(module, identity, "Items", 0, allow_disjoint_replay=True)
    rows = _tensor([(s, p, 0) for s, p, _ in _POINTS])
    shared = _tensor([])
    selected = axis.replay(shared, rows, _disjoint_tapes(addresses, (True, False)))
    torch.testing.assert_close(selected.values, _tensor((1.75, -0.5)))
    with pytest.raises(EvaluationError, match="div_real divides by zero"):
        axis.replay(shared, rows, _disjoint_tapes(addresses, (True, True)))
    with pytest.raises(JvpBoundaryError, match="selector.*equality boundary"):
        axis.replay(
            shared,
            _tensor(((0, 0.25, 0.75),)),
            _disjoint_tapes(addresses[:1], (False,)),
        )

    duplicate = _DISJOINT.replace(
        'let draw <- perform random.sample[Bool](site("left"), Bernoulli(probs=chance))',
        'let forgotten <- perform random.sample[Bool](site("extra"), Bernoulli(probs=chance))\n'
        '            let draw <- perform random.sample[Bool](site("left"), Bernoulli(probs=chance))',
    )
    _, _, module, identity = _compile(duplicate)
    with pytest.raises(JvpUnsupported):
        BernoulliTensorAxis(module, identity, "Items", 0, allow_disjoint_replay=True)


# The first parameter is shared. The other two are physical row inputs.
_PLAN_DISJOINT = (
    _DISJOINT.replace('site("left")', 'site("reading")')
    .replace('site("right")', 'site("reading")')
    .replace("(s : Real, p : Real, q : Real)", "(p : Real, s : Real, q : Real)")
    .replace("selected(s, p, q)", "selected(p, s, q)")
)
_SHARED_POINT = Fraction(1, 4)
_LOCAL_POINTS = ((Fraction(1, 2), Fraction(1, 4)), (Fraction(-1, 2), Fraction(3, 4)))
_SHARED_DOT = -1
_LOCAL_DOTS = ((2, 3), (-3, -2))


def _plan_disjoint_replay(source):
    parsed = parse(source)
    compiler = Compiler(parsed)
    plan = compiler.effect_plan("selected")
    policies = _source_policies(plan.bundle.module, True)
    addresses = tuple(
        (str(policy.site), (("call", "choose#2"),), ()) for policy in policies
    )
    assert addresses[0][0] != addresses[1][0]
    return compiler, plan, addresses


def _plan_replay(plan, tapes, **options):
    return plan.check_bernoulli_tensor_replay(
        "Items",
        _tensor((_SHARED_POINT,)),
        _tensor(_LOCAL_POINTS),
        tapes,
        shared_direction=_tensor((_SHARED_DOT,)),
        row_directions=_tensor(_LOCAL_DOTS),
        **options,
    )


def _emitted_disjoint_model(compiler, source):
    program = compiler.effect_plan("picked")
    artifact = transpile(parse(source), target="pyro")
    receipt = program.target_evidence("pyro")
    assert program.verify_target_evidence(receipt, artifact=artifact) == receipt
    assert (receipt.projection, receipt.helper_projection) == ("program-plan", "source")
    assert receipt.external_derivative.missing == ("external derivative unverified",)
    namespace = {}
    exec(artifact, namespace)
    return namespace["model"]


def _external_replay(pyro, model, point, bit):
    args = _inputs(point)
    selection = {"reading": args[0].new_tensor(float(bit))}
    trace = pyro.poutine.trace(pyro.poutine.condition(model, data=selection)).get_trace(
        *args
    )
    assert [name for name, node in trace.nodes.items() if node["type"] == "sample"] == [
        "reading"
    ]
    site = trace.nodes["reading"]
    assert site["is_observed"] and site["value"].item() == bit
    return (
        args,
        trace.nodes["_RETURN"]["value"],
        trace.log_prob_sum(),
        site["infer"]["qiec_address"],
    )


def _directional(value, inputs, direction):
    return _dot(direction, _gradient(value, inputs))


def test_disjoint_effect_plan_matches_source_and_target_for_every_joint_tape():
    pyro = pytest.importorskip("pyro")
    compiler, plan, addresses = _plan_disjoint_replay(_PLAN_DISJOINT)
    model = _emitted_disjoint_model(compiler, _PLAN_DISJOINT)
    points = tuple((_SHARED_POINT, s, q) for s, q in _LOCAL_POINTS)
    directions = tuple((_SHARED_DOT, ds, dq) for ds, dq in _LOCAL_DOTS)
    outer = (("call", "picked#1"), ("call", "selected#2"), ("call", "choose#4"))
    expected_value = [Fraction(), Fraction()]
    expected_jvp = [Fraction(), Fraction()]
    joint_mass = Fraction()
    for bits in product((False, True), repeat=2):
        tapes = _disjoint_tapes(addresses, bits)
        checked = _plan_replay(plan, tapes, allow_disjoint_replay=True)
        assert checked.allow_disjoint_replay and checked.computation == plan.computation
        assert checked.replay.tapes == tapes
        assert checked.replay.source_passes == 2
        assert checked.replay.lane_steps == checked.replay.source_steps > 0

        atoms = []
        for i, (point, direction, bit) in enumerate(
            zip(points, directions, bits, strict=True)
        ):
            p, s, q = point
            dp, ds, dq = direction
            mass, value, gradient, score_gradient = _oracle((s, p, q), bit)
            value_tangent = _dot(gradient, (ds, dp, dq))
            score_tangent = _dot(score_gradient, (ds, dp, dq))
            atoms.append((mass, value, value_tangent, score_tangent))
            assert checked.replay.values[i].item() == value
            assert checked.value_jvp[i].item() == value_tangent
            assert checked.replay.log_scores[i, 0].item() == pytest.approx(
                log(mass), abs=1e-14
            )
            assert checked.log_score_jvp[i, 0].item() == pytest.approx(
                score_tangent, abs=1e-14
            )

            args, returned, score, address = _external_replay(pyro, model, point, bit)
            assert address == addresses[i] == tapes[i].choices[0][0]
            assert returned.item() == value
            assert score.item() == pytest.approx(log(mass), abs=1e-14)
            assert _directional(returned, args, direction) == value_tangent
            assert _directional(score, args, direction) == pytest.approx(
                score_tangent, abs=1e-14
            )

            for graph in (plan.bundle.module, plan.discharge.module):
                args = _inputs(point)
                backend = _ReplayScores()
                run = sample_program(
                    graph,
                    "picked",
                    data=dict(zip(("p", "s", "q"), args, strict=True)),
                    sites={"reading": bit},
                    distributions=backend,
                )
                assert backend.values == [bit]
                assert _requests(run.result.trace) == [(addresses[i][0], outer, ())]
                assert run.value.item() == value
                assert run.log_joint.item() == pytest.approx(log(mass), abs=1e-14)
                assert _directional(run.value, args, direction) == value_tangent
                assert _directional(run.log_joint, args, direction) == pytest.approx(
                    score_tangent, abs=1e-14
                )

        mass = atoms[0][0] * atoms[1][0]
        joint_mass += mass
        joint_score_dot = sum(atom[3] for atom in atoms)
        for i, (_, value, derivative, _) in enumerate(atoms):
            expected_value[i] += mass * value
            expected_jvp[i] += mass * (derivative + value * joint_score_dot)

    # E[s + p + B] and E[s + q + 2B] at Bernoulli rates 3/8 and 5/8.
    assert joint_mass == 1
    assert expected_value == [Fraction(9, 8), Fraction(3, 2)]
    assert expected_jvp == [Fraction(1, 2), Fraction(-7)]


def test_disjoint_effect_plan_separates_equal_value_wrong_score_and_tape():
    pyro = pytest.importorskip("pyro")
    _, plan, addresses = _plan_disjoint_replay(_PLAN_DISJOINT)
    tapes = _disjoint_tapes(addresses, (True, True))
    with pytest.raises(JvpUnsupported, match="cannot enter call"):
        _plan_replay(plan, tapes)
    with pytest.raises(ValueError, match="original request order"):
        _plan_replay(
            plan,
            _disjoint_tapes(addresses[::-1], (True, True)),
            allow_disjoint_replay=True,
        )
    with pytest.raises(ValueError, match="allow_disjoint_replay must be a Boolean"):
        _plan_replay(plan, tapes, allow_disjoint_replay=1)

    source = _PLAN_DISJOINT.replace(
        "let chance <- perform gate.tune(p)", "let chance <- perform gate.tune(q)", 1
    )
    compiler, changed, same_addresses = _plan_disjoint_replay(source)
    assert same_addresses == addresses
    original = _plan_replay(plan, tapes, allow_disjoint_replay=True)
    mutant = _plan_replay(changed, tapes, allow_disjoint_replay=True)
    torch.testing.assert_close(
        mutant.replay.values, original.replay.values, atol=0, rtol=0
    )
    torch.testing.assert_close(
        mutant.replay.log_scores, original.replay.log_scores, atol=0, rtol=0
    )
    torch.testing.assert_close(mutant.value_jvp, original.value_jvp, atol=0, rtol=0)
    assert original.log_score_jvp[0, 0].item() == pytest.approx(-Fraction(4, 3))
    assert mutant.log_score_jvp[0, 0].item() == 4.0
    assert mutant.log_score_jvp[1, 0] == original.log_score_jvp[1, 0]

    emitted = _emitted_disjoint_model(compiler, source)
    point = (_SHARED_POINT, *_LOCAL_POINTS[0])
    args, value, score, address = _external_replay(pyro, emitted, point, True)
    assert address == addresses[0]
    assert value.item() == original.replay.values[0].item()
    assert score.item() == original.replay.log_scores[0, 0].item()
    assert _directional(score, args, (_SHARED_DOT, *_LOCAL_DOTS[0])) == 4.0
