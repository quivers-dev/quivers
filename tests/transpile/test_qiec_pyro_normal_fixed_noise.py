"""Cross-stage conformance of a checked adaptive Normal pathwise action."""

from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
from math import erf, log, pi, sqrt

import pytest
import torch
import torch.distributions.normal as torch_normal

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import Compiler, parse
from quivers.dsl.qiec_lowering import QVR_SOURCE_VERSION
from quivers.qiec import (
    RANDOM_SAMPLE,
    SCORE_ADD,
    ExactJvp,
    JvpBoundaryError,
    JvpUnsupported,
    NumberDomain,
    SiteEstimator,
    SiteId,
    exact_jvp,
    plan_normal_pathwise,
    run_program,
    sample_program,
)
from quivers.qiec import execution
from quivers.transpile import transpile

_SOURCE = """\
object UnitInput : FinSet 1
object Output : Real 1

instance random : Random
instance score : Score

define draw(m : Real, s : Real) : Real !{random} =
    perform random.sample[Real](site("reading"), Normal(loc=m, scale=s))

define pathwise(m : Real, s : Real, t : Real, k : Real) : Real !{random} =
    let x <- draw(m, s)
    let y <- draw(k * x, t)
    return x * y + y * y + m * m

define scored(m : Real, s : Real, t : Real, k : Real, c : Real) : Real !{random, score} =
    let answer <- pathwise(m, s, t, k)
    perform score.add(weight(c * answer))
    return answer

program measured(m : Real, s : Real, t : Real, k : Real, c : Real) : UnitInput -> Output
    let answer <- scored(m, s, t, k, c)
    return answer

export measured
"""
_NAMES = ("m", "s", "t", "k", "c")
_DRAW_PATH = ("computations", "draw", "body")
_SCORE_PATH = ("computations", "scored", "body", "then", "first")
_ROOT = ("measured#1", "scored#2")
_CASES = (
    (
        tuple(map(Fraction, ("1/2", "3/2", 2, "-1/2", "1/4"))),
        tuple(map(Fraction, (1, 2, -3, 1, 2))),
        tuple(map(Fraction, ("-3/2", 2))),
    ),
    (
        tuple(map(Fraction, (-1, 2, "1/2", "3/4", "-1/4"))),
        tuple(map(Fraction, ("1/4", -1, 2, -1, "1/2"))),
        tuple(map(Fraction, ("1/2", -2))),
    ),
)
_PIECEWISE_SOURCE = """\
object UnitInput : FinSet 1
object Output : Real 1

instance random : Random

define shifted(location : Real, scale : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("x"), Normal(loc=location, scale=scale))
    if x > 2.0 then
        return 1.0 + 3.0 * (x - 2.0)
    else
        return 1.0 + 0.5 * (x - 2.0)

define step(location : Real, scale : Real) : Real !{random} =
    let x <- perform random.sample[Real](site("x"), Normal(loc=location, scale=scale))
    if x > 0.0 then
        return 1.0
    else
        return 0.0

program payoff(location : Real, scale : Real) : UnitInput -> Output
    let answer <- shifted(location, scale)
    return answer

export payoff
"""
_PIECEWISE_EXACT_SOURCE = """\
define payoff(location : Real, scale : Real, z : Real) : Real !{} =
    let x = location + scale * z
    if x > 2.0 then
        return 1.0 + 3.0 * (x - 2.0)
    else
        return 1.0 + 0.5 * (x - 2.0)
"""
_PIECEWISE_POINT = (1, 2)
_PIECEWISE_DIRECTION = (3, -2)
_PIECEWISE_PATH = ("computations", "shifted", "body", "first")


def _site(path, role="effect-request"):
    return SiteId.derive(QVR_SOURCE_VERSION, "source", path, role)


def _address(site, *calls):
    return (str(site), tuple(("call", name) for name in calls), ())


def _oracle(point, direction, noise, *, clamped=False):
    m, s, t, k, c = point
    dm, ds, dt, dk, dc = direction
    z, w = noise
    x = m + s * z
    mu_y = k * x
    y = mu_y + t * w
    dx = Fraction(0) if clamped else dm + ds * z
    dmu_y = dk * x + k * dx
    dy = Fraction(0) if clamped else dmu_y + dt * w
    value = x * y + y * y + m * m
    tangent = dx * y + (x + 2 * y) * dy + 2 * m * dm

    def density(base, scale, dscale, dloc, draw_tangent):
        log_density = -log(float(scale)) - (log(2 * pi) + float(base * base)) / 2
        dz = (draw_tangent - dloc - base * dscale) / scale
        return log_density, -dscale / scale - base * dz

    return (
        ((x, dx), (y, dy)),
        (value, tangent),
        (
            density(z, s, ds, dm, dx),
            density(w, t, dt, dmu_y, dy),
            (c * value, dc * value + c * tangent),
        ),
    )


class _WitnessBackend(TensorBackend):
    """Record the draws of the ordinary differentiable native backend."""

    def __init__(self):
        self.draws = []

    def sample(self, distribution, rng):
        value = super().sample(distribution, rng)
        self.draws.append(value)
        return value


@contextmanager
def _standard_normals(monkeypatch, values):
    pending = iter(values)

    def draw(shape, dtype, device):
        assert tuple(shape) == () and dtype is torch.float64
        value = next(pending, None)
        assert value is not None, "an extra base Normal was requested"
        return torch.as_tensor(float(value), dtype=dtype, device=device)

    with monkeypatch.context() as installed:
        # Intercept only the standard-noise primitive, leaving Normal's
        # actual affine transformation and scoring in both runtimes.
        installed.setattr(torch_normal, "_standard_normal", draw)
        yield
    assert next(pending, None) is None, "a scheduled base Normal was omitted"


def _inputs(point):
    return tuple(
        torch.tensor(float(x), dtype=torch.float64, requires_grad=True) for x in point
    )


def _pair(value, coordinates, direction):
    if value.requires_grad:
        gradient = torch.autograd.grad(
            value, coordinates, allow_unused=True, retain_graph=True
        )
        tangent = sum(
            float(seed) * slope.item()
            for seed, slope in zip(direction, gradient, strict=True)
            if slope is not None
        )
    else:
        tangent = 0
    return value.item(), tangent


@pytest.fixture(scope="module")
def source_and_artifact():
    pyro = pytest.importorskip("pyro")
    parsed = parse(_SOURCE)
    compiler = Compiler(parsed)
    module = compiler.qiec_module
    assert module is not None
    code = transpile(parsed, target="pyro")
    receipt = compiler.effect_plan("measured").target_evidence("pyro")
    assert receipt.artifact_digest == sha256(code).hexdigest()
    assert (
        receipt.projection == "program-plan" and receipt.helper_projection == "source"
    )
    assert receipt.external_derivative.missing == ("external derivative unverified",)
    namespace = {"pyro": pyro}
    exec(compile(code, "<standalone adaptive Normal Pyro>", "exec"), namespace)
    return module, pyro, namespace["model"]


def _native(module, monkeypatch, point, noise, held):
    coords = _inputs(point)
    backend = _WitnessBackend()
    scores = []
    original = execution.score_handler

    def monitored(**options):
        def observe(request, weight):
            lineage = tuple(map(str, request.core.origin.parents))
            scores.append((request.address, lineage, weight))

        return original(**options, observer=observe)

    runner = sample_program if held is None else run_program
    sites = {} if held is None else {"reading@0": held[0], "reading@1": held[1]}
    with monkeypatch.context() as installed:
        installed.setattr(execution, "score_handler", monitored)
        with _standard_normals(installed, noise):
            run = runner(
                module,
                "measured",
                data=dict(zip(_NAMES, coords, strict=True)),
                sites=sites,
                distributions=backend,
                numbers=NumberDomain.of(coords[0]),
            )
    return run, coords, backend.draws, scores


def _pyro_trace(pyro, model, monkeypatch, point, noise, held):
    coords = _inputs(point)
    if held is not None:
        model = pyro.poutine.condition(
            model, data={"reading": held[0], "reading@1": held[1]}
        )
    with _standard_normals(monkeypatch, noise):
        trace = pyro.poutine.trace(model).get_trace(*coords)
    trace.compute_log_prob()
    sites = {name: row for name, row in trace.nodes.items() if row["type"] == "sample"}
    return trace, coords, sites


def _assert_native_word(module, run, scores, *, clamped):
    draw = _site(_DRAW_PATH)
    score = _site(_SCORE_PATH)
    role = "replay-score" if clamped else "draw-score"
    attributed = _site((*_DRAW_PATH, "generated", role), role)
    instances = {item.name: str(item.entry.instance) for item in module.instances}
    random, scoring = instances["random"], instances["score"]
    word = []
    for frame in ("draw#4", "draw#5"):
        calls = (*_ROOT, "pathwise#3", frame)
        word.extend(
            (
                (str(RANDOM_SAMPLE), random, _address(draw, *calls)),
                (str(SCORE_ADD), scoring, _address(attributed, *calls)),
            )
        )
    word.append((str(SCORE_ADD), scoring, _address(score, *_ROOT)))
    assert tuple(
        (event.detail["operation"], event.detail["instance"], event.detail["address"])
        for event in run.result.trace
        if event.event == "operation.requested"
        and event.detail["operation"] in (str(RANDOM_SAMPLE), str(SCORE_ADD))
    ) == tuple(word)
    assert [address for address, _, _ in scores] == [word[i][2] for i in (1, 3, 4)]
    assert [lineage for _, lineage, _ in scores] == [(str(draw),), (str(draw),), ()]


def _assert_emitted_word(sites, *, clamped):
    draw = _site(_DRAW_PATH)
    assert tuple(sites) == ("reading", "reading@1", "score")
    assert [row["infer"]["qiec_address"] for row in sites.values()] == [
        _address(draw, "pathwise#1", "draw#2"),
        _address(draw, "pathwise#1", "draw#3"),
        _address(_site(_SCORE_PATH)),
    ]
    assert [row["is_observed"] for row in sites.values()] == [clamped, clamped, True]
    assert [
        name for name, row in sites.items() if row["infer"].get("is_auxiliary")
    ] == ["score"]


def _assert_action(value, coords, direction, expected):
    assert _pair(value, coords, direction) == pytest.approx(
        tuple(map(float, expected)), rel=1e-13, abs=1e-13
    )


@pytest.mark.parametrize(("point", "direction", "noise"), _CASES)
def test_normal_fixed_noise_preserves_addressed_draws_scores_and_directional_action(
    source_and_artifact, monkeypatch, point, direction, noise
):
    module, pyro, model = source_and_artifact
    entry = next(item for item in module.computations if item.name == "pathwise")
    policy = SiteEstimator(site=_site(_DRAW_PATH), estimator="reparam")
    licence = plan_normal_pathwise(
        module, entry.id, point[:4], direction[:4], (policy,)
    )
    assert [visit.address for visit in licence.visits] == [
        _address(policy.site, "draw#1"),
        _address(policy.site, "draw#2"),
    ]
    _, answer, base_scores = _oracle(point, direction, noise)
    base_total = tuple(sum(items) for items in zip(*base_scores, strict=True))
    assert licence.at_noise(noise) == ExactJvp(*answer)

    held = None
    for clamped in (False, True):
        draw_pairs, value, scores = _oracle(point, direction, noise, clamped=clamped)
        base_tape = () if clamped else noise
        trace, target, sites = _pyro_trace(
            pyro, model, monkeypatch, point, base_tape, held
        )
        native, coords, drawn, requests = _native(
            module, monkeypatch, point, base_tape, held
        )
        _assert_native_word(module, native, requests, clamped=clamped)
        _assert_emitted_word(sites, clamped=clamped)
        for value_y, expected in zip(drawn, () if clamped else draw_pairs, strict=True):
            _assert_action(value_y, coords, direction, expected)
        for name, expected in zip(("reading", "reading@1"), draw_pairs, strict=True):
            _assert_action(sites[name]["value"], target, direction, expected)
        for node, (_, _, native_score), expected in zip(
            sites.values(), requests, scores, strict=True
        ):
            _assert_action(node["log_prob_sum"], target, direction, expected)
            _assert_action(native_score, coords, direction, expected)
        total = tuple(sum(items) for items in zip(*scores, strict=True))
        _assert_action(trace.nodes["_RETURN"]["value"], target, direction, value)
        _assert_action(native.value, coords, direction, value)
        _assert_action(trace.log_prob_sum(), target, direction, total)
        _assert_action(native.log_joint, coords, direction, total)
        if clamped:
            assert value[0] == answer[0] and value[1] != answer[1]
            assert total[0] == pytest.approx(base_total[0])
            assert total[1] != base_total[1]
        else:
            # Actual same-value mutation: freeze the two observed outputs
            # and replace both sampling executions by conditioning them.
            held = (
                sites["reading"]["value"].detach(),
                sites["reading@1"]["value"].detach(),
            )


@pytest.fixture(scope="module")
def piecewise_source_and_artifact():
    pyro = pytest.importorskip("pyro")
    parsed = parse(_PIECEWISE_SOURCE)
    compiler = Compiler(parsed)
    code = transpile(parsed, target="pyro")
    receipt = compiler.effect_plan("payoff").target_evidence("pyro")
    assert receipt.artifact_digest == sha256(code).hexdigest()
    assert (receipt.projection, receipt.helper_projection) == ("program-plan", "source")
    assert receipt.external_derivative.missing == ("external derivative unverified",)
    namespace = {}
    exec(compile(code, "<standalone piecewise Normal Pyro>", "exec"), namespace)
    exact = Compiler(parse(_PIECEWISE_EXACT_SOURCE)).qiec_module
    assert exact is not None
    return compiler, exact, pyro, namespace


def _piecewise_trace(pyro, namespace, model, monkeypatch, noise):
    coords = _inputs(_PIECEWISE_POINT)
    reached = []
    choose = namespace["_qvr_qiec_if"]

    def mark(branch, thunk):
        def observed():
            reached.append(branch)
            return thunk()

        return observed

    def observe(condition, upper, lower):
        return choose(condition, mark("upper", upper), mark("lower", lower))

    with monkeypatch.context() as installed:
        installed.setitem(namespace, "_qvr_qiec_if", observe)
        with _standard_normals(installed, noise):
            trace = pyro.poutine.trace(model).get_trace(*coords)
    trace.compute_log_prob()
    assert tuple(
        name for name, node in trace.nodes.items() if node["type"] == "sample"
    ) == ("x",)
    (branch,) = reached
    return trace, coords, trace.nodes["x"], branch


@pytest.mark.parametrize("z", tuple(map(Fraction, (0, "511/1024", "513/1024", 1))))
def test_piecewise_normal_fixed_noise_matches_native_selected_arm(
    piecewise_source_and_artifact, monkeypatch, z
):
    compiler, exact, pyro, namespace = piecewise_source_and_artifact
    point, direction = _PIECEWISE_POINT, _PIECEWISE_DIRECTION
    location, scale = point
    location_tangent, scale_tangent = direction
    draw = location + scale * z
    draw_tangent = location_tangent + scale_tangent * z
    upper = draw > 2
    slope = Fraction(3) if upper else Fraction(1, 2)
    expected = ExactJvp(1 + slope * (draw - 2), slope * draw_tangent)
    log_score = -log(scale) - (log(2 * pi) + float(z * z)) / 2
    log_tangent = Fraction(-scale_tangent, scale)

    site = _site(_PIECEWISE_PATH)
    plan = compiler.effect_plan("shifted")
    policy = SiteEstimator(site=site, estimator="reparam")
    license = plan.check_normal_piecewise_pathwise(point, direction, (policy,))
    assert license.visit.address == _address(site)
    assert license.at_noise((z,)) == expected
    assert exact_jvp(exact, "payoff", (*point, z), (*direction, 0)) == expected

    trace, target, sample, branch = _piecewise_trace(
        pyro, namespace, namespace["model"], monkeypatch, (z,)
    )
    assert branch == ("upper" if upper else "lower")
    assert sample["fn"].has_rsample and not sample["is_observed"]
    assert sample["infer"]["qiec_address"] == license.visit.address
    _assert_action(sample["value"], target, direction, (draw, draw_tangent))
    _assert_action(
        trace.nodes["_RETURN"]["value"],
        target,
        direction,
        (expected.value, expected.tangent),
    )
    _assert_action(trace.log_prob_sum(), target, direction, (log_score, log_tangent))

    module = plan.bundle.module
    native_coords = _inputs(point)
    backend = _WitnessBackend()
    with _standard_normals(monkeypatch, (z,)):
        native = sample_program(
            module,
            "payoff",
            data=dict(zip(("location", "scale"), native_coords, strict=True)),
            distributions=backend,
            numbers=NumberDomain.of(native_coords[0]),
        )
    instances = {item.name: str(item.entry.instance) for item in module.instances}
    density = _site((*_PIECEWISE_PATH, "generated", "draw-score"), "draw-score")
    frames = ("payoff#1", "shifted#2")
    assert [
        (event.detail["operation"], event.detail["instance"], event.detail["address"])
        for event in native.result.trace
        if event.event == "operation.requested"
        and event.detail["operation"] in (str(RANDOM_SAMPLE), str(SCORE_ADD))
    ] == [
        (str(RANDOM_SAMPLE), instances["random"], _address(site, *frames)),
        (str(SCORE_ADD), instances["score"], _address(density, *frames)),
    ]
    (sampled,) = backend.draws
    _assert_action(sampled, native_coords, direction, (draw, draw_tangent))
    _assert_action(
        native.value, native_coords, direction, (expected.value, expected.tangent)
    )
    _assert_action(native.log_joint, native_coords, direction, (log_score, log_tangent))


def test_piecewise_normal_value_replay_and_boundary_are_distinct(
    piecewise_source_and_artifact, monkeypatch
):
    compiler, _, pyro, namespace = piecewise_source_and_artifact
    point, direction = _PIECEWISE_POINT, _PIECEWISE_DIRECTION
    model = namespace["model"]
    site = _site(_PIECEWISE_PATH)
    plan = compiler.effect_plan("shifted")
    policy = SiteEstimator(site=site, estimator="reparam")
    license = plan.check_normal_piecewise_pathwise(point, direction, (policy,))
    source_trace, _, _, _ = _piecewise_trace(pyro, namespace, model, monkeypatch, (1,))

    # Replay fixes the same x for fresh location and scale inputs. It takes no
    # base noise and has no path from those inputs to the returned payoff.
    replay = pyro.poutine.replay(model, trace=source_trace)
    trace, coords, sample, branch = _piecewise_trace(
        pyro, namespace, replay, monkeypatch, ()
    )
    assert branch == "upper" and sample["infer"]["qiec_address"] == _address(site)
    assert license.at_noise((1,)) == ExactJvp(Fraction(4), Fraction(3))
    _assert_action(sample["value"], coords, direction, (3, 0))
    _assert_action(trace.nodes["_RETURN"]["value"], coords, direction, (4, 0))
    _assert_action(
        trace.log_prob_sum(),
        coords,
        direction,
        (-log(2) - (log(2 * pi) + 1) / 2, Fraction(3, 2)),
    )

    step_site = _site(("computations", "step", "body", "first"))
    step_policy = SiteEstimator(site=step_site, estimator="reparam")
    with pytest.raises(JvpUnsupported, match="boundary: 0 != 1"):
        compiler.effect_plan("step").check_normal_piecewise_pathwise(
            point, direction, (step_policy,)
        )
    instances = {
        item.name: str(item.entry.instance) for item in plan.bundle.module.instances
    }

    def step(location, scale):
        operations = namespace["_qvr_qiec_native_operations"](
            instances["random"],
            str(RANDOM_SAMPLE),
            instances["score"],
            str(SCORE_ADD),
        )
        return namespace["qiec_step"](location, scale, qiec_operations=operations)

    for z, expected in ((-1, 0), (1, 1)):
        step_trace, coords, sample, branch = _piecewise_trace(
            pyro, namespace, step, monkeypatch, (z,)
        )
        assert branch == ("upper" if expected else "lower")
        assert sample["infer"]["qiec_address"] == _address(step_site)
        _assert_action(
            torch.as_tensor(step_trace.nodes["_RETURN"]["value"]),
            coords,
            direction,
            (expected, 0),
        )

    # The step expectation is Phi(location / scale) and has a nonzero slope.
    h = 1e-5
    shifted_ratios = tuple(
        (point[0] + t * direction[0]) / (point[1] + t * direction[1]) for t in (-h, h)
    )
    lower, upper = (erf(ratio / sqrt(2)) / 2 for ratio in shifted_ratios)
    assert (upper - lower) / (2 * h) == pytest.approx(0.704130653528599)

    # The two computations have a public site named x and distinct addresses.
    # Replaying the step's x even preserves the payoff's tested primal at z=1.
    wrong_site = pyro.poutine.replay(model, trace=step_trace)
    trace, coords, sample, _ = _piecewise_trace(
        pyro, namespace, wrong_site, monkeypatch, ()
    )
    assert _address(step_site) != _address(site)
    assert sample["infer"]["qiec_address"] == _address(step_site)
    _assert_action(trace.nodes["_RETURN"]["value"], coords, direction, (4, 0))

    with pytest.raises(JvpBoundaryError, match="reaches the payoff boundary"):
        license.at_noise((Fraction(1, 2),))
    trace, coords, sample, branch = _piecewise_trace(
        pyro, namespace, model, monkeypatch, (Fraction(1, 2),)
    )
    assert branch == "lower" and sample["infer"]["qiec_address"] == _address(site)
    _assert_action(sample["value"], coords, direction, (2, 2))
    _assert_action(trace.nodes["_RETURN"]["value"], coords, direction, (1, 1))
