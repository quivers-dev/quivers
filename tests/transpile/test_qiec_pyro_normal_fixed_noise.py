"""Cross-stage conformance of a checked adaptive Normal pathwise action."""

from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
from math import log, pi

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
    NumberDomain,
    SiteEstimator,
    SiteId,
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
    perform random.sample[Real](site("reading"), Normal(m, s))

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
