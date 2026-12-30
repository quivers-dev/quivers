"""A program draws a term from a law whose points are structured values.

A decoder with a bounded support gives such a law at a code. Every
expected number is computed from the decoder's own weights in torch, with
the two terms enumerated by hand.
"""

from __future__ import annotations

import math
from collections import Counter

import pytest
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import loads
from quivers.dsl.parser import parse
from quivers.dsl.parser._registry import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.effects import replay
from quivers.effects.checked_program import CheckedProgram
from quivers.inference import trace
from quivers.program import Program
from quivers.qiec.distributions import (
    DistributionBackend,
    distribution_backend,
)
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.execution import run_named
from quivers.qiec.module import QiecModule
from quivers.qiec.program_runtime import ProgramRun, run_program, sample_program
from quivers.qiec.structured_sampleables import FiniteSampleable
from quivers.structural.families import signature_families
from quivers.structural.runtime import structural_runtime_configuration
from quivers.transpile import UnsupportedConstruct, available_targets, transpile

DECLARATIONS = """\
syntax Tiny
    sorts
        Term : object [dim=2]
    constructors
        Red : Term
        Blue : Term

decoder D : Tiny [depth=1, max_candidates=2]
    body |-> recursive

object Trial : FinSet 1
object Block : FinSet 3

instance random : Random

define law_at(code : Real[Fin 2]) : Sampleable[Tiny.Term] !{} =
    D.law(code)

define draw(code : Real[Fin 2]) : Tiny.Term !{random} =
    let law <- D.law(code)
    perform random.sample[Tiny.Term](site("term"), law)

define level(term : Tiny.Term) : Real !{} =
    case term motive => Real
        Red =>
            return 2.0
        Blue =>
            return -1.0

"""

HEADER = "export program drawn(code : Real[Fin 2]) : Trial -> Tiny.Term\n"

FORMS = {
    "bound": "    let law <- D.law(code)\n    let term <- sample law\n",
    "called": "    let term <- sample D.law(code)\n",
    "returned": "    let term <- sample law_at(code)\n",
    "normalized": (
        "    let law <- D.law(code)\n    let term <- sample Normalize(base=law)\n"
    ),
    "independent": (
        "    let law <- D.law(code)\n"
        "    let term <- sample "
        "Independent(base=law, reinterpreted_batch_ndims=0)\n"
    ),
    "performed": "    let term <- draw(code)\n",
}

WEIGHT = ((1.0, -0.5), (-0.25, 0.75), (20.0, 20.0))
BIAS = (0.3, -0.1, 19.0)
CODES = ((0.7, -0.2), (-1.0, 1.5))
NAMES = ("Red", "Blue")


def _head(compiled: Program) -> torch.nn.Linear:
    """The decoder's constructor head, in double precision."""
    head = compiled.decoders["D"].double()._dec_0
    assert isinstance(head, torch.nn.Linear)
    return head


def _compiled(source: str) -> Program:
    """A program whose decoder has the weights the expected numbers use."""
    compiled = loads(source)
    head = _head(compiled)
    with torch.no_grad():
        head.weight.copy_(torch.tensor(WEIGHT, dtype=torch.float64))
        head.bias.copy_(torch.tensor(BIAS, dtype=torch.float64))
    return compiled


def _log_probabilities(
    code: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """The two terms' log probabilities; the third row is a variable's."""
    return (weight[:2] @ code + bias[:2]).log_softmax(dim=0)


def _expected(code: tuple[float, float]) -> torch.Tensor:
    """The log probabilities of ``Red`` and ``Blue`` at a code."""
    return _log_probabilities(
        torch.tensor(code, dtype=torch.float64),
        torch.tensor(WEIGHT, dtype=torch.float64),
        torch.tensor(BIAS, dtype=torch.float64),
    )


def _checked(compiled: Program) -> QiecModule:
    """The program's checked module."""
    module = compiled.qiec
    assert isinstance(module, QiecModule)
    return module


def _law(compiled: Program, code: torch.Tensor) -> FiniteSampleable:
    """The decoder's law at a code."""
    module = _checked(compiled)
    runtime = structural_runtime_configuration(module, compiled, "D.law")
    law = run_named(module, "D.law", (code,), runtime=runtime).value
    assert isinstance(law, FiniteSampleable)
    return law


def _points(compiled: Program) -> dict[str, RuntimeConstructor]:
    """The two terms as the machine holds them, by constructor name."""
    families = signature_families(compiled.syntaxes["Tiny"], _checked(compiled).module)
    names = {families.constructors[name].id: name for name in NAMES}
    law = _law(compiled, torch.zeros(2, dtype=torch.float64))
    points: dict[str, RuntimeConstructor] = {}
    for point in law.values:
        assert isinstance(point, RuntimeConstructor)
        points[names[point.constructor]] = point
    return points


def _clamped(
    compiled: Program,
    code: torch.Tensor,
    point: RuntimeConstructor,
    backend: DistributionBackend,
) -> ProgramRun:
    """The program's run with the drawn term given."""
    module = _checked(compiled)
    runtime = structural_runtime_configuration(module, compiled, "drawn")
    return run_program(
        module,
        "drawn",
        data={"code": code},
        sites={"term": point},
        providers=runtime.providers,
        distributions=backend,
    )


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("code", CODES)
def test_a_given_term_scores_its_probability_with_gradients(
    form: str, code: tuple[float, float]
) -> None:
    compiled = _compiled(DECLARATIONS + HEADER + FORMS[form] + "    return term\n")
    head = _head(compiled)
    points = _points(compiled)
    for backend in (TensorBackend(), distribution_backend()):
        for position, name in enumerate(NAMES):
            point = torch.tensor(code, dtype=torch.float64, requires_grad=True)
            run = _clamped(compiled, point, points[name], backend)
            assert run.value == points[name]
            wanted = _log_probabilities(point, head.weight, head.bias)[position]
            torch.testing.assert_close(
                run.log_joint, _expected(code)[position], rtol=1e-12, atol=1e-12
            )
            parameters = (point, head.weight, head.bias)
            for found, gradient in zip(
                torch.autograd.grad(run.log_joint, parameters),
                torch.autograd.grad(wanted, parameters),
                strict=True,
            ):
                assert torch.isfinite(found).all() and torch.count_nonzero(found)
                torch.testing.assert_close(found, gradient, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("backend", ("reference", "tensor"))
def test_every_form_draws_the_same_term_and_scores_it(backend: str) -> None:
    drawn: dict[str, list[RuntimeConstructor]] = {}
    for form, steps in FORMS.items():
        compiled = _compiled(DECLARATIONS + HEADER + steps + "    return term\n")
        points = _points(compiled)
        module = _checked(compiled)
        runtime = structural_runtime_configuration(module, compiled, "drawn")
        for seed in range(12):
            code = CODES[seed % 2]
            data = {"code": torch.tensor(code, dtype=torch.float64)}
            if backend == "reference":
                run = compiled.run("drawn", data=data, seed=seed)
                value, score = run.value, run.log_joint
                name = str(value)
                term = points[name]
            else:
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed)
                    sampled = sample_program(
                        module,
                        "drawn",
                        data=data,
                        providers=runtime.providers,
                        distributions=TensorBackend(),
                    )
                term, score = sampled.value, sampled.log_joint
                assert isinstance(term, RuntimeConstructor)
                name = next(key for key, item in points.items() if item == term)
            assert score is not None
            torch.testing.assert_close(
                score.detach(), _expected(code)[NAMES.index(name)]
            )
            drawn.setdefault(form, []).append(term)
    first = drawn["performed"]
    assert len(set(map(repr, first))) == 2
    assert all(terms == first for terms in drawn.values())


@pytest.mark.parametrize("code", CODES)
def test_draws_have_the_frequencies_of_the_law_at_the_code(
    code: tuple[float, float],
) -> None:
    compiled = _compiled(DECLARATIONS + HEADER + FORMS["bound"] + "    return term\n")
    data = {"code": torch.tensor(code, dtype=torch.float64)}
    count = 400
    seen = Counter(
        str(compiled.run("drawn", data=data, seed=seed).value) for seed in range(count)
    )
    assert set(seen) <= set(NAMES)
    probability = float(_expected(code)[0].exp())
    deviation = math.sqrt(probability * (1.0 - probability) / count)
    assert abs(seen["Red"] / count - probability) < 4.0 * deviation


def test_a_drawn_term_reaches_the_rest_of_the_program() -> None:
    compiled = _compiled(
        DECLARATIONS
        + "export program measured(code : Real[Fin 2]) : Trial -> Real 1\n"
        + FORMS["called"]
        + "    let center <- level(term)\n"
        + "    observe y <- Normal(loc=center, scale=1.0)\n"
        + "    return center\n"
    )
    module = _checked(compiled)
    runtime = structural_runtime_configuration(module, compiled, "measured")
    code = torch.tensor(CODES[0], dtype=torch.float64)
    for position, (name, center) in enumerate(zip(NAMES, (2.0, -1.0), strict=True)):
        run = run_program(
            module,
            "measured",
            data={"code": code, "y": 0.4},
            sites={"term": _points(compiled)[name]},
            providers=runtime.providers,
            distributions=TensorBackend(),
        )
        density = -0.5 * (0.4 - center) ** 2 - 0.5 * math.log(2.0 * math.pi)
        torch.testing.assert_close(
            run.log_joint.detach(), _expected(CODES[0])[position] + density
        )


def test_an_observed_term_is_scored_under_the_law() -> None:
    compiled = _compiled(
        DECLARATIONS
        + "export program heard(code : Real[Fin 2]) : Trial -> Real 1\n"
        + "    let u <- sample Normal(loc=0.0, scale=1.0)\n"
        + "    observe term <- D.law(code)\n"
        + "    return u\n"
    )
    module = _checked(compiled)
    runtime = structural_runtime_configuration(module, compiled, "heard")
    code = torch.tensor(CODES[1], dtype=torch.float64)
    normal = -0.5 * 0.3**2 - 0.5 * math.log(2.0 * math.pi)
    for position, name in enumerate(NAMES):
        run = run_program(
            module,
            "heard",
            data={"code": code, "term": _points(compiled)[name]},
            sites={"u": 0.3},
            providers=runtime.providers,
            distributions=TensorBackend(),
        )
        torch.testing.assert_close(
            run.log_joint.detach(), _expected(CODES[1])[position] + normal
        )


@pytest.mark.parametrize(
    ("bind", "law"), (("    let law <- D.law(code)\n", "law"), ("", "D.law(code)"))
)
def test_a_marginalized_term_is_summed_over_the_support(bind: str, law: str) -> None:
    compiled = _compiled(
        DECLARATIONS
        + "export program summed(code : Real[Fin 2]) : Trial -> Real 1\n"
        + bind
        + "    let u <- sample Normal(loc=0.0, scale=1.0)\n"
        + f"    marginalize term <- {law}\n"
        + "        let center <- level(term)\n"
        + "        observe y <- Normal(loc=center, scale=1.0)\n"
        + "    return u\n"
    )
    module = _checked(compiled)
    runtime = structural_runtime_configuration(module, compiled, "summed")
    code = torch.tensor(CODES[1], dtype=torch.float64, requires_grad=True)
    head = _head(compiled)
    centers = torch.tensor([2.0, -1.0], dtype=torch.float64)
    densities = -0.5 * (0.4 - centers).square() - 0.5 * math.log(2.0 * math.pi)
    prior = -0.5 * 0.3**2 - 0.5 * math.log(2.0 * math.pi)
    terms = _log_probabilities(code, head.weight, head.bias)
    wanted = prior + (terms + densities).logsumexp(dim=0)
    scored = run_program(
        module,
        "summed",
        data={"code": code, "y": 0.4},
        sites={"u": 0.3},
        providers=runtime.providers,
        distributions=TensorBackend(),
    )
    torch.testing.assert_close(scored.log_joint, wanted)
    for found, gradient in zip(
        torch.autograd.grad(scored.log_joint, (code, head.weight)),
        torch.autograd.grad(wanted, (code, head.weight)),
        strict=True,
    ):
        torch.testing.assert_close(found, gradient)
    for seed in range(3):
        run = compiled.run(
            "summed",
            data={"code": code.detach(), "y": 0.4},
            sites={"u": 0.3},
            seed=seed,
        )
        assert run.log_joint is not None
        torch.testing.assert_close(run.log_joint.detach(), wanted.detach())


def test_the_program_morphism_traces_scores_and_replays_the_draw() -> None:
    compiled = _compiled(
        DECLARATIONS
        + "program given(law : Sampleable[Tiny.Term]) : Trial -> Real 1\n"
        + "    let term <- sample law\n"
        + "    let center <- level(term)\n"
        + "    observe y <- Normal(loc=center, scale=1.0)\n"
        + "    return center\n"
        + "export given\n"
    )
    program = compiled.morphism
    assert isinstance(program, CheckedProgram)
    points = _points(compiled)
    weights = torch.tensor([0.2, -0.9], dtype=torch.float64, requires_grad=True)
    law = _law(compiled, torch.zeros(2, dtype=torch.float64))
    law = law.with_(values=(points["Red"], points["Blue"]), log_weights=weights)
    x = torch.zeros((1, 1), dtype=torch.float64)
    data = {"law": law, "y": torch.tensor(0.4, dtype=torch.float64)}
    terms = weights.log_softmax(dim=0)

    traced = trace(program, x, data)
    site = traced.sites["term"]
    assert site.is_structured and not site.is_observed and site.sampleable is law
    drawn = NAMES.index(next(key for key, item in points.items() if item == site.value))
    torch.testing.assert_close(site.log_prob, terms[drawn].reshape(1))

    for position, (name, center) in enumerate(zip(NAMES, (2.0, -1.0), strict=True)):
        wanted = (
            terms[position] - 0.5 * (0.4 - center) ** 2 - 0.5 * math.log(2.0 * math.pi)
        )
        given = {**data, "term": points[name]}
        joint = program.log_joint(x, given)
        clamped = trace(program, x, given)
        for score in (joint, clamped.log_joint):
            assert isinstance(score, torch.Tensor)
            torch.testing.assert_close(score, wanted.reshape(1))
            torch.testing.assert_close(
                torch.autograd.grad(score.sum(), weights, retain_graph=True)[0],
                torch.autograd.grad(wanted, weights, retain_graph=True)[0],
            )
        with replay(clamped):
            again = trace(program, x, data)
        assert again.sites["term"].value == points[name]


@pytest.mark.parametrize(
    ("steps", "message"),
    (
        (
            'let term <- random.sample[Tiny.Term](site("term"), law)',
            "'random.sample' is an operation of the effect instance 'random', not a "
            "computation; a function performs it",
        ),
        ("let term <- sample D(code)", "'D' is a decoder, not a law"),
        ("let term : Block <- sample law", "a draw over Block needs a law of numbers"),
        (
            "let term <- sample law [iid_over=[Block]]",
            "a draw over Block needs a law of numbers",
        ),
        (
            "let term <- sample Mixture(weights=[0.5, 0.5], components=[law, law])",
            "Mixture is built from laws of numbers, and this law samples Tiny.Term",
        ),
        (
            "let term <- sample Restrict(base=law, low=0.0)",
            "Restrict is built from laws of numbers, and this law samples Tiny.Term",
        ),
        (
            "let term <- sample Truncated(base=law, low=0.0, high=1.0)",
            "Truncated is built from laws of numbers, and this law samples Tiny.Term",
        ),
    ),
)
def test_a_draw_no_law_of_terms_has_is_refused_where_it_is_written(
    steps: str, message: str
) -> None:
    source = (
        DECLARATIONS
        + HEADER
        + f"    let law <- D.law(code)\n    {steps}\n    return term\n"
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert message in raised.value.message
    assert source.splitlines()[raised.value.line - 1].strip() == steps


def test_an_effect_performed_in_a_program_step_is_refused_by_its_word() -> None:
    source = (
        DECLARATIONS
        + HEADER
        + "    let law <- D.law(code)\n"
        + '    let term <- perform random.sample[Tiny.Term](site("term"), law)\n'
        + "    return term\n"
    )
    with pytest.raises(ParseError, match="not with 'perform'"):
        loads(source)


@pytest.mark.parametrize("target", sorted(available_targets()))
def test_targets_refuse_the_draw_for_the_decoder(target: str) -> None:
    refusals = {}
    for form in ("bound", "called", "returned", "performed"):
        source = DECLARATIONS + HEADER + FORMS[form] + "    return term\n"
        with pytest.raises(UnsupportedConstruct) as raised:
            transpile(parse(source), target=target)
        refusals[form] = str(raised.value)
    assert "`D.law` requires the `neural-attachment`" in refusals["performed"]
    assert set(refusals.values()) == {refusals["performed"]}
