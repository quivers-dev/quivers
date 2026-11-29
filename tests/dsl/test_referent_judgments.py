"""Separate bad state and resumption rules from the gallery judgment model."""

from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
from math import log
from pathlib import Path

import pytest
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import Compiler, loads, parse
from quivers.qiec import SCORE_ADD, Bind, Perform, dumps, loads as load_wire
from quivers.qiec.discharge import discharge_module
from quivers.qiec.module import QiecModule
from quivers.qiec.program_runtime import run_program
from quivers.transpile import transpile


_SOURCE = (
    Path(__file__).resolve().parents[2] / "docs/examples/source/referent_judgments.qvr"
).read_text()


_PRIORS = (Fraction(1, 3), Fraction(3, 4))
_LIKELIHOODS = (
    (Fraction(9, 10), Fraction(1, 5)),
    (Fraction(3, 5), Fraction(3, 10)),
)
_LOGITS = tuple(log(prior / (1 - prior)) for prior in _PRIORS)
_SENTENCE_FRAMES = (
    ("call", "judgment#1"),
    ("call", "truth_probability#2"),
    ("call", "sentence#3"),
)


@pytest.mark.parametrize(
    ("source_line", "changed_line", "missing_gradients"),
    (
        ("resume() with (value)", "resume() with (false)", (True, False)),
        ("let second <- resume(false)", "let second <- resume(true)", (True, True)),
    ),
)
def test_judgment_identifies_lost_state_or_repeated_reading(
    source_line, changed_line, missing_gradients
):
    assert _SOURCE.count(source_line) == 1
    source = _SOURCE.replace(source_line, changed_line)
    module = loads(source).qiec
    assert isinstance(module, QiecModule)
    compiled = discharge_module(module)
    assert compiled.obstacle("truth_probability") is None

    # The positive-judgment evidence when both original choices are balanced.
    expected_probability = torch.tensor(0.5, dtype=torch.float64)
    for candidate in (module, compiled.module):
        logits = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        run = run_program(
            candidate,
            "judgment",
            data={
                "lexical_logit": logits[0],
                "pronoun_logit": logits[1],
                "truth": True,
            },
            sites={},
            distributions=TensorBackend(),
        )
        assert not torch.isclose(run.log_joint.exp(), expected_probability)
        (gradient,) = torch.autograd.grad(run.log_joint, logits)
        assert tuple(gradient.abs() < 1e-14) == missing_gradients


def _oracle(answer):
    """Enumerate the four exact masses and the two posterior contrasts."""
    masses = {
        (x, y): (_PRIORS[0] if x == 0 else 1 - _PRIORS[0])
        * (_PRIORS[1] if y == 0 else 1 - _PRIORS[1])
        * (_LIKELIHOODS[x][y] if answer else 1 - _LIKELIHOODS[x][y])
        for x, y in product(range(2), repeat=2)
    }
    evidence = sum(masses.values())
    gradient = tuple(
        sum(weight for indices, weight in masses.items() if indices[coordinate] == 0)
        / evidence
        - prior
        for coordinate, prior in enumerate(_PRIORS)
    )
    return evidence, gradient


def _finite_difference(answer):
    """Estimate the derivatives independently in the two logit coordinates."""
    with localcontext() as context:
        context.prec = 80
        step = Decimal("1e-22")
        point = tuple(
            (Decimal(p.numerator) / (p.denominator - p.numerator)).ln() for p in _PRIORS
        )

        def evaluate(coords):
            p, q = (1 / (1 + (-x).exp()) for x in coords)
            weights = (p * q, p * (1 - q), (1 - p) * q, (1 - p) * (1 - q))
            atoms = (Decimal(".9"), Decimal(".2"), Decimal(".6"), Decimal(".3"))
            probability = sum(w * a for w, a in zip(weights, atoms, strict=True))
            return (probability if answer else 1 - probability).ln()

        differences = []
        for axis in range(2):
            plus = tuple(x + (step if i == axis else 0) for i, x in enumerate(point))
            minus = tuple(x - (step if i == axis else 0) for i, x in enumerate(point))
            differences.append((evaluate(plus) - evaluate(minus)) / (2 * step))
        return tuple(differences)


def _arguments():
    return torch.tensor(_LOGITS, dtype=torch.float64, requires_grad=True)


def _native(module, logits, answer):
    data = {"lexical_logit": logits[0], "pronoun_logit": logits[1]}
    if answer is not None:
        data["truth"] = answer
    return run_program(
        module, "judgment", data=data, sites={}, distributions=TensorBackend()
    )


def _assert_observations(value, log_joint, logits, answer):
    probability, positive = _oracle(True)
    evidence, expected_gradient = _oracle(answer)
    assert value.item() == pytest.approx(float(probability), abs=1e-14)
    assert log_joint.exp().item() == pytest.approx(float(evidence), abs=1e-14)
    (value_gradient,) = torch.autograd.grad(value, logits, retain_graph=True)
    (gradient,) = torch.autograd.grad(log_joint, logits)
    assert value_gradient.tolist() == pytest.approx(
        [float(probability * term) for term in positive], abs=1e-14
    )
    assert gradient.tolist() == pytest.approx(
        tuple(map(float, expected_gradient)), abs=1e-14
    )


def _request_bindings(computation):
    requests = []
    body = computation.body
    while isinstance(body, Bind):
        if isinstance(body.first, Perform):
            requests.append(body.first.request)
        body = body.then
    return requests


def _effect_word(execution):
    word = []
    for event in execution.result.trace:
        detail = event.detail
        if event.event == "operation.requested":
            word.append(
                ("request", detail["operation"], detail["instance"], detail["address"])
            )
        elif event.event == "resumption.invoked":
            word.append(
                (
                    "shot",
                    detail["operation"],
                    detail["instance"],
                    detail["grade"],
                    detail["shot"],
                )
            )
    return word


def _expected_trace(module):
    sentence = next(item for item in module.computations if item.name == "sentence")
    program = next(item for item in module.computations if item.name == "judgment")
    lexical, write, pronoun, read = _request_bindings(sentence)
    (score,) = _request_bindings(program)
    instances = {item.name: item.entry.instance for item in module.instances}
    assert (
        lexical.instance == instances["lexical"]
        and pronoun.instance == instances["pronoun"]
    )
    assert (
        lexical.operation == pronoun.operation and lexical.instance != pronoun.instance
    )
    assert write.instance == read.instance == instances["referent"]
    assert write.operation != read.operation
    assert score.operation == SCORE_ADD
    assert all(
        event.origin.resumption_path == ()
        for event in (lexical, write, pronoun, read, score)
    )

    word = []

    def request(event, path, frames=_SENTENCE_FRAMES):
        word.append(
            (
                "request",
                str(event.operation),
                str(event.instance),
                (str(event.origin.static_site), frames, path),
            )
        )

    def shot(event, grade, number):
        word.append(("shot", str(event.operation), str(event.instance), grade, number))

    request(lexical, ())
    for x in (0, 1):
        shot(lexical, "omega", x)
        request(write, (x,))
        shot(write, "1", 0)
        request(pronoun, (x,))
        for y in (0, 1):
            shot(pronoun, "omega", y)
            request(read, (x, y))
            shot(read, "1", 0)
    request(score, (), _SENTENCE_FRAMES[:1])
    shot(score, "1", 0)
    return word


@pytest.fixture(scope="module")
def judgment_plan():
    return Compiler(parse(_SOURCE)).effect_plan("judgment")


@pytest.mark.parametrize("answer", (True, False))
def test_exact_posterior_oracle_and_addressed_native_readings(judgment_plan, answer):
    evidence, gradient = _oracle(answer)
    expected = (
        (Fraction(71, 120), (Fraction(16, 213), Fraction(39, 284)))
        if answer
        else (Fraction(49, 120), (-Fraction(16, 147), -Fraction(39, 196)))
    )
    assert (evidence, gradient) == expected
    with localcontext() as context:
        context.prec = 70
        for exact, numerical in zip(gradient, _finite_difference(answer), strict=True):
            assert abs(
                Decimal(exact.numerator) / exact.denominator - numerical
            ) < Decimal("1e-37")

    source = judgment_plan.bundle.module
    word = _expected_trace(source)
    assert sum(event[0] == "request" for event in word) == 10
    assert len(word) == 23
    assert judgment_plan.discharge.obstacle("truth_probability") is None
    for graph, events in (
        (source, word),
        (judgment_plan.discharge.module, word[-2:]),
    ):
        logits = _arguments()
        run = _native(graph, logits, answer)
        _assert_observations(run.value, run.log_joint, logits, answer)
        assert _effect_word(run) == events


def test_an_extra_read_preserves_likelihood_but_changes_the_addressed_word(
    judgment_plan,
):
    read = "    let stored <- perform referent.read()"
    assert _SOURCE.count(read) == 1
    changed = _SOURCE.replace(
        read, "    let unused <- perform referent.read()\n" + read
    )
    original = judgment_plan.bundle.module
    word = _expected_trace(original)
    reads = [event for event in word if event[0] == "request" and len(event[3][2]) == 2]
    assert len(reads) == 4
    logits = _arguments()
    mutant = Compiler(parse(changed)).qiec_module
    assert mutant is not None
    run = _native(mutant, logits, True)
    _assert_observations(run.value, run.log_joint, logits, True)
    extra_word = _effect_word(run)
    requests = [event for event in extra_word if event[0] == "request"]
    extra_reads = [event for event in requests if event[1] == reads[0][1]]
    assert len(requests) == 14 and len(extra_reads) == 8
    assert len({event[3] for event in extra_reads}) == 8
    assert [event[3][2] for event in extra_reads] == [
        path for path in product(range(2), repeat=2) for _ in range(2)
    ]
    assert extra_word[-2:] == word[-2:]


def test_public_target_receipts_bind_source_and_discharged_artifacts(judgment_plan):
    parsed = parse(_SOURCE)
    for backend, stage in (("pyro", "source"), ("stan", "discharged")):
        code = transpile(parsed, target=backend)
        receipt = load_wire(dumps(judgment_plan.target_evidence(backend)))
        assert judgment_plan.verify_target_evidence(receipt, artifact=code) == receipt
        assert (receipt.projection, receipt.helper_projection) == (
            "program-plan",
            stage,
        )
        assert receipt.external_derivative.missing == (
            "external derivative unverified",
        )
        if backend == "stan":
            assert b"bernoulli_lpmf(truth | probability)" in code


def test_emitted_pyro_observes_each_judgment_and_rejects_omitted_score():
    pyro = pytest.importorskip("pyro")
    sentence = "    observe truth <- Bernoulli(probs=probability)\n"
    assert _SOURCE.count(sentence) == 1
    normal, omitted = {}, {}
    exec(transpile(parse(_SOURCE), target="pyro"), normal)
    exec(transpile(parse(_SOURCE.replace(sentence, "")), target="pyro"), omitted)
    for answer in (True, False):
        logits = _arguments()
        datum = logits.new_tensor(float(answer))
        trace = pyro.poutine.trace(normal["model"]).get_trace(*logits, datum)
        sample_names = [
            name for name, node in trace.nodes.items() if node["type"] == "sample"
        ]
        assert sample_names == ["truth"]
        observed = trace.nodes["truth"]
        assert observed["is_observed"] and observed["value"].item() == answer
        assert "qiec_address" not in observed["infer"]
        value = trace.nodes["_RETURN"]["value"]
        gradient = torch.autograd.grad(value, logits, retain_graph=True)[0]
        _assert_observations(value, trace.log_prob_sum(), logits, answer)

        without = _arguments()
        dead = pyro.poutine.trace(omitted["model"]).get_trace(*without)
        assert not any(node["type"] == "sample" for node in dead.nodes.values())
        returned = dead.nodes["_RETURN"]["value"]
        torch.testing.assert_close(returned, value)
        torch.testing.assert_close(torch.autograd.grad(returned, without)[0], gradient)
        missing = dead.log_prob_sum()
        assert float(missing) == 0.0
        assert not isinstance(missing, torch.Tensor) or not missing.requires_grad
        assert _oracle(answer)[0] < 1
