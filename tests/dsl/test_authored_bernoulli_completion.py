"""Resolve one normalized completion from the checked source that owns it."""

from fractions import Fraction
from itertools import product

import pytest
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import Compiler, parse
from quivers.dsl.ast_nodes import QiecBernoulliCompletionDecl
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec import QiecModule, dumps, loads, sample_program
from quivers.qiec.builtins import RANDOM_SAMPLE
from quivers.qiec.differentiation import ExactJvp, JvpLimit, JvpUnsupported
from quivers.transpile import transpile

_SOURCE = """\
object Input : FinSet 1
object Output : Real 1

instance random : Random
instance backup : Random

define trial(p : Real, a : Real, b : Real) : Real !{random} =
    let choice <- perform random.sample[Bool](site("choice"), Bernoulli(probs=p))
    if choice then
        let value <- perform random.sample[Bool](site("left"), Bernoulli(probs=a))
        return 2.0 * real(value) + a
    else
        let value <- perform random.sample[Bool](site("right"), Bernoulli(probs=b))
        return 3.0 * real(value) - b

define decoy(a : Real) : Real !{backup} =
    let first <- perform backup.sample[Bool](site("left"), Bernoulli(probs=a))
    let second <- perform backup.sample[Bool](site("foreign"), Bernoulli(probs=a))
    return real(first) + real(second)

program answered(p : Real, a : Real, b : Real) : Input -> Output
    let value <- trial(p, a, b)
    return value

export answered
"""
_CLAIM = (
    'effect_law completed [completion=trial, sites=["right", "left"], '
    "probabilities=[0.375, 0.25]]\n"
)
_POINT = (Fraction(3, 8), Fraction(5, 8), Fraction(3, 4))
_DIRECTION = (Fraction(2, 3), Fraction(-3, 5), Fraction(5, 7))


def _compiler(source):
    return Compiler(
        parse(source), module_name="authored-completion", file_path="completion.qvr"
    )


def _replay(module, choices):
    point = torch.tensor(
        tuple(map(float, _POINT)), dtype=torch.float64, requires_grad=True
    )
    data = dict(zip(("p", "a", "b"), point, strict=True))
    run = sample_program(
        module, "answered", data=data, sites=choices, distributions=TensorBackend()
    )
    addresses = tuple(
        event.detail["address"]
        for event in run.result.trace
        if event.event == "operation.requested"
        and event.detail["operation"] == str(RANDOM_SAMPLE)
    )
    (log_gradient,) = torch.autograd.grad(run.log_joint, point, retain_graph=True)
    (value_gradient,) = torch.autograd.grad(run.value, point)
    direction = point.new_tensor(tuple(map(float, _DIRECTION)))
    return addresses, (
        float(run.log_joint.exp().detach()),
        float(log_gradient @ direction),
        float(run.value.detach()),
        float(value_gradient @ direction),
    )


def _bit(probability, value):
    return probability if value else 1 - probability


def _atom(selected, value):
    p, a, b = _POINT
    dp, da, db = _DIRECTION
    probability, delta = (a, da) if selected else (b, db)
    pz, px = _bit(p, selected), _bit(probability, value)
    dz, dx = (dp if selected else -dp), (delta if value else -delta)
    mass = ExactJvp(pz * px, dz * px + pz * dx)
    result = ExactJvp(2 * value + a, da) if selected else ExactJvp(3 * value - b, -db)
    return mass, result


def test_authored_completion_checks_normalized_measure_at_original_addresses():
    original = _compiler(_SOURCE).qiec_module
    compiler = _compiler(_SOURCE + _CLAIM)
    source = compiler.qiec_module
    assert isinstance(source, QiecModule) and dumps(source) == dumps(original)
    folded = compiler.authored_bernoulli_completion("completed", _POINT, _DIRECTION)
    decoded = loads(dumps(folded.completed_module))
    assert isinstance(decoded, QiecModule)
    verified = compiler.authored_bernoulli_completion(
        "completed", _POINT, _DIRECTION, completed_module=decoded
    )
    assert verified == folded
    assert folded.computation == next(
        c.id for c in source.computations if c.name == "trial"
    )
    assert folded.projected == folded.source
    assert len(folded.source) == 4 and len(folded.extended) == 8
    assert (folded.source_steps, folded.completed_steps) == (50, 184)

    original_atoms = {atom.history: (atom.mass, atom.result) for atom in folded.source}
    extended_atoms = {
        atom.history: (atom.mass, atom.result) for atom in folded.extended
    }
    (left, l_probability), (right, r_probability) = folded.auxiliaries
    assert (l_probability, r_probability) == (Fraction(1, 4), Fraction(3, 8))

    for choice, observed in product((False, True), repeat=2):
        active, inactive = (left, right) if choice else (right, left)
        active_label, inactive_label = (
            ("left", "right") if choice else ("right", "left")
        )
        mass, result = _atom(choice, observed)
        key = ((folded.selector, choice), (active, observed))
        assert original_atoms[key] == (mass, result)
        native_choices = {"choice": choice, active_label: observed}
        native, numbers = _replay(source, native_choices)
        assert numbers == pytest.approx(
            (mass.value, mass.tangent / mass.value, result.value, result.tangent)
        )
        for extra in (False, True):
            q = Fraction(3, 8) if choice else Fraction(1, 4)
            factor = _bit(q, extra)
            assert extended_atoms[(*key, (inactive, extra))] == (
                ExactJvp(mass.value * factor, mass.tangent * factor),
                result,
            )
            completed, numbers = _replay(
                decoded, {**native_choices, inactive_label: extra}
            )
            other, _ = _replay(source, {"choice": not choice, inactive_label: extra})
            assert completed == (*native, other[1])
            assert numbers == pytest.approx(
                (
                    mass.value * factor,
                    mass.tangent / mass.value,
                    result.value,
                    result.tangent,
                )
            )
    # E[Y] = p·3a + (1-p)·2b. Differentiate both mixture and conditional terms.
    assert sum(
        atom.mass.value * atom.result.value for atom in folded.extended
    ) == Fraction(105, 64)
    assert sum(
        atom.mass.tangent * atom.result.value + atom.mass.value * atom.result.tangent
        for atom in folded.extended
    ) == Fraction(131, 280)


def test_replacing_an_auxiliary_preserves_the_projection_but_invalidates_the_completion():
    original = _compiler(_SOURCE + _CLAIM)
    changed = _compiler(_SOURCE + _CLAIM.replace("0.375", "0.875"))
    before = original.authored_bernoulli_completion("completed", _POINT, _DIRECTION)
    after = changed.authored_bernoulli_completion("completed", _POINT, _DIRECTION)
    assert before.computation == after.computation
    assert before.selector == after.selector
    assert before.source == before.projected == after.source == after.projected
    assert before.extended != after.extended
    with pytest.raises(
        JvpUnsupported, match="selected source or declared auxiliary laws"
    ):
        changed.authored_bernoulli_completion(
            "completed", _POINT, _DIRECTION, completed_module=before.completed_module
        )


def test_roundtrips_the_existing_option_grammar_and_binds_parsed_real_literals():
    syntax = parse(_SOURCE + _CLAIM.replace("0.375", "0.1"))
    claim = syntax.statements[-1]
    assert isinstance(claim, QiecBernoulliCompletionDecl)
    assert (claim.name, claim.computation, claim.sites) == (
        "completed",
        "trial",
        ("right", "left"),
    )
    emitted = module_to_source(syntax)
    assert module_to_source(parse(emitted)) == emitted
    report = _compiler(emitted).authored_bernoulli_completion(
        "completed", _POINT, _DIRECTION
    )
    assert report.auxiliaries[1][1] == Fraction(3602879701896397, 36028797018963968)
    assert report.projected == report.source


@pytest.mark.parametrize(
    ("first", "replacement", "message"),
    (
        ("completion=trial", "completion=answered", "unknown authored computation"),
        ("completion=trial", "completion=decoy", "direct draw and its selector"),
        ('"right", "left"', '"right", "foreign"', "each actual arm site"),
        ('"right", "left"', '"right", "choice"', "each actual arm site"),
        ('"right", "left"', '"right", "right"', "each actual arm site"),
        ("0.375", "0", "exact interior Real"),
        ("0.375", "1.0", "exact interior Real"),
        ("0.375", "-0.125", "exact interior Real"),
    ),
)
def test_rejects_wrong_owner_scope_and_auxiliary_law(first, replacement, message):
    with pytest.raises(QiecDiagnosticError, match=message) as error:
        _compiler(_SOURCE + _CLAIM.replace(first, replacement)).qiec_module
    assert error.value.code == "qiec-effect-completion"
    assert (error.value.file, error.value.line, error.value.column) == (
        "completion.qvr",
        _SOURCE.count("\n") + 1,
        0,
    )


def test_requires_the_actual_checked_nominal_random_owner():
    # The same Boolean control can name a different nominal effect.
    counterexample = """\
effect Other
    sample : Real -> Bool

instance fake : Other

define trial(p : Real, a : Real, b : Real) : Real !{fake} =
    let choice <- perform fake.sample(p)
    if choice then
        let value <- perform fake.sample(a)
        return real(value)
    else
        let value <- perform fake.sample(b)
        return real(value)
"""
    with pytest.raises(
        QiecDiagnosticError, match="one nominal Random instance"
    ) as error:
        _compiler(counterexample + _CLAIM).qiec_module
    assert error.value.code == "qiec-effect-completion"


def test_static_validation_and_replay_guards_remain_distinct():
    with pytest.raises(
        ParseError, match="two literal sites and two numeric probabilities"
    ):
        parse(_SOURCE + _CLAIM.replace("0.375, 0.25", "0.375"))
    with pytest.raises(QiecDiagnosticError, match="already declared"):
        _compiler(_SOURCE + _CLAIM + _CLAIM).qiec_module
    compiler = _compiler(_SOURCE + _CLAIM)
    assert compiler.qiec_module is not None
    with pytest.raises(ValueError, match="unknown authored Bernoulli completion"):
        compiler.authored_bernoulli_completion("trial", _POINT, _DIRECTION)
    with pytest.raises(JvpUnsupported, match="strictly between zero and one"):
        compiler.authored_bernoulli_completion(
            "completed", (0, *_POINT[1:]), _DIRECTION
        )
    with pytest.raises(JvpLimit, match="step budget"):
        compiler.authored_bernoulli_completion("completed", _POINT, _DIRECTION, fuel=1)


def test_public_target_checks_the_declaration_and_keeps_the_original_program():
    original = transpile(parse(_SOURCE), target="pyro")
    authored = transpile(parse(_SOURCE + _CLAIM), target="pyro")
    assert authored == original
    assert b"def model" in authored
    with pytest.raises(QiecDiagnosticError, match="each actual arm site"):
        transpile(
            parse(_SOURCE + _CLAIM.replace('"right", "left"', '"right", "foreign"')),
            target="pyro",
        )
