"""A refinement's inherited rules are its base's rules: same weights, guards, and computed weights.

An inherited rule reads the base rule's learned weight on the forgetful
images of its bindings, so training the refinement trains the base, and
the two give every agreeing sentence the same goal weight. A guard or a
computed weight of an inherited rule is the base's, read on the refined
items through the forgetful map. A restated rule keeps its own
parameters.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec.program_runtime import run_deduction

from tests.dsl.lexical._refinement import AGREE, BASE, GRAMMATICAL

STEP = 0.3
"""The SGD learning rate."""

GUARDED = (
    """object Word : FinSet 12

deduction CCG : Word -> Word [start=S, depth=4]
    atoms S, NP, N, Fwd, Bwd, span, the, dog, sleeps
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[guard=below_s]
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[weight=mass]
    lexicon
        "the" : Fwd(NP, N) = the
        "dog", "dogs" : N = dog
        "sleeps", "sleep" : Bwd(S, NP) = sleeps

define below_s(i : Int, k : Int, x : CCG.Item, y : CCG.Item, j : Int) : Bool !{} =
    case x motive => Bool
        CCG.S =>
            return false
        CCG.NP =>
            return k == 1
        _ =>
            return true

define mass(i : Int, k : Int, y : CCG.Item, j : Int, x : CCG.Item) : LogWeight !{} =
    case y
        CCG.NP =>
            return weight(log(0.5))
        _ =>
            return weight(log(0.25))
"""
    + AGREE
)
"""A base with a guarded rule and a computed-weight rule, and its agreement refinement."""


def _goal(program, name: str, sentence: str) -> float:
    return float(program.deductions[name](sentence.split()).goal_weight().detach())


def test_inherited_rules_have_no_parameters_of_their_own() -> None:
    program = loads(BASE + AGREE)
    names = [n for n, _ in program.deductions["Agree"].named_parameters()]
    assert not any("rule_fwd_app" in n or "rule_bwd_app" in n for n in names), names


def test_training_the_refinement_trains_the_base() -> None:
    program = loads(BASE + AGREE)
    base, agree = program.deductions["CCG"], program.deductions["Agree"]
    for sentence in GRAMMATICAL:
        assert _goal(program, "Agree", sentence) == pytest.approx(
            _goal(program, "CCG", sentence), abs=1e-12
        )
    before = {n: float(p) for n, p in base.named_parameters()}
    optimizer = torch.optim.SGD(base.parameters(), lr=STEP)
    optimizer.zero_grad()
    (-agree("the dogs sleep".split()).goal_weight()).backward()
    optimizer.step()
    after = {n: float(p) for n, p in base.named_parameters()}
    assert any(after[n] != before.get(n, 0.0) for n in after), (before, after)
    for sentence in GRAMMATICAL:
        assert _goal(program, "Agree", sentence) == pytest.approx(
            _goal(program, "CCG", sentence), abs=1e-9
        )


def test_the_reference_machine_reads_the_base_weights() -> None:
    program = loads(BASE + AGREE)
    for sentence in GRAMMATICAL:
        tokens = sentence.split()
        base = run_deduction(program.qiec, "CCG", tokens=tokens).weight
        agree = run_deduction(program.qiec, "Agree", tokens=tokens).weight
        assert float(agree) == pytest.approx(float(base), abs=1e-12), sentence


def test_a_restated_rule_keeps_its_own_parameters() -> None:
    restated = AGREE.replace(
        "    lexicon\n",
        "    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[learnable]\n"
        "    lexicon\n",
    )
    program = loads(BASE + restated)
    names = [n for n, _ in program.deductions["Agree"].named_parameters()]
    assert any("rule_fwd_app" in n for n in names) or not names
    agree = program.deductions["Agree"]
    agree("the dog sleeps".split()).goal_weight()
    names = [n for n, _ in agree.named_parameters()]
    assert any("rule_fwd_app" in n for n in names), names


def test_guards_and_computed_weights_transport() -> None:
    program = loads(GUARDED)
    for sentence in GRAMMATICAL:
        tokens = sentence.split()
        base = run_deduction(program.qiec, "CCG", tokens=tokens).weight
        agree = run_deduction(program.qiec, "Agree", tokens=tokens).weight
        assert float(base) > -1e300, sentence
        assert float(agree) == pytest.approx(float(base), abs=1e-12), sentence
    for sentence in ("the dog sleep", "the dogs sleeps"):
        agree = run_deduction(program.qiec, "Agree", tokens=sentence.split()).weight
        assert float(agree) < -1e300, sentence
    # The agenda runs the transported guard and weight as the reference
    # machine does.
    for sentence in (*GRAMMATICAL, "the dog sleep", "the dogs sleeps"):
        for name in ("CCG", "Agree"):
            expected = run_deduction(program.qiec, name, tokens=sentence.split())
            assert _goal(program, name, sentence) == pytest.approx(
                float(expected.weight), abs=1e-6
            ), (name, sentence)


def test_lazy_entries_read_transported_guards_with_fixed_variables() -> None:
    lazy = (
        GUARDED.replace(
            '        "the" : Fwd(NP, N) = the\n',
            '        "the" : ∀ D in Det. D = the #[instantiate=lazy]\n',
        )
        .replace("    lexicon\n", "    categories Det = Fwd(NP, N)\n    lexicon\n", 1)
        .replace("Fwd(NP[n], N[n]) = the", "Fwd(NP[n], N[n]) = the #[instantiate=lazy]")
    )
    bounded = loads(GUARDED)
    program = loads(lazy)
    for sentence in (*GRAMMATICAL, "the dog sleep", "the dogs sleeps"):
        tokens = sentence.split()
        for name in ("CCG", "Agree"):
            expected = run_deduction(bounded.qiec, name, tokens=tokens).weight
            found = run_deduction(program.qiec, name, tokens=tokens).weight
            assert float(found) == pytest.approx(float(expected), abs=1e-12), (
                name,
                sentence,
            )
            # A rule specialized from an inherited rule runs the
            # transported guard and weight on the agenda too.
            assert _goal(program, name, sentence) == pytest.approx(
                float(expected), abs=1e-6
            ), (name, sentence)
