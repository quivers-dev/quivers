"""Semirings as theory parameters: instances, convergence, the free chart, products."""

from __future__ import annotations

import math
import zlib

import pytest
import torch

from quivers.dsl import CompileError, loads
from quivers.dsl.semirings import (
    CheckedSemiring,
    FreeChart,
    ModelHomomorphism,
    evaluate,
    free_chart,
    goal_value,
    homomorphism,
    joint,
    polynomial,
    product,
    specialize,
)
from quivers.dsl.semirings.instances import SemiringError
from quivers.gat import BoolValue
from quivers.qiec.program_runtime import run_deduction
from quivers.stochastic.agenda import DeductionSystem
from quivers.stochastic.semiring import BOOLEAN, COUNTING

INSTANCES = ("LogProb", "Viterbi", "Boolean", "Counting")

#: The deductions of the existing deduction tests, each with the input its
#: tests run it on; ``HEAD`` is where the semiring parameter goes.
AB = """\
deduction NAME[S HEAD] : Term -> Term [start=S, depth=6]
    atoms S, NP, N, Fwd, Bwd, span, the, dog, runs
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[learnable]
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[learnable]
    lexicon
        "the"  : Fwd(NP, N) = the  #[learnable]
        "dog"  : N          = dog  #[learnable]
        "runs" : Bwd(S, NP) = runs #[learnable]
"""

AMBIGUOUS = """\
deduction NAME[S HEAD] : Term -> Term [start=S, depth=6]
    atoms S, NP, VP, PP, V, P, N, span, saw, man, telescope, with, a
    rule s_np_vp : span(I, K, NP), span(K, J, VP) |- span(I, J, S) #[learnable]
    rule vp_v_np : span(I, K, V), span(K, J, NP) |- span(I, J, VP) #[learnable]
    rule vp_vp_pp : span(I, K, VP), span(K, J, PP) |- span(I, J, VP) #[learnable]
    rule np_np_pp : span(I, K, NP), span(K, J, PP) |- span(I, J, NP) #[learnable]
    rule pp_p_np : span(I, K, P), span(K, J, NP) |- span(I, J, PP) #[learnable]
    lexicon
        "I"         : NP = a         #[learnable]
        "saw"       : V  = saw       #[learnable]
        "man"       : NP = man       #[learnable]
        "telescope" : NP = telescope #[learnable]
        "with"      : P  = with      #[learnable]
"""

WHOLE_SPAN = AB.replace(
    "rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y))",
    "rule bwd_app : span(I, J, Y), span(K, J, Bwd(X, Y))",
).replace("[start=S, depth=6]", "[start=S, depth=6, tolerance=0.0]")

CASES = {
    "ab": (AB, "the dog runs".split()),
    "ambiguous": (AMBIGUOUS, "I saw man with telescope".split()),
    "ambiguous-long": (AMBIGUOUS, "I saw man with telescope with man".split()),
    "whole-span": (WHOLE_SPAN, "the dog runs".split()),
}


def _program(template: str) -> object:
    """A program with one generic and one fixed copy of a deduction per instance.

    Parameters
    ----------
    template : str
        The deduction, with ``NAME`` and ``HEAD`` to fill.

    Returns
    -------
    Program
        The compiled program.
    """
    source = "import std.semiring as SR\n\nobject Term : FinSet 16\n\n"
    source += template.replace("NAME", "Free").replace("HEAD", ": SR.Semiring")
    for instance in INSTANCES:
        source += "\n" + template.replace("NAME", instance).replace(
            "HEAD", f"= SR.{instance}"
        )
    return loads(source)


def _seed(system: DeductionSystem) -> None:
    """Give every learned weight a value fixed by its name within its deduction.

    Parameters
    ----------
    system : DeductionSystem
        A compiled deduction; copies of one declaration get equal weights.
    """
    with torch.no_grad():
        for module in system.modules.values():
            for name, parameter in module.named_parameters():
                code = zlib.crc32(name.encode())
                values = torch.tensor(
                    [
                        -((code >> shift) % 97) / 40.0
                        for shift in range(parameter.numel())
                    ],
                    dtype=parameter.dtype,
                )
                parameter.copy_(values.reshape(parameter.shape))


def _instance(program: object, name: str) -> CheckedSemiring:
    return program.semirings[f"std.semiring:{name}"]  # type: ignore[attr-defined]


@pytest.mark.parametrize("case", sorted(CASES))
def test_one_free_chart_specializes_to_every_direct_computation(case: str) -> None:
    template, tokens = CASES[case]
    program = _program(template)
    systems = program.deductions  # type: ignore[attr-defined]
    for system in systems.values():
        _seed(system)
    chart = free_chart(systems["Free"], tokens)
    assert bool(chart.goals) == (case != "whole-span")
    for instance in INSTANCES:
        specialized = goal_value(chart, homomorphism(_instance(program, instance)))
        direct = systems[instance](tokens).goal_weight()
        assert float(specialized) == pytest.approx(float(direct), rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("case", ["ab", "ambiguous"])
def test_the_free_chart_agrees_with_the_reference_machine(case: str) -> None:
    template, tokens = CASES[case]
    program = _program(template)
    systems = program.deductions  # type: ignore[attr-defined]
    chart = free_chart(systems["Free"], tokens)
    for instance in INSTANCES:
        specialized = goal_value(chart, homomorphism(_instance(program, instance)))
        reference = run_deduction(program.qiec, instance, tokens=tokens).weight  # type: ignore[attr-defined]
        assert float(specialized) == pytest.approx(float(reference), rel=1e-6, abs=1e-6)


def test_the_polynomial_of_the_goal_is_the_free_element_every_specialization_factors_through() -> (
    None
):
    template, tokens = CASES["ambiguous-long"]
    program = _program(template)
    systems = program.deductions  # type: ignore[attr-defined]
    for system in systems.values():
        _seed(system)
    chart = free_chart(systems["Free"], tokens)
    (goal,) = chart.goals
    value = polynomial(chart, goal)
    assert sum(value.values()) == int(goal_value(chart, homomorphism(COUNTING)))
    assert sum(value.values()) == 5
    for instance in INSTANCES:
        target = homomorphism(_instance(program, instance))
        assert float(evaluate(value, chart, target)) == pytest.approx(
            float(goal_value(chart, target)), rel=1e-6, abs=1e-6
        )


def test_a_product_of_two_deductions_computes_both_results_in_one_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    template, tokens = CASES["ambiguous-long"]
    program = _program(template)
    systems = program.deductions  # type: ignore[attr-defined]
    for system in systems.values():
        _seed(system)
    runs: list[str] = []
    original = DeductionSystem.run

    def counted(self: DeductionSystem, *args: object, **kwargs: object) -> object:
        runs.append(self.name)
        return original(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(DeductionSystem, "run", counted)
    inside, count = joint(
        (systems["LogProb"], _instance(program, "LogProb")),
        (systems["Counting"], _instance(program, "Counting")),
        tokens,
    )
    assert len(runs) == 1
    monkeypatch.setattr(DeductionSystem, "run", original)
    assert float(inside) == pytest.approx(
        float(systems["LogProb"](tokens).goal_weight()), rel=1e-6
    )
    assert float(count) == 5.0 == float(systems["Counting"](tokens).goal_weight())


def test_a_product_of_deductions_with_different_rules_is_refused() -> None:
    program = _program(AB)
    other = _program(AMBIGUOUS)
    with pytest.raises(SemiringError, match="do not share one derivation hypergraph"):
        joint(
            (program.deductions["LogProb"], _instance(program, "LogProb")),  # type: ignore[attr-defined]
            (other.deductions["Counting"], _instance(other, "Counting")),  # type: ignore[attr-defined]
            "the dog runs".split(),
        )


def test_a_free_chart_specializes_to_a_finite_model_of_a_semiring_theory() -> None:
    template, tokens = CASES["ambiguous"]
    source = (
        "import std.semiring as SR\n\nobject Term : FinSet 16\n\n"
        "define no() : Bool !{} =\n    return false\n\n"
        "define yes() : Bool !{} =\n    return true\n\n"
        "define either(a : Bool, b : Bool) : Bool !{} =\n    return a || b\n\n"
        "define both(a : Bool, b : Bool) : Bool !{} =\n    return a && b\n\n"
        "model Truth of SR.Semiring\n    W = Bool\n    zero = no\n    one = yes\n"
        "    plus = either\n    times = both\n\n"
        + template.replace("NAME", "Free").replace("HEAD", ": SR.Semiring")
    )
    program = loads(source)
    chart = free_chart(program.deductions["Free"], tokens)  # type: ignore[attr-defined]
    model = program.theory_layer.models["Truth"]  # type: ignore[attr-defined]
    found = goal_value(chart, ModelHomomorphism(model, lambda _: BoolValue(value=True)))
    assert found == BoolValue(value=True)
    nowhere = goal_value(
        chart, ModelHomomorphism(model, lambda _: BoolValue(value=False))
    )
    assert nowhere == BoolValue(value=False)


CYCLE = """\
import std.semiring as SR

object Term : FinSet 4

deduction Loop[S HEAD] : Term -> Term [start=B]
    atoms A, B
    rule ab : A |- B
    rule ba : B |- A
"""


@pytest.mark.parametrize("instance", ["Counting", "LogProb", "Viterbi"])
def test_a_cyclic_deduction_over_a_semiring_without_a_fixpoint_is_refused(
    instance: str,
) -> None:
    with pytest.raises(CompileError) as captured:
        loads(CYCLE.replace("HEAD", f"= SR.{instance}"))
    message = str(captured.value)
    assert "may derive an item from itself" in message
    assert "'ab'" in message and "'ba'" in message
    assert f"std.semiring:{instance}" in message
    assert "line 5" in message


def test_a_cyclic_deduction_with_no_parameter_runs_in_the_log_semiring_and_is_refused() -> (
    None
):
    with pytest.raises(CompileError, match="the log semiring guarantees no fixpoint"):
        loads(CYCLE.replace("[S HEAD]", ""))


@pytest.mark.parametrize(
    "head",
    [
        "= SR.Boolean",
        "= SR.Tropical",
        ": SR.ClosedSemiring",
        ": SR.OmegaContinuousSemiring",
    ],
)
def test_a_cyclic_deduction_in_a_convergent_theory_is_accepted(head: str) -> None:
    program = loads(CYCLE.replace("HEAD", head))
    assert "Loop" in program.deductions  # type: ignore[attr-defined]


def test_a_declared_stopping_rule_admits_a_cyclic_deduction() -> None:
    program = loads(
        CYCLE.replace("HEAD", "= SR.Counting").replace(
            "[start=B]", "[start=B, tolerance=0.5]"
        )
    )
    assert "Loop" in program.deductions  # type: ignore[attr-defined]


def test_rules_that_strictly_grow_their_items_are_not_a_cycle() -> None:
    source = (
        "import std.semiring as SR\n\nobject Term : FinSet 16\n\n"
        "deduction Grow[S = SR.Counting] : Term -> Term [start=Goal, depth=8]\n"
        "    atoms A, F, P, Goal\n    rule grow : P(X) |- P(F(X))\n"
        "    rule finish : P(F(F(A))) |- Goal\n"
    )
    assert "Grow" in loads(source).deductions  # type: ignore[attr-defined]


def test_a_cyclic_free_chart_needs_a_convergent_target_or_a_height() -> None:
    program = loads(CYCLE.replace("HEAD", ": SR.ClosedSemiring"))
    chart: FreeChart = free_chart(
        program.deductions["Loop"], [(("atom", "A"), torch.tensor(0.0))]
    )  # type: ignore[attr-defined]
    assert not chart.acyclic
    with pytest.raises(SemiringError, match="has a cycle"):
        specialize(chart, homomorphism(_instance(program, "Counting")))
    boolean = goal_value(chart, homomorphism(_instance(program, "Boolean")))
    assert float(boolean) == 1.0
    # A, then B from A, then A from B: the derivations of B of height at most 6.
    assert float(goal_value(chart, homomorphism(COUNTING), height=6)) == 3.0
    assert float(goal_value(chart, homomorphism(BOOLEAN), height=1)) == 0.0


def test_the_std_instances_record_the_status_of_every_law() -> None:
    program = _program(AB)
    boolean = _instance(program, "Boolean")
    assert boolean.convergent
    assert {record.status for record in boolean.laws} == {"established"}
    assert all("decided" in record.evidence for record in boolean.laws)
    log = _instance(program, "LogProb")
    assert not log.convergent
    assert {record.status for record in log.laws} == {"established"}
    assert all("proved" in record.evidence for record in log.laws)
    tropical = {
        record.law.rsplit(".", 1)[1]: record
        for record in _instance(program, "Tropical").laws
    }
    assert tropical["sum_star"].status == "assumed"
    assert tropical["product_star"].status == "assumed"
    assert tropical["star_unfold"].status == "established"


IDEMPOTENT = """\
import std.semiring as SR

theory Idempotent
    include SR.Semiring
    equations
        plus_idem : plus(x, x) = x

semiring Bad : Idempotent = algebra LogProb on LogWeight
"""


def test_an_instance_that_violates_a_law_is_refused_with_the_assignment() -> None:
    with pytest.raises(CompileError) as captured:
        loads(IDEMPOTENT)
    message = str(captured.value)
    assert "violates the law 'Idempotent.plus_idem'" in message
    assert "at x = " in message and "the left side is" in message


def test_an_instance_whose_closure_diverges_is_not_a_closed_semiring() -> None:
    with pytest.raises(CompileError, match="the closure of LogProb has no value there"):
        loads(
            "import std.semiring as SR\n\nsemiring L : SR.ClosedSemiring = algebra LogProb on LogWeight\n"
        )


def test_a_law_the_evidence_does_not_establish_must_be_assumed() -> None:
    source = "import std.semiring as SR\n\nsemiring T : SR.OmegaContinuousSemiring = algebra Tropical on Real\n"
    with pytest.raises(CompileError, match="declare `assume sum_star`"):
        loads(source)
    program = loads(source + "    assume sum_star, product_star\n")
    assert program.semirings["T"].convergent  # type: ignore[attr-defined]
    with pytest.raises(CompileError, match="which the checker establishes"):
        loads(source + "    assume distrib, sum_star, product_star\n")


def test_a_distributivity_violating_model_is_refuted_with_a_counterexample() -> None:
    source = (
        "import std.semiring as SR\n\n"
        "define no() : Bool !{} =\n    return false\n\n"
        "define yes() : Bool !{} =\n    return true\n\n"
        "define either(a : Bool, b : Bool) : Bool !{} =\n    return a || b\n\n"
        "define differ(a : Bool, b : Bool) : Bool !{} =\n    return a != b\n\n"
        "model Broken of SR.Semiring\n    W = Bool\n    zero = no\n    one = yes\n"
        "    plus = either\n    times = differ\n"
    )
    with pytest.raises(CompileError) as captured:
        loads(source)
    message = str(captured.value)
    assert "model 'Broken'" in message
    assert "violates the law" in message
    assert "distrib" in message or "times_unit" in message or "annihilate" in message
    assert "the left side is" in message


def test_an_unknown_instance_is_refused_with_the_instances_in_scope() -> None:
    source = "import std.semiring as SR\n\nobject Term : FinSet 16\n\n" + AB.replace(
        "NAME", "G"
    ).replace("HEAD", "= Inside")
    with pytest.raises(Exception) as captured:
        loads(source)
    message = str(captured.value)
    assert "'Inside', which is not a semiring instance in scope" in message
    assert "std.semiring:LogProb" in message and "std.semiring:Counting" in message
    with pytest.raises(Exception, match="module std.semiring exports no 'Inside'"):
        loads(source.replace("= Inside", "= SR.Inside"))


def test_the_semiring_option_is_refused_with_the_header_to_write() -> None:
    source = "object Term : FinSet 16\n\n" + AB.replace("NAME[S HEAD]", "G").replace(
        "[start=S", "[semiring=Viterbi, start=S"
    )
    with pytest.raises(
        Exception, match=r"write `deduction G\[S = std.semiring.Viterbi\]`"
    ):
        loads(source)


def test_a_generic_deduction_must_range_over_a_semiring_theory() -> None:
    source = "import std.semiring as SR\n\nobject Term : FinSet 16\n\n" + AB.replace(
        "NAME", "G"
    ).replace("HEAD", ": SR.Carrier")
    with pytest.raises(
        CompileError, match="not a theory that includes std.semiring:Semiring"
    ):
        loads(source)


def test_the_specialization_is_a_homomorphism_of_the_product() -> None:
    template, tokens = CASES["ambiguous"]
    program = _program(template)
    chart = free_chart(program.deductions["Free"], tokens)  # type: ignore[attr-defined]
    pair = goal_value(
        chart,
        product(
            homomorphism(_instance(program, "Viterbi")),
            homomorphism(_instance(program, "Counting")),
        ),
    )
    assert float(pair[0]) == pytest.approx(0.0)
    assert float(pair[1]) == 2.0
    assert math.isclose(
        float(goal_value(chart, homomorphism(_instance(program, "LogProb")))),
        math.log(2.0),
    )


UNARY_CCG = """\
import std.semiring as SR

object Term : FinSet 16

deduction CCG[S = SR.Counting] : Term -> Term [start=S, depth=4]
    atoms S, NP, N, Fwd, Bwd, span, the, dog, runs
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    rule bare : span(I, J, N) |- span(I, J, NP)
    rule lift : span(I, J, NP) |- span(I, J, Fwd(S, Bwd(S, NP)))
    lexicon
        "the"  : Fwd(NP, N) = the
        "dog"  : N          = dog
        "runs" : Bwd(S, NP) = runs
"""


def test_a_lexical_grammar_whose_unary_rules_cannot_cycle_needs_no_stop() -> None:
    program = loads(UNARY_CCG)
    chart = program.deductions["CCG"]  # type: ignore[attr-defined]
    assert float(chart("dog runs".split()).goal_weight()) == 2.0


def test_a_unary_pair_that_cycles_is_refused_with_its_cycle() -> None:
    source = UNARY_CCG.replace(
        "    rule lift : span(I, J, NP) |- span(I, J, Fwd(S, Bwd(S, NP)))\n",
        "    rule back : span(I, J, NP) |- span(I, J, N)\n",
    )
    with pytest.raises(CompileError) as captured:
        loads(source)
    message = str(captured.value)
    assert "rules 'back', 'bare' form a cycle" in message


def test_steps_that_grow_and_shrink_the_size_may_cycle() -> None:
    source = (
        "import std.semiring as SR\n\nobject Term : FinSet 4\n\n"
        "deduction Wrap[S = SR.Counting] : Term -> Term [start=B]\n"
        "    atoms A, B, F\n    rule wrap : P(X) |- P(F(X))\n    rule unwrap : P(F(X)) |- P(X)\n"
    )
    with pytest.raises(CompileError, match="rules 'unwrap', 'wrap' form a cycle"):
        loads(source)
