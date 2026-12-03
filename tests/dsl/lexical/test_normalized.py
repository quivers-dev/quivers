"""Polymorphic entries, lazy instantiation, and refinements under ``normalize=lhs``.

Each instance of a learnable polymorphic entry is a production of its
category whose free log-weight is its entry's family, so the family is
tied across the groups its instances join. A lazily instantiated entry's
instances are productions too, though no axioms: a rule specialized to the
placeholder reads its source rule's production and the consumed
instance's, so lazy and bounded instantiation give every sentence the same
goal weight. An entry a chart lexical rule derives is a production of its
category too, so the chart and the compiled lexicon agree. A refinement's
inherited rule is a production of the refinement whose free log-weight is
its base rule's. The tests pin these on both engines, before and after a
gradient step.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec.program_runtime import run_deduction

GRAMMAR = """object Word : FinSet 12

deduction Coord : Word -> Word [start=S, depth=3, normalize=lhs]
    atoms S, NP, VP, Fwd, Bwd, john, mary, sleeps, snores, and_c, but_c
    categories Coordinable = S, VP
    rule s : span(I, K, NP), span(K, J, VP) |- span(I, J, S) #[learnable]
    rule s_conj : span(I, K, S), span(K, J, Bwd(S, S)) |- span(I, J, S) #[learnable]
    rule s_arg : span(I, K, Fwd(Bwd(S, S), S)), span(K, J, S) |- span(I, J, Bwd(S, S)) #[learnable]
    rule vp_conj : span(I, K, VP), span(K, J, Bwd(VP, VP)) |- span(I, J, VP) #[learnable]
    rule vp_arg : span(I, K, Fwd(Bwd(VP, VP), VP)), span(K, J, VP) |- span(I, J, Bwd(VP, VP)) #[learnable]
    lexicon
        "john" : NP = john #[learnable]
        "mary" : NP = mary #[learnable]
        "sleeps" : VP = sleeps #[learnable]
        "snores" : VP = snores #[learnable]
        "but" : Fwd(Bwd(S, S), S) = but_c #[learnable]
        "and", "or" : ∀ X in Coordinable. Fwd(Bwd(X, X), X) = and_c #[learnable, instantiate=MODE]
"""
"""Coordination over ground rules, its conjunction bounded or lazy."""

SENTENCES = (
    "john sleeps",
    "john sleeps and mary snores",
    "john sleeps or snores",
    "john sleeps but mary snores and john sleeps",
    "mary snores and sleeps or snores",
)


def _goals(program) -> list[float]:
    system = program.deductions["Coord"]
    return [float(system(s.split()).goal_weight().detach()) for s in SENTENCES]


def _step(program) -> None:
    system = program.deductions["Coord"]
    optimizer = torch.optim.SGD(system.parameters(), lr=0.5)
    optimizer.zero_grad()
    loss = torch.zeros(())
    for sentence in SENTENCES[1:4]:
        loss = loss - system(sentence.split()).goal_weight()
    loss.backward()
    optimizer.step()


def _family(program) -> torch.nn.Parameter:
    (parameter,) = [
        p
        for name, p in program.deductions["Coord"].named_parameters()
        if "lexical__entry" in name
    ]
    return parameter


@pytest.mark.parametrize("per_instance", [False, True])
def test_lazy_and_bounded_agree_before_and_after_a_step(per_instance: bool) -> None:
    grammar = GRAMMAR
    if per_instance:
        grammar = grammar.replace(
            "#[learnable, instantiate=", "#[learnable, per_instance, instantiate="
        )
    bounded = loads(grammar.replace("MODE", "bounded"))
    lazy = loads(grammar.replace("MODE", "lazy"))
    expected = _goals(bounded)
    assert all(value > -1e300 for value in expected), expected
    assert all(value < 0 for value in expected[1:]), expected
    assert _goals(lazy) == pytest.approx(expected, abs=1e-6)
    _step(bounded)
    _step(lazy)
    after = _goals(bounded)
    assert after != pytest.approx(expected, abs=1e-6)
    assert _goals(lazy) == pytest.approx(after, abs=1e-6)


def test_the_entry_family_is_one_production_weight_across_groups() -> None:
    for mode in ("bounded", "lazy"):
        program = loads(GRAMMAR.replace("MODE", mode))
        family = _family(program)
        system = program.deductions["Coord"]
        (-system("john sleeps and mary snores".split()).goal_weight()).backward()
        assert family.grad is not None and float(family.grad) != 0.0, mode


@pytest.mark.parametrize("mode", ["bounded", "lazy"])
def test_the_reference_machine_agrees(mode: str) -> None:
    program = loads(GRAMMAR.replace("MODE", mode))
    expected = _goals(program)
    found = [
        float(run_deduction(program.qiec, "Coord", tokens=s.split()).weight)
        for s in SENTENCES
    ]
    assert found == pytest.approx(expected, abs=1e-6)


def _predicative(mode: str, rule: str) -> str:
    """The grammar with a lexical rule making a verb phrase a predicate.

    Parameters
    ----------
    mode : str
        ``bounded`` or ``lazy``, for "and".
    rule : str
        ``compile`` or ``chart``, for the lexical rule.

    Returns
    -------
    str
        The source.
    """
    return GRAMMAR.replace("MODE", mode).replace(
        "    lexicon\n",
        "    rule s_pred : span(I, K, NP), span(K, J, Bwd(S, NP)) |- span(I, J, S) "
        "#[learnable]\n"
        "    lexical rule pred : span(I, J, VP) |- span(I, J, Bwd(S, NP)) "
        f"#[learnable, mode={rule}, bound=2]\n    lexicon\n",
    )


def test_a_chart_lexical_rule_reads_the_derived_entries_productions() -> None:
    # Normalized, a derived entry weighs its own production, so the chart
    # and the compiled lexicon agree before and after a step, with lazy or
    # bounded "and".
    programs = [
        loads(_predicative(mode, rule))
        for mode in ("bounded", "lazy")
        for rule in ("compile", "chart")
    ]
    expected = _goals(programs[0])
    assert all(value > -1e300 for value in expected), expected
    for program in programs[1:]:
        assert _goals(program) == pytest.approx(expected, abs=1e-6)
    for program in programs:
        found = run_deduction(program.qiec, "Coord", tokens=SENTENCES[0].split())
        assert float(found.weight) == pytest.approx(expected[0], abs=1e-6)
        _step(program)
    after = _goals(programs[0])
    assert after != pytest.approx(expected, abs=1e-6)
    for program in programs[1:]:
        assert _goals(program) == pytest.approx(after, abs=1e-6)


REFINED = """object Word : FinSet 12

deduction Base : Word -> Word [start=Root, depth=3, normalize=lhs]
    atoms Root, S, NP, VP, Stop, john, dogs, sleeps, sleep, stop
    rule root : span(I, K, S), span(K, J, Stop) |- span(I, J, Root) #[learnable]
    rule bare : span(I, J, S) |- span(I, J, Root) #[learnable]
    rule s : span(I, K, NP), span(K, J, VP) |- span(I, J, S) #[learnable]
    lexicon
        "john", "dogs" : NP = john
        "sleeps", "sleep" : VP = sleeps
        "." : Stop = stop

deduction Agree : Word -> Word [start=Root, depth=3, normalize=lhs]
    refines Base
    atoms NP[num : Num], VP[num : Num], sg, pl
    categories Num = sg, pl
    rule s : span(I, K, NP[n]), span(K, J, VP[n]) |- span(I, J, S) #[learnable]
    lexicon
        "john" : NP[sg] = john
        "dogs" : NP[pl] = john
        "sleeps" : VP[sg] = sleeps
        "sleep" : VP[pl] = sleeps
"""
"""A normalized base and an agreement refinement that inherits its root rules."""


def _machine(program, sentence: str, parameters: dict[str, float]) -> float:
    run = run_deduction(
        program.qiec, "Agree", tokens=sentence.split(), parameters=parameters
    )
    return float(run.weight)


def test_a_refinement_reads_its_base_productions_on_both_engines() -> None:
    program = loads(REFINED)
    base, agree = program.deductions["Base"], program.deductions["Agree"]
    root = {
        name: p
        for name, p in base.named_parameters()
        if "rule_root" in name or "rule_bare" in name
    }
    assert len(root) == 2, [n for n, _ in base.named_parameters()]
    sentences = ("john sleeps .", "dogs sleep", "john sleeps")
    for sentence in sentences:
        legacy = float(agree(sentence.split()).goal_weight().detach())
        assert legacy > -1e300, sentence
        assert _machine(program, sentence, {}) == pytest.approx(legacy, abs=1e-6)
    optimizer = torch.optim.SGD(base.parameters(), lr=0.5)
    optimizer.zero_grad()
    (-agree("john sleeps .".split()).goal_weight()).backward()
    optimizer.step()
    trained = {
        "Base.rule.root:": float(root["_rule_module.rule_root.BASE"]),
        "Base.rule.bare:": float(root["_rule_module.rule_bare.BASE"]),
    }
    assert trained["Base.rule.root:"] > 0 > trained["Base.rule.bare:"], trained
    assert not [n for n, _ in agree.named_parameters() if "rule_root" in n]
    for sentence in sentences:
        legacy = float(agree(sentence.split()).goal_weight().detach())
        assert _machine(program, sentence, trained) == pytest.approx(legacy, abs=1e-6)

    def margin(system) -> float:
        stopped = system("john sleeps .".split()).goal_weight()
        bare = system("john sleeps".split()).goal_weight()
        return float((stopped - bare).detach())

    # The two sentences differ only in the root productions, which the
    # refinement reads from its base.
    assert margin(base) > 0
    assert margin(agree) == pytest.approx(margin(base), abs=1e-6)
    assert float(agree("dogs sleeps".split()).goal_weight().detach()) < -1e300
