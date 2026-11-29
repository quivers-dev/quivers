"""Check the actual ranked effect stage, typed algebra, and counted work."""

from dataclasses import replace
from hashlib import sha256

import pytest
import torch

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    FiniteAlgebra,
    FiniteAlgebraLawError,
    FiniteEliminationWork,
    FiniteLawLimit,
    FiniteLawUnsupported,
    RANDOM_SAMPLE,
    RuntimeConfiguration,
    RuntimeSelection,
    check_ranked_weighted_elimination,
    dumps,
    run_named,
)
from quivers.qiec import finite_elimination
from tests.qiec.test_finite_elimination import (
    _DRAW_FACTORS,
    _WEIGHTED_FACTORS,
    _ranked_product_state_source,
)


def _matrix_source():
    return (
        _ranked_product_state_source(2)
        .replace("(ordered : Bool)", "()")
        .replace("ordered : Bool, ", "")
        .replace("initial(ordered)", "initial()")
        .replace("ordered, ", "")
        .replace("if ordered then", "if true then")
    )


def _dual_source():
    return (
        _WEIGHTED_FACTORS.split("define continuation", 1)[0]
        + """
define initial() : Unit !{} =
    return unit

define weight(state : Unit, b : Bool) : Bool * Bool !{} =
    return (false, b)

define advance(state : Unit, b : Bool) : Unit !{} =
    return unit

define finish(state : Unit) : Bool * Bool !{} =
    return (true, false)

define loop(n : Int, state : Unit) : Bool * Bool !{choice} =
    if n <= 0 then
        finish(state)
    else
        let wl <- weight(state, false)
        let wr <- weight(state, true)
        let b <- perform choice.pick(wl, wr)
        let next_state <- advance(state, b)
        loop(n - 1, next_state)

define chain() : Bool * Bool !{} =
    handle choice with sum_weights in
        let state <- initial()
        loop(1, state)
"""
    )


def _plan(source, zero, one):
    plan = Compiler(parse(source), module_name="ranked-elimination-stage").effect_plan(
        "chain"
    )
    names = {owner.name: owner.id for owner in plan.bundle.module.computations}
    return plan, FiniteAlgebra(names["add"], names["multiply"], zero, one), names


def _multiply(first, second):
    return tuple(
        bool(sum(first[2 * i + k] * second[2 * k + j] for k in (0, 1)) % 2)
        for i in (0, 1)
        for j in (0, 1)
    )


def test_ranked_effect_stage_binds_native_addresses_actual_algebra_and_work():
    source = _matrix_source()
    zero, one = (False,) * 4, (True, False, False, True)
    plan, algebra, names = _plan(source, zero, one)
    report = plan.check_ranked_weighted_elimination(
        algebra, max_checks=17_504, max_weighted_state_cells=7
    )
    module = plan.bundle.module
    assert report.stage == "ranked-weighted-state-tabulation"
    assert report.addresses == plan.check_ranked_weighted_addresses(algebra)
    assert report.addresses.source_digest == sha256(dumps(module).encode()).hexdigest()
    assert report.addresses.computation == plan.computation == names["chain"]
    assert report.addresses.callee == names["loop"]
    assert (report.addresses.rank, len(report.addresses.resume_sites)) == (2, 2)
    assert report.formal_dual is None
    assert report == check_ranked_weighted_elimination(
        module,
        plan.computation,
        algebra,
        max_checks=17_504,
        max_weighted_state_cells=7,
    )

    # Only the word with two true responses reaches the nonzero terminal.
    # Its weights are E12 followed by E21, with no other accepted terms.
    e12, e21 = (False, True, False, False), (False, False, True, False)
    wanted = _multiply(e12, e21)
    assert wanted == (True, False, False, False)
    table = report.tabulation
    assert table.result.factor.cells == (wanted,)
    assert table.result.factor.axes == ()
    assert table.result.proof.algebra == algebra
    assert table.result.proof.carrier == next(
        item.type.result for item in module.computations if item.id == plan.computation
    )
    assert table.result.proof.noncommutative is not None
    assert report.max_checks == table.result.proof.checks == 17_504
    assert report.max_weighted_state_cells == 7
    assert table.weighted_chain_computations == (plan.computation,)
    assert table.discharged_computations == ()
    assert table.source_evaluations == 1 and table.result.largest == 1
    # The three nonterminal states have four helper calls and two factors each.
    # There are also three terminal states and one initializer.
    assert table.weighted_chain_state_cells == 6
    assert table.weighted_chain_helper_calls == 16
    assert table.weighted_chain_work == FiniteEliminationWork(3, 6)
    assert table.result.work == FiniteEliminationWork(1, 1)
    assert table.result.steps == ()

    native = run_named(module, "chain")
    requests = [
        event.detail["address"]
        for event in native.trace
        if event.event == "operation.requested"
    ]
    assert native.value == wanted
    assert [(key[0], key[2]) for key in requests] == [
        (str(report.addresses.request_site), path) for path in ((), (0,), (1,))
    ]
    assert sum(e.event == "resumption.invoked" for e in native.trace) == 6

    # Address evidence by itself does not test a declared unit.
    false_unit = replace(algebra, one=zero)
    assert plan.check_ranked_weighted_addresses(false_unit) == report.addresses
    with pytest.raises(FiniteAlgebraLawError, match="identity"):
        plan.check_ranked_weighted_elimination(false_unit)

    reversed_source = source.replace("multiply(w0, v0)", "multiply(v0, w0)").replace(
        "multiply(w1, v1)", "multiply(v1, w1)"
    )
    mutant, mutated_algebra, _ = _plan(reversed_source, zero, one)
    reversed_value = _multiply(e21, e12)
    assert wanted != reversed_value == (False, False, False, True)
    assert run_named(mutant.bundle.module, "chain").value == reversed_value
    with pytest.raises(FiniteLawUnsupported, match="nominal algebra operations"):
        mutant.check_ranked_weighted_elimination(mutated_algebra)


def test_ranked_effect_check_refuses_real_draws_and_preflights_state_bound(monkeypatch):
    source = _matrix_source()
    zero, one = (False,) * 4, (True, False, False, True)
    clean, algebra, _ = _plan(source, zero, one)
    sampled = source.replace(
        "let next_state <- advance", "let next_state <- observed_update"
    )
    authored_capture = """\
handler capture for Random : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    sample[a : Type](location : Site[a], spec : Sampleable[a]) resumes 0 =>
        return true
"""
    checked_draw = """\
handler capture for Random : Bool -> Bool [coverage=total, implementation=foreign]
    sample resumes 1
"""
    draw_declarations = _DRAW_FACTORS.split("define raw_factor", 1)[0]
    assert authored_capture in draw_declarations
    sampled += (
        draw_declarations.replace(authored_capture, checked_draw)
        + """
define draw_observed() : Bool !{} =
    handle random with capture in
        toss()

define observed_update(state : (Bool * Bool), b : Bool) : (Bool * Bool) !{} =
    let seen <- draw_observed()
    if seen then
        advance(state, b)
    else
        return state
"""
    )
    with_draw, draw_algebra, _ = _plan(sampled, zero, one)
    runtime = RuntimeConfiguration(
        selections=(
            RuntimeSelection(
                provider="core", options={"handlers": {"capture": {"kind": "draw"}}}
            ),
        )
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(67)
        observed = run_named(with_draw.bundle.module, "chain", runtime=runtime)
    original_draws = tuple(
        e.detail["address"]
        for e in observed.trace
        if e.event == "operation.requested"
        and e.detail["operation"] == str(RANDOM_SAMPLE)
    )
    assert len(original_draws) == len(set(original_draws)) == 6

    def fail(*args):
        pytest.fail(
            "source and operator evaluation must follow refusal and bound checks"
        )

    monkeypatch.setattr(finite_elimination, "_evaluate_finite", fail)
    with pytest.raises(FiniteLawUnsupported, match="draw_observed.*effect or handler"):
        with_draw.check_ranked_weighted_elimination(draw_algebra)
    with pytest.raises(FiniteLawLimit, match="bound of 7 state cells, exceeding 6"):
        clean.check_ranked_weighted_elimination(algebra, max_weighted_state_cells=6)


def test_formal_dual_lane_requires_the_actual_square_zero_law():
    source = _dual_source()
    zero, one = (False, False), (True, False)
    plan, lifted, names = _plan(source, zero, one)
    base = FiniteAlgebra(names["xor_bit"], names["both"], False, True)
    expected = (False, True)  # The two words contribute 0 and epsilon.
    native = run_named(plan.bundle.module, "chain")
    assert native.value == expected
    assert plan.check_jvp((), ()).status == "unresolved"
    ordinary = plan.check_ranked_weighted_elimination(lifted)
    assert ordinary.formal_dual is None
    assert ordinary.tabulation.result.factor.cells == (expected,)

    report = plan.check_ranked_weighted_elimination(
        lifted,
        formal_base=base,
        max_formal_checks=438,
    )
    dual = report.formal_dual
    assert report.tabulation == ordinary.tabulation
    assert dual is not None and (dual.primal, dual.tangent) == expected
    assert dual.base.algebra == base
    assert dual.checks == 438 == 60 + 344 + 2 * 4 * 4 + 2
    with pytest.raises(
        FiniteLawLimit, match="finite algebra needs 60 checks, exceeding 59"
    ):
        plan.check_ranked_weighted_elimination(
            lifted, formal_base=base, max_formal_checks=437
        )

    # The exact zero-primal weight has a live tangent, which must contribute.
    removed, removed_algebra, _ = _plan(
        source.replace("return (false, b)", "return (false, false)"), zero, one
    )
    assert run_named(removed.bundle.module, "chain").value == zero
    omitted = removed.check_ranked_weighted_elimination(
        removed_algebra, formal_base=base
    )
    assert (omitted.formal_dual.primal, omitted.formal_dual.tangent) == zero
    assert (
        omitted.tabulation.weighted_chain_work == report.tabulation.weighted_chain_work
    )

    # This is a lawful different algebra on the exact same carrier and units.
    # It happens to have the same tested output, but epsilon squared is epsilon.
    changed = source.replace(
        "    let d <- xor_bit(left, right)\n    return (v, d)",
        "    let linear <- xor_bit(left, right)\n"
        "    let square <- both(a[1], b[1])\n"
        "    let d <- xor_bit(linear, square)\n    return (v, d)",
    )
    idempotent, altered, _ = _plan(changed, zero, one)
    assert idempotent.check_ranked_weighted_elimination(
        altered
    ).tabulation.result.factor.cells == (expected,)
    with pytest.raises(
        FiniteAlgebraLawError, match="formal dual multiplication"
    ) as refuted:
        idempotent.check_ranked_weighted_elimination(altered, formal_base=base)
    witness = refuted.value.counterexample
    assert witness.arguments == (expected, expected)
    assert (witness.left, witness.right) == (expected, zero)


def test_formal_base_requires_the_nominal_coefficient_type():
    source = (
        _dual_source()
        + """
define add_other(a : Bool * Unit, b : Bool * Unit) : Bool * Unit !{} =
    let bit <- xor_bit(a[0], b[0])
    return (bit, unit)

define multiply_other(a : Bool * Unit, b : Bool * Unit) : Bool * Unit !{} =
    let bit <- both(a[0], b[0])
    return (bit, unit)
"""
    )
    plan, lifted, names = _plan(source, (False, False), (True, False))
    same_size = FiniteAlgebra(
        names["add_other"], names["multiply_other"], (False, None), (True, None)
    )
    with pytest.raises(FiniteLawUnsupported, match="exact doubled base carrier"):
        plan.check_ranked_weighted_elimination(lifted, formal_base=same_size)
