"""Check paired base change on actual finite scalar and answer maps."""

from dataclasses import replace
from itertools import product

import pytest

from quivers.qiec import (
    FiniteAlgebra,
    FiniteAlgebraLawError,
    FiniteAnswerEliminationResult,
    FiniteAnswerModule,
    FiniteFactor,
    FiniteLawLimit,
    FiniteLawUnsupported,
    dumps,
    eliminate_finite_answer_module,
    loads,
)
from quivers.qiec import finite_answer_module as answer_modules
from quivers.qiec.finite_answer_module import (
    FiniteAnswerBaseChange,
    FiniteAnswerBaseChangeResult,
)
from tests.qiec.test_finite_answer_elimination import (
    _MATRIX_SOURCE,
    _compiled,
    _enumerate_matrix_answers,
    _matrix_problem,
)

_BITS = (False, True)
_SOURCE = """\
define add_bit(a : Bool, b : Bool) : Bool !{} =
    if a then
        if b then
            return false
        else
            return true
    else
        return b

define and_bit(a : Bool, b : Bool) : Bool !{} =
    if a then
        return b
    else
        return false

define source_sum(a : (Bool * Bool), b : (Bool * Bool)) : (Bool * Bool) !{} =
    let x <- add_bit(a[0], b[0])
    let y <- add_bit(a[1], b[1])
    return (x, y)

define source_product(a : (Bool * Bool), b : (Bool * Bool)) : (Bool * Bool) !{} =
    let x <- and_bit(a[0], b[0])
    let y <- and_bit(a[1], b[1])
    return (x, y)

define plus_source(a : (Bool * Bool * Bool), b : (Bool * Bool * Bool)) : (Bool * Bool * Bool) !{} =
    let x <- add_bit(a[0], b[0])
    let y <- add_bit(a[1], b[1])
    let z <- add_bit(a[2], b[2])
    return (x, y, z)

define action_source(w : (Bool * Bool), a : (Bool * Bool * Bool)) : (Bool * Bool * Bool) !{} =
    let x <- and_bit(w[0], a[0])
    let y <- and_bit(w[1], a[1])
    let z <- and_bit(w[1], a[2])
    return (x, y, z)

define plus_target(a : (Bool * Bool), b : (Bool * Bool)) : (Bool * Bool) !{} =
    let x <- add_bit(a[0], b[0])
    let y <- add_bit(a[1], b[1])
    return (x, y)

define action_target(w : Bool, a : (Bool * Bool)) : (Bool * Bool) !{} =
    let x <- and_bit(w, a[0])
    let y <- and_bit(w, a[1])
    return (x, y)

define scalar_map(w : (Bool * Bool)) : Bool !{} =
    return w[0]

define answer_map(a : (Bool * Bool * Bool)) : (Bool * Bool) !{} =
    return (a[0], a[0])

define scalar_bad_zero(w : (Bool * Bool)) : Bool !{} =
    return true

define scalar_bad_one(w : (Bool * Bool)) : Bool !{} =
    return false

define scalar_bad_add(w : (Bool * Bool)) : Bool !{} =
    if w[0] then
        return true
    else
        return w[1]

define answer_bad_zero(a : (Bool * Bool * Bool)) : (Bool * Bool) !{} =
    return (true, false)

define answer_bad_add(a : (Bool * Bool * Bool)) : (Bool * Bool) !{} =
    let both <- and_bit(a[0], a[1])
    return (both, both)

define answer_bad_action(a : (Bool * Bool * Bool)) : (Bool * Bool) !{} =
    return (a[1], a[1])
"""
_COMBINED_CHECKS = 1_953


@pytest.fixture(scope="module")
def fixtures():
    module, names = _compiled(_SOURCE)
    source = FiniteAnswerModule(
        FiniteAlgebra(
            names["source_sum"], names["source_product"], (False, False), (True, True)
        ),
        names["plus_source"],
        (False, False, False),
        names["action_source"],
    )
    target = FiniteAnswerModule(
        FiniteAlgebra(names["add_bit"], names["and_bit"], False, True),
        names["plus_target"],
        (False, False),
        names["action_target"],
    )
    return (
        module,
        names,
        source,
        FiniteAnswerBaseChange(target, names["scalar_map"], names["answer_map"]),
    )


def _problem():
    weights = (
        FiniteFactor(
            ("p", "x"), tuple((p ^ x, p or x) for p, x in product(_BITS, repeat=2))
        ),
        FiniteFactor(
            ("x", "z"), tuple((x == z, x ^ z) for x, z in product(_BITS, repeat=2))
        ),
        FiniteFactor(
            ("z", "p"), tuple((not (z and p), z) for z, p in product(_BITS, repeat=2))
        ),
    )
    answer = FiniteFactor(
        ("z", "q"), tuple((z ^ q, q, z) for z, q in product(_BITS, repeat=2))
    )
    return weights, answer, ("q", "p"), dict.fromkeys(("p", "q", "x", "z"), 2)


def _dense_reference():
    # Sum each component of every complete assignment without a bucket or
    # any computed map or operator from the checked module.
    returned = []
    for q, p in product(_BITS, repeat=2):
        a = [False, False, False]
        for x, z in product(_BITS, repeat=2):
            w0 = (p ^ x) and (x == z) and not (z and p)
            w1 = (p or x) and (x ^ z) and z
            a[0] ^= w0 and (z ^ q)
            a[1] ^= w1 and q
            a[2] ^= w1 and z
        returned.append(tuple(a))
    return tuple(returned)


def test_base_change_uses_target_operations_inside_each_bucket(fixtures, monkeypatch):
    module, _, source, change = fixtures
    weights, answer, output, extents = _problem()
    old_wire = dumps(module)
    baseline = eliminate_finite_answer_module(
        module, source, weights, answer, output, extents
    )
    assert type(baseline) is FiniteAnswerEliminationResult
    assert baseline.factor == FiniteFactor(output, _dense_reference())

    scalar_buckets = []
    mixed_buckets = []
    contract_scalar = answer_modules._contract
    contract_answer = answer_modules._contract_answer

    def inspect_scalar(scalar, *args):
        scalar_buckets.append(scalar.proof.algebra)
        return contract_scalar(scalar, *args)

    def inspect_answer(scalar, tables, *args):
        mixed_buckets.append((scalar.proof.algebra, tables.answer_values))
        return contract_answer(scalar, tables, *args)

    monkeypatch.setattr(answer_modules, "_contract", inspect_scalar)
    monkeypatch.setattr(answer_modules, "_contract_answer", inspect_answer)
    result = eliminate_finite_answer_module(
        module,
        source,
        weights,
        answer,
        output,
        extents,
        base_change=change,
        max_checks=_COMBINED_CHECKS,
    )
    assert isinstance(result, FiniteAnswerBaseChangeResult)
    assert result.factor == FiniteFactor(
        output, tuple((a[0], a[0]) for a in _dense_reference())
    )
    assert result.factor.cells == (
        (True, True),
        (False, False),
        (False, False),
        (True, True),
    )
    assert result.steps == baseline.steps and result.largest == baseline.largest
    assert result.scalar_work == baseline.scalar_work
    assert result.answer_additions == baseline.answer_additions
    assert result.actions == baseline.actions
    assert scalar_buckets and set(scalar_buckets) == {change.target.scalar}
    assert mixed_buckets and all(
        scalar == change.target.scalar and answers == tuple(product(_BITS, repeat=2))
        for scalar, answers in mixed_buckets
    )
    proof = result.base_change
    assert proof.source == baseline.proof and proof.target == result.proof
    assert proof.source.answer_type != proof.target.answer_type
    assert proof.scalar.source == proof.source.scalar
    assert proof.scalar.target == proof.target.scalar
    assert proof.scalar.source.carrier != proof.scalar.target.carrier
    assert (proof.scalar.mapping, proof.answer_mapping) == (
        change.scalar_mapping,
        change.answer_mapping,
    )
    assert (proof.source.checks, proof.target.checks) == (1_564, 246)
    assert (proof.scalar.checks, proof.checks) == (442, _COMBINED_CHECKS)
    assert dumps(module) == dumps(loads(old_wire)) == old_wire


@pytest.mark.parametrize(
    ("map_field", "name", "law", "arguments", "left", "right"),
    (
        (
            "scalar_mapping",
            "scalar_bad_zero",
            "base change preserves zero",
            (),
            True,
            False,
        ),
        (
            "scalar_mapping",
            "scalar_bad_one",
            "base change preserves one",
            (),
            False,
            True,
        ),
        (
            "scalar_mapping",
            "scalar_bad_add",
            "base change preserves addition",
            ((False, True), (True, False)),
            True,
            False,
        ),
        (
            "answer_mapping",
            "answer_bad_zero",
            "answer base change preserves zero",
            (),
            (True, False),
            (False, False),
        ),
        (
            "answer_mapping",
            "answer_bad_add",
            "answer base change preserves addition",
            ((False, True, False), (True, False, False)),
            (True, True),
            (False, False),
        ),
        (
            "answer_mapping",
            "answer_bad_action",
            "answer base change preserves left scalar action",
            ((False, True), (False, True, False)),
            (True, True),
            (False, False),
        ),
    ),
)
def test_checked_map_law_mutants_have_exact_witnesses(
    fixtures, map_field, name, law, arguments, left, right
):
    module, names, source, change = fixtures
    with pytest.raises(FiniteAlgebraLawError) as outcome:
        eliminate_finite_answer_module(
            module,
            source,
            *_problem(),
            base_change=replace(change, **{map_field: names[name]}),
            max_checks=_COMBINED_CHECKS,
        )
    assert outcome.value.law == law
    witness = outcome.value.counterexample
    assert (witness.arguments, witness.left, witness.right) == (arguments, left, right)


def test_combined_limit_preflights_before_evaluating_either_module(
    fixtures, monkeypatch
):
    module, _, source, change = fixtures

    def unexpected(*_args, **_kwargs):
        pytest.fail("operator or map evaluated before the combined proof bound")

    monkeypatch.setattr(answer_modules, "_answer_tables", unexpected)
    monkeypatch.setattr(answer_modules, "_prove_base_change", unexpected)
    monkeypatch.setattr(answer_modules, "_evaluate_finite", unexpected)
    with pytest.raises(FiniteLawLimit, match="proof needs 1953 checks, exceeding 1952"):
        eliminate_finite_answer_module(
            module,
            source,
            *_problem(),
            base_change=change,
            max_checks=_COMBINED_CHECKS - 1,
        )


def test_input_carriers_and_nominal_answer_signature_are_checked(fixtures):
    module, names, source, change = fixtures
    with pytest.raises(FiniteLawUnsupported, match="closed unary answer mapping"):
        eliminate_finite_answer_module(
            module,
            source,
            *_problem(),
            base_change=replace(change, answer_mapping=names["scalar_map"]),
        )
    weights, answer, output, extents = _problem()
    with pytest.raises(FiniteLawUnsupported, match="outside its finite type"):
        eliminate_finite_answer_module(
            module,
            source,
            weights,
            replace(answer, cells=((False, False),) * 4),
            output,
            extents,
            base_change=change,
        )


@pytest.mark.parametrize("case", ("scalar_empty", "answer_empty", "retain_empty"))
def test_zero_extent_uses_the_target_zero_or_empty_output(fixtures, case):
    module, _, source, change = fixtures
    if case == "scalar_empty":
        weights = (FiniteFactor(("empty",), ()),)
        answer = FiniteFactor(("q",), ((True, False, True), (False, True, False)))
        output = ("q",)
    else:
        weights = ()
        answer = FiniteFactor(("empty", "q"), ())
        output = ("q",) if case == "answer_empty" else ("empty", "q")
    result = eliminate_finite_answer_module(
        module,
        source,
        weights,
        answer,
        output,
        {"empty": 0, "q": 2},
        base_change=change,
    )
    if case == "retain_empty":
        assert result.factor == FiniteFactor(output, ())
        assert result.actions == result.answer_additions == 0
    else:
        assert result.factor == FiniteFactor(output, ((False, False),) * 2)
        assert result.actions == result.answer_additions == 2


_MATRIX_MAPS = """
define conjugate(a : (Bool * Bool * Bool * Bool)) : (Bool * Bool * Bool * Bool) !{} =
    return (a[3], a[2], a[1], a[0])

define swap(a : (Bool * Bool)) : (Bool * Bool) !{} =
    return (a[1], a[0])

define transpose(a : (Bool * Bool * Bool * Bool)) : (Bool * Bool * Bool * Bool) !{} =
    return (a[0], a[2], a[1], a[3])
"""


def test_ordered_base_change_uses_left_products_and_preserves_scalar_slots():
    problem = _matrix_problem(_MATRIX_SOURCE + _MATRIX_MAPS)
    module, columns, weights, answers, output, extents = problem
    names = {item.name: item.id for item in module.computations}
    change = FiniteAnswerBaseChange(columns, names["conjugate"], names["swap"])
    result = eliminate_finite_answer_module(
        *problem, base_change=change, permute=False, max_checks=40_615
    )
    mapped = (
        module,
        columns,
        tuple(
            replace(factor, cells=tuple(tuple(reversed(m)) for m in factor.cells))
            for factor in weights
        ),
        replace(answers, cells=tuple(tuple(reversed(v)) for v in answers.cells)),
        output,
        extents,
    )
    assert result.factor == _enumerate_matrix_answers(mapped)
    assert result.factor.cells == ((False, True), (False, False))
    assert result.factor != _enumerate_matrix_answers(mapped, swap=True)
    assert result.steps[0].positions == (1, 2, 3)
    assert result.base_change.checks == 40_615
    assert result.proof.scalar.noncommutative is not None

    with pytest.raises(
        FiniteAlgebraLawError, match="base change preserves multiplication"
    ) as outcome:
        eliminate_finite_answer_module(
            *problem,
            base_change=replace(change, scalar_mapping=names["transpose"]),
            permute=False,
        )
    assert outcome.value.counterexample.left != outcome.value.counterexample.right


_UNIT_MAPS = """
define only_pair(a : Unit, b : Unit) : Unit !{} =
    return unit

define scalar_to_unit(a : (Bool * Bool * Bool * Bool)) : Unit !{} =
    return unit

define column_to_unit(a : (Bool * Bool)) : Unit !{} =
    return unit
"""


def test_commutative_target_allows_permutation_from_a_noncommutative_source():
    problem = _matrix_problem(_MATRIX_SOURCE + _UNIT_MAPS)
    module, *_ = problem
    names = {item.name: item.id for item in module.computations}
    unit = names["only_pair"]
    target = FiniteAnswerModule(FiniteAlgebra(unit, unit, None, None), unit, None, unit)
    change = FiniteAnswerBaseChange(
        target, names["scalar_to_unit"], names["column_to_unit"]
    )
    result = eliminate_finite_answer_module(
        *problem, base_change=change, max_checks=20_641
    )
    assert result.factor == FiniteFactor(("y",), (None, None))
    assert result.base_change.source.scalar.noncommutative is not None
    assert result.base_change.target.scalar.noncommutative is None
    assert result.steps[0].positions == (1, 3)
    assert result.base_change.checks == 20_641
