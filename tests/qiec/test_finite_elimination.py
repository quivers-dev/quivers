"""Exact finite elimination against a dense calculation in written order."""

from itertools import product
from typing import cast

import pytest

from quivers.dsl import Compiler, parse
from quivers.qiec import (
    EMPTY_ROW,
    FiniteBaseChange,
    FiniteEliminationWork,
    FiniteSourceFactor,
    Perform,
    QiecModule,
    dumps,
    eliminate_finite_source,
    loads,
    run_named,
    validate_module,
)
from quivers.qiec import finite_elimination as elimination
from quivers.qiec.builtins import RANDOM_SAMPLE
from quivers.qiec.discharge import discharge_module
from quivers.qiec.finite_elimination import (
    FiniteAlgebra,
    FiniteAlgebraLawError,
    FiniteFactor,
    check_finite_algebra,
    eliminate_finite,
)
from quivers.qiec.laws import FiniteLawLimit, FiniteLawUnsupported, FiniteValue

_BOOLEAN_SOURCE = """
define add(a : Bool, b : Bool) : Bool !{} =
    if a then
        return true
    else
        return b

define multiply(a : Bool, b : Bool) : Bool !{} =
    if a then
        return b
    else
        return false
"""


def _compiled(source: str, name: str) -> QiecModule:
    compiler = Compiler(parse(source), module_name=name)
    module = compiler.qiec_module
    assert module is not None
    return module


def _algebra(module, zero, one, *, addition="add", multiplication="multiply"):
    ids = {item.name: item.id for item in module.computations}
    return FiniteAlgebra(ids[addition], ids[multiplication], zero, one)


@pytest.fixture(scope="module")
def boolean():
    module = _compiled(_BOOLEAN_SOURCE, "finite-boolean")
    return module, _algebra(module, False, True)


def _dense(factors, output, extents, add, multiply, zero, one):
    """Enumerate every complete assignment and fold all written factors."""
    scopes = tuple(factor.axes for factor in factors)
    tables = tuple(
        dict(
            zip(
                product(*(range(extents[axis]) for axis in axes)),
                factor.cells,
                strict=True,
            )
        )
        for axes, factor in zip(scopes, factors, strict=True)
    )
    variables = tuple(extents)
    totals = dict.fromkeys(product(*(range(extents[axis]) for axis in output)), zero)
    for point in product(*(range(extents[axis]) for axis in variables)):
        assignment = dict(zip(variables, point, strict=True))
        key = tuple(assignment[axis] for axis in output)
        value = one
        for axes, factor in zip(scopes, tables, strict=True):
            value = multiply(value, factor[tuple(assignment[axis] for axis in axes)])
        totals[key] = add(totals[key], value)
    return tuple(totals.values())


def test_commutative_plan_can_join_a_noncontiguous_bucket(boolean):
    module, algebra = boolean
    factors = (
        FiniteFactor(("x",), (True, False)),
        FiniteFactor(("y",), (False, True)),
        FiniteFactor(("x",), (True, True)),
    )
    extents = {"x": 2, "y": 2}
    result = eliminate_finite(module, algebra, factors, ("y",), extents)
    assert result.proof.noncommutative is None
    assert result.proof.values == 2 and result.proof.checks == 60
    assert result.steps[0].positions == (0, 2)
    assert result.steps[0].bag == ("x",)
    assert result.largest == 2
    assert (
        result.factor.cells
        == _dense(
            factors,
            ("y",),
            extents,
            lambda a, b: a or b,
            lambda a, b: a and b,
            False,
            True,
        )
        == (False, True)
    )


@pytest.mark.parametrize("length", (2, 3, 5, 9))
def test_commutative_chain_matches_complete_dense_assignment_table(boolean, length):
    module, algebra = boolean
    variables = tuple(f"variable_{index}" for index in range(length + 1))
    factors = tuple(
        FiniteFactor(
            (variables[index + 1], variables[index]),
            tuple(
                (a == b) if index % 3 else (a != b)
                for a, b in product(range(2), repeat=2)
            ),
        )
        for index in range(length)
    )
    output = variables[-1], variables[0]
    extents = dict.fromkeys(variables, 2)
    result = eliminate_finite(module, algebra, factors, output, extents)
    assert result.factor.axes == output
    assert result.factor.cells == _dense(
        factors,
        output,
        extents,
        lambda a, b: a or b,
        lambda a, b: a and b,
        False,
        True,
    )
    assert result.largest <= 8
    assert len(result.steps) == length - 1
    _assert_counted_work(result, len(factors), 4)


def _assert_counted_work(result, input_factors, output_cells):
    steps = result.steps
    final_factors = input_factors - sum(len(step.positions) - 1 for step in steps)
    assert result.work == FiniteEliminationWork(
        sum(step.cells for step in steps) + output_cells,
        sum(step.cells * len(step.positions) for step in steps)
        + final_factors * output_cells,
    )


@pytest.mark.parametrize(
    ("height", "width", "max_cells"), ((2, 2, 8), (2, 3, 8), (3, 3, 16))
)
def test_counted_grid_elimination_matches_a_dense_enumeration(
    boolean, height, width, max_cells
):
    module, algebra = boolean
    variables = tuple(tuple(f"r{i}c{j}" for j in range(width)) for i in range(height))
    edges = tuple(
        (variables[i][j], variables[row][col])
        for i, j in product(range(height), range(width))
        for row, col in ((i + 1, j), (i, j + 1))
        if row < height and col < width
    )
    factors = tuple(
        FiniteFactor(
            edge, (True, False, False, True) if index % 3 else (True, True, False, True)
        )
        for index, edge in enumerate(edges)
    )
    # A singleton factor fixes a corner's Boolean value.
    factors += (FiniteFactor((variables[0][0],), (False, True)),)
    output = (variables[-1][-1],)
    extents = {name: 2 for row in variables for name in row}
    result = eliminate_finite(
        module, algebra, factors, output, extents, max_cells=max_cells
    )
    dense = _dense(
        factors, output, extents, lambda a, b: a or b, lambda a, b: a and b, False, True
    )
    assert result.factor == FiniteFactor(output, dense)
    assert result.largest <= max_cells
    _assert_counted_work(result, len(factors), 2)
    dense_products = len(factors) * 2 ** len(extents)
    assert result.work.multiplications < dense_products


_MATRIX = "(Bool * Bool * Bool * Bool)"
_MATRIX_CASES = tuple((a, b) for a in range(2) for b in range(2))
_MATRIX_ADDITION = "\n".join(
    f"    let c{i} <- any_bit(a[{i}], b[{i}])" for i in range(4)
)
_MATRIX_PRODUCT = "\n".join(
    f"    let left{k} <- all_bits(a[{2 * i}], b[{j}])\n"
    f"    let right{k} <- all_bits(a[{2 * i + 1}], b[{2 + j}])\n"
    f"    let c{k} <- any_bit(left{k}, right{k})"
    for k, (i, j) in enumerate(_MATRIX_CASES)
)
_BIT_OPERATIONS = _BOOLEAN_SOURCE.replace("define add(", "define any_bit(").replace(
    "define multiply(", "define all_bits("
)
_MATRIX_SOURCE = (
    _BIT_OPERATIONS
    + f"""
define add(a : {_MATRIX}, b : {_MATRIX}) : {_MATRIX} !{{}} =
{_MATRIX_ADDITION}
    return (c0, c1, c2, c3)

define multiply(a : {_MATRIX}, b : {_MATRIX}) : {_MATRIX} !{{}} =
{_MATRIX_PRODUCT}
    return (c0, c1, c2, c3)
"""
)
_EMPTY = (False, False, False, False)
_IDENTITY = (True, False, False, True)
_E11 = (True, False, False, False)
_E12 = (False, True, False, False)
_E21 = (False, False, True, False)
_E22 = (False, False, False, True)


def _union(left, right):
    return tuple(a or b for a, b in zip(left, right, strict=True))


def _relation_product(left, right):
    left_edges = {
        edge for edge, active in zip(_MATRIX_CASES, left, strict=True) if active
    }
    right_edges = {
        edge for edge, active in zip(_MATRIX_CASES, right, strict=True) if active
    }
    composition = {
        (source, target)
        for source, joint in left_edges
        for other, target in right_edges
        if joint == other
    }
    return tuple(edge in composition for edge in _MATRIX_CASES)


@pytest.fixture(scope="module")
def matrix():
    module = _compiled(_MATRIX_SOURCE, "finite-boolean-matrices")
    return module, _algebra(module, _EMPTY, _IDENTITY)


def test_noncommutative_product_keeps_its_order_with_an_intervening_factor(matrix):
    module, algebra = matrix
    factors = (
        FiniteFactor((), (_E21,)),
        FiniteFactor(("x",), (_E12, _EMPTY)),
        FiniteFactor(("y",), (_E21, _E11)),
        FiniteFactor(("x",), (_E11, _EMPTY)),
        FiniteFactor((), (_E12,)),
    )
    extents = {"y": 2, "x": 2}
    result = eliminate_finite(
        module, algebra, factors, ("y",), extents, max_cells=4, max_checks=17_504
    )
    assert result.proof.checks == 17_504
    witness = result.proof.noncommutative
    assert witness is not None
    left, right = witness.arguments
    assert witness.left == _relation_product(left, right)
    assert witness.right == _relation_product(right, left)
    assert witness.left != witness.right
    assert result.steps[0].positions == (1, 2, 3)
    assert result.largest == 4
    assert (
        result.factor.cells
        == _dense(
            factors,
            ("y",),
            extents,
            _union,
            _relation_product,
            _EMPTY,
            _IDENTITY,
        )
        == (_E22, _EMPTY)
    )
    wrong = factors[:2] + factors[3:4] + factors[2:3] + factors[4:]
    assert _dense(
        wrong, ("y",), extents, _union, _relation_product, _EMPTY, _IDENTITY
    ) == (_EMPTY, _EMPTY)
    with pytest.raises(FiniteLawLimit, match="bag needs 4 cells"):
        eliminate_finite(module, algebra, factors, ("y",), extents, max_cells=3)


def _bits(index):
    return bool(index & 2), bool(index & 1)


def _table(name, rows):
    """Emit an ordered branch table for two binary-pair arguments."""

    def branches(inputs, values, indent):
        if not inputs:
            pair = ", ".join("true" if bit else "false" for bit in _bits(values[0]))
            return f"{indent}return ({pair})"
        midpoint = len(values) // 2
        yes = branches(inputs[1:], values[midpoint:], indent + "    ")
        no = branches(inputs[1:], values[:midpoint], indent + "    ")
        return f"{indent}if {inputs[0]} then\n{yes}\n{indent}else\n{no}"

    carrier = "(Bool * Bool)"
    header = f"define {name}(a : {carrier}, b : {carrier}) : {carrier} !{{}} =\n"
    inputs = ("a[0]", "a[1]", "b[0]", "b[1]")
    return header + branches(inputs, [entry for row in rows for entry in row], "    ")


_DOMAIN = range(4)
_RIGHT_DISTRIBUTIVE = (
    (0, 0, 0, 0),
    (0, 1, 2, 3),
    (0, 2, 2, 3),
    (0, 3, 0, 0),
)
_XOR = tuple(tuple(a ^ b for b in _DOMAIN) for a in _DOMAIN)
_LEFT_BIASED_SUM = tuple(tuple(a if a else b for b in _DOMAIN) for a in _DOMAIN)
_MINIMUM = tuple(tuple(min(a, b) for b in _DOMAIN) for a in _DOMAIN)


@pytest.mark.parametrize("direction", ("left", "right"))
def test_one_sided_distribution_law_cannot_authorize_elimination(direction):
    multiplication = _RIGHT_DISTRIBUTIVE
    if direction == "right":
        multiplication = tuple(zip(*multiplication, strict=True))
    source = _table("add", _XOR) + "\n\n" + _table("multiply", multiplication)
    module = _compiled(source, f"one-sided-{direction}")
    algebra = _algebra(module, _bits(0), _bits(1))
    pairs = {
        "left": [
            (
                a,
                b,
                c,
                multiplication[a][b ^ c],
                multiplication[a][b] ^ multiplication[a][c],
            )
            for a, b, c in product(_DOMAIN, repeat=3)
        ],
        "right": [
            (
                a,
                b,
                c,
                multiplication[a ^ b][c],
                multiplication[a][c] ^ multiplication[b][c],
            )
            for a, b, c in product(_DOMAIN, repeat=3)
        ],
    }
    other = "right" if direction == "left" else "left"
    assert all(lhs == rhs for *_, lhs, rhs in pairs[other])
    a, b, c, lhs, rhs = next(item for item in pairs[direction] if item[-2] != item[-1])
    factors = (FiniteFactor(("x",), (_bits(1), _bits(2))),)
    with pytest.raises(
        FiniteAlgebraLawError, match=f"{direction} distributivity"
    ) as exc:
        eliminate_finite(module, algebra, factors, (), {"x": 2})
    witness = exc.value.counterexample
    assert witness.arguments == tuple(map(_bits, (a, b, c)))
    assert (witness.left, witness.right) == (_bits(lhs), _bits(rhs))


def test_noncommutative_addition_is_refused_with_its_exact_witness():
    source = _table("add", _LEFT_BIASED_SUM) + "\n\n" + _table("multiply", _MINIMUM)
    module = _compiled(source, "finite-ordered-addition")
    algebra = _algebra(module, _bits(0), _bits(3))
    with pytest.raises(FiniteAlgebraLawError, match="additive commutativity") as exc:
        check_finite_algebra(module, algebra)
    witness = exc.value.counterexample
    assert witness.arguments == (_bits(1), _bits(2))
    assert (witness.left, witness.right) == (_bits(1), _bits(2))


def test_proof_budget_is_exact_and_scope_is_rechecked(boolean):
    module, algebra = boolean
    with pytest.raises(FiniteLawLimit, match="needs 60 checks, exceeding 59"):
        check_finite_algebra(module, algebra, max_checks=59)
    with pytest.raises(FiniteLawLimit, match="fuel exhausted"):
        check_finite_algebra(module, algebra, fuel=1)
    proof = check_finite_algebra(module, algebra, max_checks=60)
    restored = loads(dumps(module))
    assert isinstance(restored, QiecModule)
    assert check_finite_algebra(restored, algebra) == proof
    source_add, source_product = module.computations
    changed = module.with_(
        computations=(
            source_add.with_(body=source_product.body),
            source_product,
        )
    )
    with pytest.raises(FiniteAlgebraLawError, match="additive identity"):
        check_finite_algebra(changed, algebra)


def test_empty_sums_and_empty_outputs_do_not_evade_the_cell_bound(boolean):
    module, algebra = boolean
    factors = (
        FiniteFactor(("empty_left", "row"), ()),
        FiniteFactor(("row", "empty_right"), ()),
    )
    extents = {"empty_left": 0, "row": 3, "empty_right": 0}
    with pytest.raises(FiniteLawLimit, match="needs 3 cells"):
        eliminate_finite(module, algebra, factors, (), extents, max_cells=2)
    contracted = eliminate_finite(module, algebra, factors, (), extents, max_cells=3)
    assert contracted.factor == FiniteFactor((), (False,))
    assert contracted.largest == 3
    assert all(step.cells == 0 for step in contracted.steps)
    empty_output = eliminate_finite(
        module,
        algebra,
        (FiniteFactor(("empty", "row"), ()),),
        ("row", "empty"),
        {"empty": 0, "row": 10**30},
        max_cells=1,
    )
    assert empty_output.factor == FiniteFactor(("row", "empty"), ())
    assert empty_output.work == FiniteEliminationWork(0, 0)


def test_factors_and_identities_are_type_checked_without_coercing_booleans(boolean):
    module, algebra = boolean
    with pytest.raises(FiniteLawUnsupported, match="outside its finite type"):
        eliminate_finite(
            module,
            algebra,
            (FiniteFactor(("x",), (cast(FiniteValue, 0),)),),
            (),
            {"x": 1},
        )
    with pytest.raises(ValueError, match="do not match"):
        eliminate_finite(
            module, algebra, (FiniteFactor(("x",), (False,)),), (), {"x": 2}
        )
    with pytest.raises(ValueError, match="repeat an axis"):
        eliminate_finite(
            module, algebra, (FiniteFactor(("x", "x"), (False,)),), (), {"x": 1}
        )
    wrong = FiniteAlgebra(algebra.addition, algebra.multiplication, True, True)
    with pytest.raises(FiniteAlgebraLawError, match="additive identity") as exc:
        check_finite_algebra(module, wrong)
    assert exc.value.counterexample.arguments == (False,)
    assert exc.value.counterexample.left is True


_BASE_CHANGE_SOURCE = (
    _BIT_OPERATIONS
    + """
define pair_add(a : Bool * Bool, b : Bool * Bool) : Bool * Bool !{} =
    let first <- any_bit(a[0], b[0])
    let second <- any_bit(a[1], b[1])
    return (first, second)

define pair_multiply(a : Bool * Bool, b : Bool * Bool) : Bool * Bool !{} =
    let first <- all_bits(a[0], b[0])
    let second <- all_bits(a[1], b[1])
    return (first, second)

define first(a : Bool * Bool) : Bool !{} =
    return a[0]

define either(a : Bool * Bool) : Bool !{} =
    let result <- any_bit(a[0], a[1])
    return result

define both(a : Bool * Bool) : Bool !{} =
    let result <- all_bits(a[0], a[1])
    return result

define always(a : Bool * Bool) : Bool !{} =
    return true

define never(a : Bool * Bool) : Bool !{} =
    return false
"""
)


@pytest.fixture(scope="module")
def base_change():
    module = _compiled(_BASE_CHANGE_SOURCE, "finite-base-change")
    source = _algebra(
        module,
        (False, False),
        (True, True),
        addition="pair_add",
        multiplication="pair_multiply",
    )
    target = _algebra(
        module, False, True, addition="any_bit", multiplication="all_bits"
    )
    return module, source, target, {item.name: item.id for item in module.computations}


def test_proved_base_change_commutes_with_dense_finite_contraction(base_change):
    module, source, target, ids = base_change
    wire = loads(dumps(module))
    assert isinstance(wire, QiecModule)
    factors = (
        FiniteFactor(
            ("z", "x"), ((True, False), (False, True), (True, True), (False, False))
        ),
        FiniteFactor(
            ("x", "y"), ((True, False), (False, False), (False, True), (True, True))
        ),
        FiniteFactor(("y",), ((False, True), (True, False))),
    )
    output, extents = ("z",), {"x": 2, "y": 2, "z": 2}
    base = FiniteBaseChange(target, ids["first"])
    changed = eliminate_finite(
        wire, source, factors, output, extents, base_change=base, max_checks=442
    )
    original = eliminate_finite(wire, source, factors, output, extents)
    direct = _dense(
        factors,
        output,
        extents,
        _union,
        lambda a, b: tuple(x and y for x, y in zip(a, b, strict=True)),
        (False, False),
        (True, True),
    )
    assert original.factor.cells == direct == ((False, True), (False, False))
    pairs = cast(tuple[tuple[bool, bool], ...], direct)
    assert changed.factor == FiniteFactor(output, tuple(pair[0] for pair in pairs))
    proof = changed.base_change
    assert proof is not None
    assert (proof.source, proof.target, proof.mapping, proof.checks) == (
        original.proof,
        changed.proof,
        ids["first"],
        442,
    )
    with pytest.raises(FiniteLawLimit, match="needs 60 checks, exceeding 59"):
        eliminate_finite(
            wire, source, factors, output, extents, base_change=base, max_checks=441
        )
    result = eliminate_finite(
        wire,
        source,
        (FiniteFactor(("empty",), ()),),
        (),
        {"empty": 0},
        base_change=base,
    )
    assert result.factor == FiniteFactor((), (False,))
    with pytest.raises(FiniteLawUnsupported, match="closed unary mapping"):
        eliminate_finite(
            wire,
            source,
            factors,
            output,
            extents,
            base_change=FiniteBaseChange(target, ids["any_bit"]),
        )


@pytest.mark.parametrize(
    ("mapping", "law"),
    (
        ("either", "multiplication"),
        ("both", "addition"),
        ("always", "zero"),
        ("never", "one"),
    ),
)
def test_base_change_refuses_each_independent_law_defect(base_change, mapping, law):
    module, source, target, ids = base_change
    factors = (FiniteFactor(("x",), ((True, False), (False, True))),)
    with pytest.raises(FiniteAlgebraLawError, match=f"preserves {law}") as exc:
        eliminate_finite(
            module,
            source,
            factors,
            (),
            {"x": 2},
            base_change=FiniteBaseChange(target, ids[mapping]),
        )
    witness = exc.value.counterexample
    assert witness.left is not witness.right
    assert len(witness.arguments) == (2 if law in {"addition", "multiplication"} else 0)


_FACTORS = """
define implication(a : Bool, b : Bool) : Bool !{} =
    if a then
        return b
    else
        return true

define imply(a : Bool, b : Bool) : Bool !{} =
    implication(a, b)

define equal(a : Bool, b : Bool) : Bool !{} =
    if a then
        return b
    else
        if b then
            return false
        else
            return true

define constant() : Bool !{} =
    return true

define from_pair(p : (Bool * Unit)) : Bool !{} =
    return p[0]

define asymmetric_pair(p : (Bool * Bool)) : Bool !{} =
    if p[0] then
        if p[1] then
            return false
        else
            return true
    else
        return false
"""


def _source_factors(module, *declarations):
    ids = {owner.name: owner.id for owner in module.computations}
    return tuple(FiniteSourceFactor(axes, ids[name]) for name, axes in declarations)


def _count_factor_evaluations(monkeypatch):
    recorded = []
    run = elimination.run_named

    def observe(*args, **kwargs):
        if args[1] not in ("add", "multiply"):
            recorded.append(args[1:3])
        return run(*args, **kwargs)

    monkeypatch.setattr(elimination, "run_named", observe)
    return recorded


def test_named_factors_agree_with_source_and_an_independent_dense_oracle(monkeypatch):
    module = _compiled(_BOOLEAN_SOURCE + _FACTORS, "finite-source")
    restored = loads(dumps(module))
    assert isinstance(restored, QiecModule) and restored == module
    module = restored
    algebra = _algebra(module, False, True)
    calls = _count_factor_evaluations(monkeypatch)
    source = _source_factors(
        module, ("imply", ("x", "y")), ("equal", ("z", "y")), ("constant", ())
    )
    output = ("z", "x")
    found = eliminate_finite_source(
        module, algebra, source, output, max_cells=8, max_source_cells=9
    )

    truth = (False, True)
    pairs = tuple(product(truth, repeat=2))
    assert calls == [
        *((name, pair) for name in ("imply", "equal") for pair in pairs),
        ("constant", ()),
    ]
    assert found.source_evaluations == len(calls) == 9
    assert found.discharged_computations == ()
    assert found.result.factor.axes == output
    native = tuple(
        any(
            run_named(module, "imply", (x, y)).value
            and run_named(module, "equal", (z, y)).value
            and run_named(module, "constant", ()).value
            for y in truth
        )
        for z, x in pairs
    )
    expected = tuple(any(((not x or y) and (z == y)) for y in truth) for z, x in pairs)
    assert found.result.factor.cells == native == expected == (True, False, True, True)
    assert found.result.work == FiniteEliminationWork(additions=12, multiplications=24)
    assert found.result.largest == 8

    reversed_axes = _source_factors(module, ("imply", ("y", "x")))
    swapped = eliminate_finite_source(
        module, algebra, (*reversed_axes, *source[1:]), output
    )
    assert swapped.result.factor.cells == (True, True, False, True)


def test_product_axis_order_and_exact_repeated_axis_type(monkeypatch):
    module = _compiled(_BOOLEAN_SOURCE + _FACTORS, "finite-source-product")
    algebra = _algebra(module, False, True)
    calls = _count_factor_evaluations(monkeypatch)
    factor = _source_factors(module, ("asymmetric_pair", ("p",)))
    result = eliminate_finite_source(module, algebra, factor, ("p",))
    assert calls == [
        ("asymmetric_pair", ((False, False),)),
        ("asymmetric_pair", ((False, True),)),
        ("asymmetric_pair", ((True, False),)),
        ("asymmetric_pair", ((True, True),)),
    ]
    assert result.result.factor.cells == (False, False, True, False)

    calls.clear()
    source = _source_factors(module, ("imply", ("x", "y")), ("from_pair", ("y",)))
    # Both Bool and Bool * Unit have extent 2. Their ordered values and
    # exact types still differ, so their axis names cannot be identified.
    with pytest.raises(FiniteLawUnsupported, match="axis 'y' has inconsistent types"):
        eliminate_finite_source(module, algebra, source, ("x",))
    assert calls == []


@pytest.mark.parametrize(
    ("output", "limits", "message"),
    [
        (("z", "x"), {"max_source_cells": 8}, "source factors need 9 cells"),
        (("z", "x"), {"max_cells": 7}, "finite bag needs 8 cells"),
        (("z", "x"), {"max_cells": 3}, "finite table needs 4 cells"),
        (("not_an_axis",), {}, "output axes must be distinct input axes"),
    ],
)
def test_source_and_contraction_bounds_check_before_observing_factors(
    output, limits, message, monkeypatch
):
    module = _compiled(_BOOLEAN_SOURCE + _FACTORS, "finite-source-bounds")
    algebra = _algebra(module, False, True)
    calls = _count_factor_evaluations(monkeypatch)
    source = _source_factors(
        module, ("imply", ("x", "y")), ("equal", ("z", "y")), ("constant", ())
    )
    error = FiniteLawLimit if limits else ValueError
    with pytest.raises(error, match=message):
        eliminate_finite_source(module, algebra, source, output, **limits)
    assert calls == []


_DRAW_FACTORS = """
instance random : Random

handler capture for Random : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    sample[a : Type](location : Site[a], spec : Sampleable[a]) resumes 0 =>
        return true

define toss() : Bool !{random} =
    perform random.sample[Bool](site("table-draw"), Bernoulli(probs=0.5))

define raw_factor(x : Bool) : Bool !{random} =
    if x then
        return false
    else
        toss()

define hidden_factor(x : Bool) : Bool !{} =
    handle random with capture in
        raw_factor(x)

define closed_factor(x : Bool) : Bool !{} =
    hidden_factor(x)
"""


@pytest.mark.parametrize(
    ("root", "message"),
    [
        ("raw_factor", "raw_factor.*effects"),
        ("closed_factor", "hidden_factor.*handler"),
    ],
)
def test_draw_through_a_call_or_masked_row_is_refused_before_any_evaluation(
    root, message, monkeypatch
):
    module = _compiled(_BOOLEAN_SOURCE + _DRAW_FACTORS, "finite-source-draw")
    validate_module(module)
    owners = {owner.name: owner for owner in module.computations}
    assert owners["closed_factor"].type.effects == EMPTY_ROW
    assert owners["toss"].type.effects != EMPTY_ROW
    native = run_named(module, "closed_factor", (False,))
    assert bool(native.value)
    assert tuple(
        event.detail["operation"]
        for event in native.trace
        if event.event == "operation.requested"
    ) == (str(RANDOM_SAMPLE),)
    algebra = _algebra(module, False, True)
    factor = _source_factors(module, (root, ("x",)))

    def unexpected_evaluation(*_args, **_kwargs):
        pytest.fail("neither factor cells nor algebra operators may run")

    monkeypatch.setattr(elimination, "run_named", unexpected_evaluation)
    with pytest.raises(FiniteLawUnsupported, match=message):
        eliminate_finite_source(module, algebra, factor, ("x",))
    with pytest.raises(
        FiniteLawUnsupported,
        match=(
            "raw_factor.*empty effect row"
            if root == "raw_factor"
            else "capture.*Random"
        ),
    ):
        eliminate_finite_source(
            module, algebra, factor, ("x",), discharge_linear_handlers=True
        )


_NONLINEAR_OBSERVER = """
effect Observe
    nand : Bool * Bool -> Bool

instance observer : Observe

handler nonlinear for Observe : Bool -> Bool [coverage=total, forwards=none, implementation=authored]
    nand(x : Bool, y : Bool) resumes 0 =>
        if x then
            if y then
                return false
            else
                return true
        else
            return true

define detect(x : Bool, y : Bool) : Bool !{} =
    handle observer with nonlinear in
        perform observer.nand(x, y)

define original(w : Bool, x : Bool, y : Bool) : Bool !{} =
    let value <- detect(x, y)
    multiply(w, value)

define weight_moved(w : Bool, x : Bool, y : Bool) : Bool !{} =
    let wx <- multiply(w, x)
    let wy <- multiply(w, y)
    detect(wx, wy)
"""


def test_closed_row_does_not_license_moving_weight_through_a_handler(monkeypatch):
    module = _compiled(
        _BOOLEAN_SOURCE + _NONLINEAR_OBSERVER, "nonlinear-handler-barrier"
    )
    owners = {owner.name: owner for owner in module.computations}
    names = ("original", "weight_moved")
    assert all(owners[name].type.effects == EMPTY_ROW for name in (*names, "detect"))
    operation = next(item for item in module.effects if item.ref.name == "Observe")
    operation_id = str(operation.operations[0].id)

    truth = (False, True)
    tables = ({}, {})
    for w, x, y in product(truth, repeat=3):
        point = (w, x, y)
        expected = (w and not (x and y), not ((w and x) and (w and y)))
        for name, table, value in zip(names, tables, expected, strict=True):
            run = run_named(module, name, point)
            assert bool(run.value) is value
            table[point] = value
            assert tuple(
                event.detail["operation"]
                for event in run.trace
                if event.event == "operation.requested"
            ) == (operation_id,)
    original, moved = tables
    assert {point for point in original if original[point] != moved[point]} == {
        (False, x, y) for x, y in product(truth, repeat=2)
    }

    algebra = _algebra(module, False, True)
    factors = _source_factors(module, *((name, ("w", "x", "y")) for name in names))

    def unexpected_evaluation(*_args, **_kwargs):
        pytest.fail("neither factor cells nor algebra operators may run")

    with monkeypatch.context() as guarded:
        guarded.setattr(elimination, "run_named", unexpected_evaluation)
        for factor in factors:
            with pytest.raises(
                FiniteLawUnsupported,
                match="source factor reaches `detect` with an effect or handler",
            ):
                eliminate_finite_source(module, algebra, (factor,), ("x", "y"))
            with pytest.raises(
                FiniteLawUnsupported, match="nonlinear.*requires linear tail"
            ):
                eliminate_finite_source(
                    module,
                    algebra,
                    (factor,),
                    ("x", "y"),
                    discharge_linear_handlers=True,
                )

    discharged = discharge_module(module)
    assert discharged.obstacles == ()
    assert [(item.computation, item.method) for item in discharged.rewrites] == [
        (owners["detect"].id, "handler-discharge")
    ]
    contractions = []
    for factor, table in zip(factors, tables, strict=True):
        result = eliminate_finite_source(
            discharged.module, algebra, (factor,), ("x", "y")
        )
        assert result.source_evaluations == 8
        expected = tuple(
            any(table[w, x, y] for w in truth) for x, y in product(truth, repeat=2)
        )
        assert result.result.factor.axes == ("x", "y")
        assert result.result.factor.cells == expected
        contractions.append(result.result.factor.cells)
    assert contractions == [(True, True, True, False), (True, True, True, True)]


_FACTOR_DUAL_ALGEBRA = """
define either(a : Bool, b : Bool) : Bool !{} =
    if a then
        return true
    else
        return b

define both(a : Bool, b : Bool) : Bool !{} =
    if a then
        return b
    else
        return false

define xor_bit(a : Bool, b : Bool) : Bool !{} =
    if a then
        if b then
            return false
        else
            return true
    else
        return b

define add(a : Bool * Bool, b : Bool * Bool) : Bool * Bool !{} =
    let v <- xor_bit(a[0], b[0])
    let d <- xor_bit(a[1], b[1])
    return (v, d)

define multiply(a : Bool * Bool, b : Bool * Bool) : Bool * Bool !{} =
    let v <- both(a[0], b[0])
    let left <- both(a[1], b[0])
    let right <- both(a[0], b[1])
    let d <- xor_bit(left, right)
    return (v, d)
"""

_LINEAR_FACTORS = (
    _FACTOR_DUAL_ALGEBRA
    + """
effect Carry
    advance : Bool * Bool -> (Bool * Bool)

instance cell : Carry

handler thread for Carry : (Bool * Bool) -> (Bool * Bool) with (previous : Bool * Bool) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    advance(v : Bool, d : Bool) resumes 1 =>
        let result <- add((v, d), previous)
        resume(result) with ((v, false))

handler stale for Carry : (Bool * Bool) -> (Bool * Bool) with (previous : Bool * Bool) [coverage=total, forwards=none, implementation=authored]
    return value =>
        return value
    advance(v : Bool, d : Bool) resumes 1 =>
        let result <- add((v, d), previous)
        resume(result) with (previous)

define step(v : Bool, d : Bool) : Bool * Bool !{cell} =
    perform cell.advance(v, d)

define path(x : Bool, y : Bool) : Bool * Bool !{cell} =
    let a <- step(x, true)
    let b <- step(y, false)
    multiply(a, b)

define local_factor(x : Bool, y : Bool) : Bool * Bool !{} =
    handle cell with thread((false, false)) in
        path(x, y)

define factor(x : Bool, y : Bool) : Bool * Bool !{} =
    local_factor(x, y)

define mutant_factor(x : Bool, y : Bool) : Bool * Bool !{} =
    handle cell with stale((false, false)) in
        path(x, y)

define gate(x : Bool, z : Bool) : Bool * Bool !{} =
    let active <- either(x, z)
    return (active, false)
"""
)


@pytest.mark.parametrize(
    ("name", "installation", "frames", "cells"),
    [
        (
            "factor",
            "local_factor",
            (
                ("local_factor#1", "path#2", "step#3"),
                ("local_factor#1", "path#2", "step#7"),
            ),
            ((True, True), (False, False), (True, True), (False, True)),
        ),
        (
            "mutant_factor",
            "mutant_factor",
            (("path#1", "step#2"), ("path#1", "step#6")),
            ((False, False), (True, True), (False, False), (True, False)),
        ),
    ],
)
def test_local_linear_discharge_preserves_finite_values_and_formal_tangents(
    monkeypatch, name, installation, frames, cells
):
    module = _compiled(_LINEAR_FACTORS, "finite-linear-factors")
    source_snapshot = dumps(module)
    owners = {owner.name: owner for owner in module.computations}
    algebra = _algebra(module, (False, False), (True, False))
    factors = _source_factors(module, (name, ("x", "y")), ("gate", ("x", "z")))
    operation = str(module.effects[0].operations[0].id)
    instance = str(module.instances[0].entry.instance)
    request = owners["step"].body
    assert isinstance(request, Perform)
    site = str(request.request.origin.static_site)
    expected_addresses = tuple(
        (site, tuple(("call", frame) for frame in branch), ()) for branch in frames
    )

    selected_modules = {}
    observe = elimination._evaluate_finite

    def capture(candidate, computation, arguments, shape, fuel):
        selected_modules.setdefault(computation, []).append(candidate)
        return observe(candidate, computation, arguments, shape, fuel)

    monkeypatch.setattr(elimination, "_evaluate_finite", capture)
    answer = eliminate_finite_source(
        module,
        algebra,
        factors,
        ("z", "y"),
        discharge_linear_handlers=True,
        max_source_cells=8,
        max_cells=8,
    )
    assert answer.discharged_computations == (owners[installation].id,)
    assert answer.source_evaluations == 8
    assert answer.result.factor.axes == ("z", "y")
    assert answer.result.factor.cells == cells
    assert answer.result.work == FiniteEliminationWork(additions=12, multiplications=20)
    assert answer.result.proof == check_finite_algebra(module, algebra)
    assert all(
        candidate is module
        for operator in ("add", "multiply")
        for candidate in selected_modules[operator]
    )
    residual, *_ = selected_modules[name]
    assert len(selected_modules[name]) == len(selected_modules["gate"]) == 4
    assert all(candidate is residual for candidate in selected_modules[name])
    assert {owner.name: (owner.id, owner.type) for owner in residual.computations} == {
        owner.name: (owner.id, owner.type) for owner in module.computations
    }
    assert dumps(module) == source_snapshot

    # With e^2 = 0, the two responses are x+e and (x+y). The stale
    # update uses y for the second response. Multiplying by (x OR z)
    # and summing over x preserves both coefficients modulo 2.
    truth = (False, True)
    independent = {}
    for x, y in product(truth, repeat=2):
        b = y if name == "mutant_factor" else x != y
        expected = (x and b, b)
        independent[x, y] = expected
        source_run = run_named(module, name, (x, y))
        projected_run = run_named(residual, name, (x, y))
        assert source_run.value == projected_run.value == expected
        assert tuple(
            (
                event.detail["operation"],
                event.detail["instance"],
                event.detail["address"],
            )
            for event in source_run.trace
            if event.event == "operation.requested"
        ) == tuple((operation, instance, address) for address in expected_addresses)
        assert not any(
            event.event == "operation.requested" for event in projected_run.trace
        )
    assert cells == tuple(
        tuple(
            bool(sum(independent[x, y][coefficient] for x in truth if x or z) % 2)
            for coefficient in range(2)
        )
        for z, y in product(truth, repeat=2)
    )


def test_linear_factor_preflight_refuses_transitive_handler_in_clause(monkeypatch):
    source = (
        _LINEAR_FACTORS
        + """
define hidden_update(v : Bool, d : Bool) : Bool * Bool !{} =
    handle cell with thread((false, false)) in
        step(v, d)

handler invokes_handler for Carry : (Bool * Bool) -> (Bool * Bool) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    advance(v : Bool, d : Bool) resumes 1 =>
        let result <- hidden_update(v, d)
        resume(result)

define excluded(x : Bool, y : Bool) : Bool * Bool !{} =
    handle cell with invokes_handler in
        path(x, y)
"""
    )
    module = _compiled(source, "finite-linear-hidden-clause")
    algebra = _algebra(module, (False, False), (True, False))
    # The grade annotation is linear and ordinary discharge can execute
    # the closed body. The stricter projection also requires a closed
    # *ordinary* clause prefix all the way through its callees.
    assert run_named(module, "excluded", (True, False)).value == (False, False)

    def unexpected_evaluation(*_args, **_kwargs):
        pytest.fail("neither factor cells nor algebra operators may run")

    monkeypatch.setattr(elimination, "run_named", unexpected_evaluation)
    with pytest.raises(
        FiniteLawUnsupported, match="invokes_handler.*requires linear tail"
    ):
        eliminate_finite_source(
            module,
            algebra,
            _source_factors(module, ("excluded", ("x", "y"))),
            ("x",),
            discharge_linear_handlers=True,
        )


_WEIGHTED_FACTORS = (
    _FACTOR_DUAL_ALGEBRA
    + """
effect Weighted
    pick : (Bool * Bool) * (Bool * Bool) -> Bool

instance choice : Weighted

handler sum_weights for Weighted : (Bool * Bool) -> (Bool * Bool) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    pick(w0 : Bool * Bool, w1 : Bool * Bool) resumes omega =>
        let f0 <- resume(false)
        let f1 <- resume(true)
        let left <- multiply(w0, f0)
        let right <- multiply(w1, f1)
        add(left, right)

define continuation(s : Bool, x : Bool) : Bool * Bool !{} =
    if s then
        return (x, true)
    else
        return (true, x)

define weighted(x : Bool, y : Bool) : Bool * Bool !{} =
    handle choice with sum_weights in
        let s <- perform choice.pick((y, true), (false, y))
        continuation(s, x)

effect Flag
    passthrough : Bool -> Bool

instance flag : Flag

handler relay for Flag : (Bool * Bool) -> (Bool * Bool) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    passthrough(value : Bool) resumes 1 =>
        resume(value)

define gate(x : Bool, z : Bool) : Bool * Bool !{} =
    handle flag with relay in
        let selected <- perform flag.passthrough(x)
        let active <- either(selected, z)
        return (active, false)
"""
)

_WEIGHT_POST = """
effect Post
    finish : Bool -> Bool

instance post : Post

handler complement for Post : (Bool * Bool) -> (Bool * Bool) [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    finish(u : Bool) resumes 1 =>
        let value <- resume(u)
        add((true, false), value)

define post_continuation(s : Bool, x : Bool) : Bool * Bool !{} =
    handle post with complement in
        let u <- perform post.finish(false)
        continuation(s, x)

define post_once(x : Bool, y : Bool) : Bool * Bool !{} =
    handle post with complement in
        let u <- perform post.finish(false)
        weighted(x, y)

define post_per_shot(x : Bool, y : Bool) : Bool * Bool !{} =
    handle choice with sum_weights in
        let s <- perform choice.pick((y, true), (false, y))
        handle post with complement in
            let u <- perform post.finish(false)
            continuation(s, x)

define post_in_callee(x : Bool, y : Bool) : Bool * Bool !{} =
    handle choice with sum_weights in
        let s <- perform choice.pick((y, true), (false, y))
        post_continuation(s, x)
"""


def _dual_sum(a, b):
    return bool(a[0] ^ b[0]), bool(a[1] ^ b[1])


def _dual_product(a, b):
    return bool(a[0] & b[0]), bool((a[1] & b[0]) ^ (a[0] & b[1]))


def test_ordered_weighted_discharge_preserves_finite_values_and_formal_tangents(
    monkeypatch,
):
    module = _compiled(_WEIGHTED_FACTORS, "weighted-dual-factors")
    source_snapshot = dumps(module)
    algebra = _algebra(module, (False, False), (True, False))
    weighted, gate = _source_factors(
        module, ("weighted", ("x", "y")), ("gate", ("x", "z"))
    )
    for linear, match in (
        (False, "with an effect or handler"),
        (True, "requires linear tail resumptions"),
    ):
        with pytest.raises(FiniteLawUnsupported, match=match):
            eliminate_finite_source(
                module, algebra, (weighted,), (), discharge_linear_handlers=linear
            )
    observed_modules = {}
    evaluate = elimination._evaluate_finite

    def capture(candidate, computation, arguments, shape, fuel):
        observed_modules.setdefault(computation, []).append(candidate)
        return evaluate(candidate, computation, arguments, shape, fuel)

    monkeypatch.setattr(elimination, "_evaluate_finite", capture)
    table = eliminate_finite_source(
        module,
        algebra,
        (weighted,),
        ("x", "y"),
        discharge_weighted_handlers=True,
        max_checks=344,
        max_cells=4,
        max_source_cells=4,
    )
    (residual, *_) = observed_modules["weighted"]
    assert len(observed_modules["weighted"]) == 4
    assert all(owner is residual for owner in observed_modules["weighted"])
    assert residual is not module
    assert table.discharged_computations == (weighted.computation,)
    assert table.source_evaluations == 4
    assert table.result.proof == check_finite_algebra(module, algebra)
    assert all(
        owner is module
        for operator in ("add", "multiply")
        for owner in observed_modules[operator]
    )

    instance = str(module.instances[0].entry.instance)
    operation = str(module.effects[0].operations[0].id)
    owner = next(
        item for item in module.computations if item.id == weighted.computation
    )
    site = owner.body.computation.first.request.origin.static_site
    truth = (False, True)
    expected = {}
    for x, y in product(truth, repeat=2):
        terms = zip(((y, True), (False, y)), ((True, x), (x, True)), strict=True)
        expected[x, y] = _dual_sum(*(_dual_product(w, value) for w, value in terms))
        native = run_named(module, "weighted", (x, y))
        projected = run_named(residual, "weighted", (x, y))
        assert native.value == projected.value == expected[x, y]
        assert [
            (
                event.detail["operation"],
                event.detail["instance"],
                event.detail["address"],
            )
            for event in native.trace
            if event.event == "operation.requested"
        ] == [(operation, instance, (str(site), (), ()))]
        assert [
            (event.detail["grade"], event.detail["shot"])
            for event in native.trace
            if event.event == "resumption.invoked"
        ] == [("omega", 0), ("omega", 1)]
        assert not any(
            event.event in {"operation.requested", "resumption.invoked"}
            for event in projected.trace
        )
    assert table.result.factor.cells == tuple(expected.values())
    combined = eliminate_finite_source(
        module,
        algebra,
        (weighted, gate),
        ("z", "y"),
        discharge_weighted_handlers=True,
        discharge_linear_handlers=True,
        max_source_cells=8,
        max_cells=8,
    )
    totals = tuple(
        _dual_sum(
            _dual_product(expected[False, y], (z, False)),
            _dual_product(expected[True, y], (True, False)),
        )
        for z, y in product(truth, repeat=2)
    )
    assert (
        combined.result.factor.cells
        == totals
        == (
            (False, True),
            (True, True),
            (False, False),
            (False, False),
        )
    )
    assert combined.source_evaluations == 8
    assert combined.result.work == FiniteEliminationWork(
        additions=12, multiplications=20
    )
    assert combined.discharged_computations == (weighted.computation, gate.computation)
    assert dumps(module) == source_snapshot


@pytest.mark.parametrize(
    ("original", "mutant", "arguments", "mutant_value"),
    [
        (
            "let left <- multiply(w0, f0)\n        let right <- multiply(w1, f1)",
            "let left <- multiply(w1, f0)\n        let right <- multiply(w0, f1)",
            (False, False),
            (False, False),
        ),
        (
            "let right <- multiply(w1, f1)",
            "let right <- multiply(w1, f0)",
            (False, True),
            (True, False),
        ),
        (
            "let left <- multiply(w0, f0)",
            "let left <- multiply_alias(w0, f0)",
            (False, False),
            (False, True),
        ),
    ],
    ids=("swapped-weights", "aliased-result", "wrong-nominal-callee"),
)
def test_weighted_matcher_refuses_changed_operands_and_callee(
    original, mutant, arguments, mutant_value
):
    source = _WEIGHTED_FACTORS.replace(original, mutant)
    assert source != _WEIGHTED_FACTORS
    module = _compiled(
        source
        + """
define multiply_alias(a : Bool * Bool, b : Bool * Bool) : Bool * Bool !{} =
    multiply(a, b)
""",
        "weighted-clause-mutation",
    )
    assert run_named(module, "weighted", arguments).value == mutant_value
    algebra = _algebra(module, (False, False), (True, False))
    factors = _source_factors(module, ("weighted", ("x", "y")))
    with pytest.raises(FiniteLawUnsupported, match="nominal algebra operations"):
        eliminate_finite_source(
            module, algebra, factors, (), discharge_weighted_handlers=True
        )


def test_weighted_factor_rechecks_the_actual_algebra_before_tabulation(monkeypatch):
    source = _WEIGHTED_FACTORS.replace(
        "let d <- xor_bit(left, right)", "let d <- either(left, right)"
    )
    assert source != _WEIGHTED_FACTORS
    module = _compiled(source, "weighted-operator-mutation")
    assert run_named(module, "weighted", (True, True)).value == (True, False)
    algebra = _algebra(module, (False, False), (True, False))
    factors = _source_factors(module, ("weighted", ("x", "y")))
    evaluate = elimination._evaluate_finite

    def forbid_factor(candidate, computation, arguments, shape, fuel):
        assert computation != "weighted"
        return evaluate(candidate, computation, arguments, shape, fuel)

    monkeypatch.setattr(elimination, "_evaluate_finite", forbid_factor)
    with pytest.raises(FiniteAlgebraLawError, match="distributivity") as failure:
        eliminate_finite_source(
            module, algebra, factors, (), discharge_weighted_handlers=True
        )
    assert failure.value.counterexample.left != failure.value.counterexample.right


def test_weighted_factor_cannot_move_coefficients_through_an_authored_postlude():
    module = _compiled(_WEIGHTED_FACTORS + _WEIGHT_POST, "weighted-postlude-barrier")
    algebra = _algebra(module, (False, False), (True, False))
    post = next(effect for effect in module.effects if effect.ref.name == "Post")
    post_operation = str(post.operations[0].id)
    one = (True, False)
    for x, y in product((False, True), repeat=2):
        w0, w1 = (y, True), (False, y)
        v0, v1 = (True, x), (x, True)
        once = _dual_sum(one, _dual_sum(_dual_product(w0, v0), _dual_product(w1, v1)))
        crossed = _dual_sum(
            _dual_product(w0, _dual_sum(one, v0)),
            _dual_product(w1, _dual_sum(one, v1)),
        )
        original = run_named(module, "post_once", (x, y))
        mutant = run_named(module, "post_per_shot", (x, y))
        assert original.value == once
        assert (
            mutant.value == run_named(module, "post_in_callee", (x, y)).value == crossed
        )
        original_sites, mutant_sites = (
            [
                event.detail["address"]
                for event in result.trace
                if event.event == "operation.requested"
                and event.detail["operation"] == post_operation
            ]
            for result in (original, mutant)
        )
        assert len(original_sites) == 1
        assert len(set(mutant_sites)) == 2
        if not y:
            assert once == (True, True)
            assert crossed == (False, False)
    for name in ("post_once", "post_per_shot", "post_in_callee"):
        factors = _source_factors(module, (name, ("x", "y")))
        with pytest.raises(FiniteLawUnsupported, match="with an effect or handler"):
            eliminate_finite_source(
                module, algebra, factors, (), discharge_weighted_handlers=True
            )


def test_weighted_factor_refuses_extra_requests_and_recursive_callees():
    module = _compiled(
        _WEIGHTED_FACTORS
        + """
define excess(x : Bool, y : Bool) : Bool * Bool !{} =
    handle choice with sum_weights in
        let s <- perform choice.pick((y, true), (false, y))
        let t <- perform choice.pick((true, false), (true, false))
        continuation(t, s)

define returns(x : Bool, y : Bool) : Bool * Bool !{} =
    if x then
        returns(false, y)
    else
        return (true, y)

define calls_again(s : Bool, x : Bool) : Bool * Bool !{} =
    returns(x, s)

define recursive(x : Bool, y : Bool) : Bool * Bool !{} =
    handle choice with sum_weights in
        let s <- perform choice.pick((y, true), (false, y))
        calls_again(s, x)
""",
        "weighted-unsupported-regions",
    )
    algebra = _algebra(module, (False, False), (True, False))
    for name, match in (
        ("excess", "with an effect or handler"),
        ("recursive", "recursive pure computation"),
    ):
        run_named(module, name, (True, False))
        factors = _source_factors(module, (name, ("x", "y")))
        with pytest.raises(FiniteLawUnsupported, match=match):
            eliminate_finite_source(
                module, algebra, factors, (), discharge_weighted_handlers=True
            )


@pytest.mark.parametrize(
    ("limit", "bound", "match"),
    [
        ("max_source_cells", 3, "source factors need 4 cells"),
        ("max_checks", 343, "finite algebra needs 344 checks"),
        ("max_cells", 3, "needs 4 cells"),
    ],
)
def test_weighted_factor_bounds_precede_source_evaluation(
    monkeypatch, limit, bound, match
):
    module = _compiled(_WEIGHTED_FACTORS, "weighted-factor-bounds")
    algebra = _algebra(module, (False, False), (True, False))
    factors = _source_factors(module, ("weighted", ("x", "y")))
    evaluate = elimination._evaluate_finite

    def forbid_weighted(candidate, computation, arguments, shape, fuel):
        assert computation != "weighted"
        return evaluate(candidate, computation, arguments, shape, fuel)

    monkeypatch.setattr(elimination, "_evaluate_finite", forbid_weighted)
    with pytest.raises(FiniteLawLimit, match=match):
        eliminate_finite_source(
            module,
            algebra,
            factors,
            (),
            discharge_weighted_handlers=True,
            **{limit: bound},
        )


_CHAIN_HELPERS = """
define initial(x : Bool) : Bool !{} =
    return false

define weight(x : Bool, s : Bool, b : Bool) : Bool * Bool !{} =
    if b then
        return (true, x)
    else
        return (true, s)

define advance(x : Bool, s : Bool, b : Bool) : Bool !{} =
    either(s, b)

define finish(x : Bool, s : Bool) : Bool * Bool !{} =
    return (s, x)

define old_response(x : Bool, s : Bool, b : Bool) : Bool * Bool !{} =
    return (b, x)

define primal(v : Bool * Bool) : Bool !{} =
    return v[0]
"""


def _weighted_chain_source(depth):
    header = """
define weighted_chain(x : Bool) : Bool * Bool !{} =
    handle choice with sum_weights in
        let s0 <- initial(x)
"""
    layers = [
        f"""        let w{i}_0 <- weight(x, s{i}, false)
        let w{i}_1 <- weight(x, s{i}, true)
        let b{i} <- perform choice.pick(w{i}_0, w{i}_1)
        let s{i + 1} <- advance(x, s{i}, b{i})
"""
        for i in range(depth)
    ]
    return (
        _WEIGHTED_FACTORS
        + _CHAIN_HELPERS
        + header
        + "".join(layers)
        + f"        finish(x, s{depth})\n"
    )


def _dense_weighted_chain(
    depth, x, *, stale=False, drop_parallel=False, old=False, swap_request=False
):
    """Fold independently over all response words in written product order."""
    result = (False, False)
    for bits in product((False, True), repeat=depth):
        state, prefix = False, (True, False)
        for layer, bit in enumerate(bits):
            if drop_parallel and state and bit:
                break
            weight_bit = not bit if swap_request and layer == 1 else bit
            prefix = _dual_product(prefix, (True, x if weight_bit else state))
            state = bit if stale else state or bit
        else:
            result = _dual_sum(
                result, _dual_product(prefix, (bits[0] if old else state, x))
            )
    return result


@pytest.mark.parametrize("depth", [1, 2, 4, 8])
def test_weighted_chain_uses_reached_state_cells_to_avoid_multishot_discharge(
    monkeypatch, depth
):
    module = _compiled(_weighted_chain_source(depth), f"weighted-chain-{depth}")
    source = dumps(module)
    module = loads(source)
    assert dumps(module) == source
    algebra = _algebra(module, (False, False), (True, False))
    (chain,) = _source_factors(module, ("weighted_chain", ("x",)))
    (gate,) = _source_factors(module, ("gate", ("x", "z")))
    evidence = []
    evaluate = elimination._evaluate_finite

    def capture(candidate, name, arguments, shape, fuel):
        assert name != "weighted_chain"
        if name != "gate":
            assert candidate is module
        evidence.append((name, arguments))
        return evaluate(candidate, name, arguments, shape, fuel)

    monkeypatch.setattr(elimination, "_evaluate_finite", capture)
    result = eliminate_finite_source(
        module,
        algebra,
        (chain, gate),
        ("x", "z"),
        discharge_linear_handlers=True,
        discharge_weighted_handlers=True,
        max_weighted_state_cells=2 * (1 + depth * 2),
        max_source_cells=6,
    )
    truth = (False, True)
    expected = tuple(_dense_weighted_chain(depth, x) for x in truth)
    assert result.result.factor.cells == tuple(
        value if x or z else (False, False)
        for (x, value), z in product(zip(truth, expected, strict=True), truth)
    )
    assert result.source_evaluations == 6
    assert result.discharged_computations == (gate.computation,)
    assert result.weighted_chain_computations == (chain.computation,)
    active = 2 * (2 * depth - 1)
    assert result.weighted_chain_state_cells == active + 4
    assert result.weighted_chain_helper_calls == 4 * active + 6
    assert result.weighted_chain_work == FiniteEliminationWork(active, 2 * active)
    assert result.result.work != result.weighted_chain_work
    names = [name for name, _ in evidence]
    assert [
        names.count(name) for name in ("initial", "weight", "advance", "finish")
    ] == [2, 2 * active, 2 * active, 4]
    # Algebra proof owns these direct calls. The chain uses the checked tables.
    assert names.count("add") == names.count("multiply") == 16

    discharged = discharge_module(module)
    if depth == 8:
        (growth,) = discharged.obstacles
        assert growth.kind == "growth"
        assert "2048 statements" in growth.reason
    else:
        assert discharged.obstacles == ()
    for x, oracle in zip(truth, expected, strict=True):
        normal = run_named(module, "weighted_chain", (x,), fuel=1_000_000)
        assert normal.value == oracle
        addressed = [
            event.detail["address"]
            for event in normal.trace
            if event.event == "operation.requested"
        ]
        assert len(addressed) == len(set(addressed)) == 2**depth - 1
        shots = [event for event in normal.trace if event.event == "resumption.invoked"]
        assert len(shots) == 2 * len(addressed)
        if depth < 8:
            assert run_named(discharged.module, "weighted_chain", (x,)).value == oracle
    assert dumps(module) == source


@pytest.mark.parametrize(
    ("mode", "match", "point", "wrong"),
    [
        ("stale", "original inputs, current state", False, (False, False)),
        ("drop_parallel", "ordered false/true resumptions", False, (False, True)),
        ("old", "original inputs, current state", False, (False, True)),
        ("swap_request", "original inputs, current state", True, (True, False)),
    ],
)
def test_weighted_chain_refuses_real_state_and_edge_mutations(
    mode, match, point, wrong
):
    source = _weighted_chain_source(2)
    if mode == "stale":
        source = source.replace("advance(x, s1, b1)", "advance(x, s0, b1)")
    elif mode == "old":
        source = source.replace(
            "        finish(x, s2)", "        old_response(x, s2, b0)"
        )
    elif mode == "swap_request":
        source = source.replace("choice.pick(w1_0, w1_1)", "choice.pick(w1_1, w1_0)")
    else:
        body = (
            "        let f0 <- resume(false)\n"
            "        let f1 <- resume(true)\n"
            "        let left <- multiply(w0, f0)\n"
            "        let right <- multiply(w1, f1)\n"
            "        add(left, right)"
        )
        mutant = (
            "        if w0[1] then\n"
            "            let f0 <- resume(false)\n"
            "            multiply(w0, f0)\n"
            "        else\n" + "\n".join("    " + line for line in body.splitlines())
        )
        source = source.replace(body, mutant)
    module = _compiled(source, "weighted-chain-mutation")
    assert run_named(module, "weighted_chain", (point,)).value == wrong
    assert wrong == _dense_weighted_chain(2, point, **{mode: True})
    assert wrong != _dense_weighted_chain(2, point)
    algebra = _algebra(module, (False, False), (True, False))
    factors = _source_factors(module, ("weighted_chain", ("x",)))
    with pytest.raises(FiniteLawUnsupported, match=match):
        eliminate_finite_source(
            module, algebra, factors, ("x",), discharge_weighted_handlers=True
        )


def test_weighted_chain_checks_the_transitive_pure_state_contract():
    source = _weighted_chain_source(2) + _WEIGHT_POST
    source = source.replace("        finish(x, s2)", "        post_continuation(x, s2)")
    module = _compiled(source, "weighted-chain-effect-barrier")
    result = run_named(module, "weighted_chain", (False,))
    operation = next(
        effect for effect in module.effects if effect.ref.name == "Post"
    ).operations[0]
    observed = [
        event.detail["address"]
        for event in result.trace
        if event.event == "operation.requested"
        and event.detail["operation"] == str(operation.id)
    ]
    # Both Boolean final states occur, with four independent observed visits.
    assert len(observed) == len(set(observed)) == 4
    factors = _source_factors(module, ("weighted_chain", ("x",)))
    algebra = _algebra(module, (False, False), (True, False))
    with pytest.raises(
        FiniteLawUnsupported, match="post_continuation.*effect or handler"
    ):
        eliminate_finite_source(
            module, algebra, factors, ("x",), discharge_weighted_handlers=True
        )


def test_weighted_chain_refuses_a_transitively_recursive_transition():
    source = (
        _weighted_chain_source(2)
        + """
define repeat_checked(x : Bool, s : Bool, b : Bool) : Bool !{} =
    if b then
        repeat_checked(x, true, false)
    else
        return s

define repeat_step(x : Bool, s : Bool, b : Bool) : Bool !{} =
    repeat_checked(x, s, b)
"""
    )
    source = source.replace("advance(x, s1, b1)", "repeat_step(x, s1, b1)")
    module = _compiled(source, "weighted-chain-recursive-transition")
    assert run_named(module, "weighted_chain", (False,)).value == _dense_weighted_chain(
        2, False
    )
    factors = _source_factors(module, ("weighted_chain", ("x",)))
    algebra = _algebra(module, (False, False), (True, False))
    with pytest.raises(FiniteLawUnsupported, match="recursive pure computation"):
        eliminate_finite_source(
            module, algebra, factors, ("x",), discharge_weighted_handlers=True
        )


def test_weighted_chain_state_bound_precedes_all_helper_evaluation(monkeypatch):
    module = _compiled(_weighted_chain_source(2), "weighted-chain-budget")
    algebra = _algebra(module, (False, False), (True, False))
    (chain,) = _source_factors(module, ("weighted_chain", ("x",)))

    def refuse_evaluation(*args):
        pytest.fail(
            "the upper bound must be checked before any factor or operator call"
        )

    monkeypatch.setattr(elimination, "_evaluate_finite", refuse_evaluation)
    with pytest.raises(
        FiniteLawLimit, match="need a bound of 20 state cells, exceeding 19"
    ):
        eliminate_finite_source(
            module,
            algebra,
            (chain, chain),
            (),
            discharge_weighted_handlers=True,
            max_weighted_state_cells=19,
        )


def test_weighted_chain_computes_in_source_algebra_before_base_change():
    module = _compiled(_weighted_chain_source(2), "weighted-chain-base-change")
    source = _algebra(module, (False, False), (True, False))
    target = _algebra(module, False, True, addition="xor_bit", multiplication="both")
    mapping = next(item.id for item in module.computations if item.name == "primal")
    factors = _source_factors(module, ("weighted_chain", ("x",)))
    result = eliminate_finite_source(
        module,
        source,
        factors,
        ("x",),
        discharge_weighted_handlers=True,
        base_change=FiniteBaseChange(target, mapping),
    )
    assert result.result.factor.cells == tuple(
        _dense_weighted_chain(2, x)[0] for x in (False, True)
    )
    assert result.result.proof.algebra == target
    assert result.result.base_change is not None
    assert result.result.base_change.source.algebra == source


def test_weighted_chain_preserves_noncommutative_product_order():
    source = (
        _MATRIX_SOURCE
        + f"""
effect Weighted
    pick : {_MATRIX} * {_MATRIX} -> Bool

instance choice : Weighted

handler ordered for Weighted : {_MATRIX} -> {_MATRIX} [coverage=total, forwards=none, implementation=authored]
    return x =>
        return x
    pick(w0 : {_MATRIX}, w1 : {_MATRIX}) resumes omega =>
        let f0 <- resume(false)
        let f1 <- resume(true)
        let left <- multiply(w0, f0)
        let right <- multiply(w1, f1)
        add(left, right)

define initial() : Bool !{{}} =
    return false

define weight_a(s : Bool, b : Bool) : {_MATRIX} !{{}} =
    if b then
        return (false, false, false, false)
    else
        return (false, true, false, false)

define weight_b(s : Bool, b : Bool) : {_MATRIX} !{{}} =
    if b then
        return (false, false, false, false)
    else
        return (false, false, true, false)

define advance(s : Bool, b : Bool) : Bool !{{}} =
    return s

define finish(s : Bool) : {_MATRIX} !{{}} =
    return (true, false, false, true)

define chain() : {_MATRIX} !{{}} =
    handle choice with ordered in
        let s0 <- initial()
        let a0 <- weight_a(s0, false)
        let a1 <- weight_a(s0, true)
        let b0 <- perform choice.pick(a0, a1)
        let s1 <- advance(s0, b0)
        let a2 <- weight_b(s1, false)
        let a3 <- weight_b(s1, true)
        let b1 <- perform choice.pick(a2, a3)
        let s2 <- advance(s1, b1)
        finish(s2)
"""
    )
    module = _compiled(source, "ordered-weighted-chain")
    algebra = _algebra(module, _EMPTY, _IDENTITY)
    factors = _source_factors(module, ("chain", ()))
    result = eliminate_finite_source(
        module,
        algebra,
        factors,
        (),
        discharge_weighted_handlers=True,
        max_weighted_state_cells=5,
    )
    assert result.result.proof.noncommutative is not None
    assert result.weighted_chain_state_cells == 3
    assert result.weighted_chain_work == FiniteEliminationWork(2, 4)
    expected = _relation_product(_E12, _E21)
    assert run_named(module, "chain", ()).value == expected == _E11
    assert result.result.factor.cells == (expected,)

    reversed_source = source.replace("multiply(w0, f0)", "multiply(f0, w0)").replace(
        "multiply(w1, f1)", "multiply(f1, w1)"
    )
    mutant = _compiled(reversed_source, "reversed-weighted-chain")
    assert run_named(mutant, "chain", ()).value == _relation_product(_E21, _E12) == _E22
    with pytest.raises(FiniteLawUnsupported, match="nominal algebra operations"):
        eliminate_finite_source(
            mutant,
            _algebra(mutant, _EMPTY, _IDENTITY),
            _source_factors(mutant, ("chain", ())),
            (),
            discharge_weighted_handlers=True,
        )


def _product_state_source(depth):
    matrix = _MATRIX_SOURCE.replace(
        "    if a then\n        return true\n    else\n        return b",
        "    if a then\n        if b then\n            return false\n"
        "        else\n            return true\n    else\n        return b",
        1,
    )
    state = "(Bool * Bool)"
    header = (
        matrix
        + f"""
effect Weighted
    pick : {_MATRIX} * {_MATRIX} -> Bool

instance choice : Weighted

handler fold for Weighted : {_MATRIX} -> {_MATRIX} [coverage=total, forwards=none, implementation=authored]
    pick(w0 : {_MATRIX}, w1 : {_MATRIX}) resumes omega =>
        let v0 <- resume(false)
        let v1 <- resume(true)
        let left <- multiply(w0, v0)
        let right <- multiply(w1, v1)
        add(left, right)

define initial(ordered : Bool) : {state} !{{}} =
    return (false, false)

define weight(ordered : Bool, state : {state}, b : Bool) : {_MATRIX} !{{}} =
    if ordered then
        if b then
            if state[0] then
                return (false, false, true, false)
            else
                return (false, true, false, false)
        else
            return (true, false, false, true)
    else
        return (true, false, false, true)

define advance(ordered : Bool, state : {state}, b : Bool) : {state} !{{}} =
    if b then
        return (true, state[0])
    else
        return state

define finish(ordered : Bool, state : {state}) : {_MATRIX} !{{}} =
    if state[1] then
        return (true, false, false, true)
    else
        return (false, false, false, false)

define chain(ordered : Bool) : {_MATRIX} !{{}} =
    handle choice with fold in
        let s0 <- initial(ordered)
"""
    )
    layers = "".join(
        f"""        let w{i}a <- weight(ordered, s{i}, false)
        let w{i}b <- weight(ordered, s{i}, true)
        let b{i} <- perform choice.pick(w{i}a, w{i}b)
        let s{i + 1} <- advance(ordered, s{i}, b{i})
"""
        for i in range(depth)
    )
    return header + layers + f"        finish(ordered, s{depth})\n"


def _enumerate_matrix_words(depth, ordered, *, drop_parallel=False):
    """Sum complete words over F2, using counts rather than source state keys."""
    total = _EMPTY
    for word in product((False, True), repeat=depth):
        count = 0
        prefix = _IDENTITY
        for bit in word:
            if drop_parallel and count >= 2 and bit:
                break
            weight = (_E21 if count else _E12) if ordered and bit else _IDENTITY
            prefix = tuple(
                bool(sum(prefix[2 * i + k] * weight[2 * k + j] for k in range(2)) % 2)
                for i, j in _MATRIX_CASES
            )
            count += int(bit)
        else:
            if count >= 2:
                total = tuple(a ^ b for a, b in zip(total, prefix, strict=True))
    return total


@pytest.mark.parametrize("depth", (2, 4, 6, 8))
def test_weighted_chain_uses_full_product_state_with_order_and_multiplicity(depth):
    module = _compiled(_product_state_source(depth), f"weighted-product-{depth}")
    wire = dumps(module)
    restored = loads(wire)
    assert dumps(restored) == wire
    algebra = _algebra(restored, _EMPTY, _IDENTITY)
    factors = _source_factors(restored, ("chain", ("ordered",)))
    projected = eliminate_finite_source(
        restored,
        algebra,
        factors,
        ("ordered",),
        discharge_weighted_handlers=True,
        max_weighted_state_cells=2 * (4 * depth - 1),
    )
    oracle = tuple(_enumerate_matrix_words(depth, x) for x in (False, True))
    assert oracle == (_IDENTITY, _E11 if depth % 4 == 2 else _EMPTY)
    assert projected.result.factor.cells == oracle
    assert projected.result.proof.noncommutative is not None
    assert projected.result.proof.values == 16
    assert projected.source_evaluations == 2
    assert projected.weighted_chain_computations == (factors[0].computation,)
    assert projected.weighted_chain_state_cells == 2 * 3 * depth
    assert projected.weighted_chain_helper_calls == 2 * (12 * depth - 8)
    assert projected.weighted_chain_work == FiniteEliminationWork(
        2 * (3 * depth - 3), 4 * (3 * depth - 3)
    )
    for point, expected in zip((False, True), oracle, strict=True):
        native = run_named(restored, "chain", (point,), fuel=1_000_000)
        assert native.value == expected
        addresses = {
            event.detail["address"]
            for event in native.trace
            if event.event == "operation.requested"
        }
        assert len(addresses) == 2**depth - 1
        assert sum(
            event.event == "resumption.invoked" for event in native.trace
        ) == 2 * len(addresses)
    if depth == 4:
        assert _enumerate_matrix_words(depth, False, drop_parallel=True) == _EMPTY
    if depth == 8:
        (obstacle,) = discharge_module(restored).obstacles
        assert obstacle.kind == "growth" and "2048 statements" in obstacle.reason
    assert dumps(restored) == wire


def test_weighted_product_state_rejects_swapped_products():
    source = _product_state_source(2).replace("multiply(w0, v0)", "multiply(v0, w0)")
    source = source.replace("multiply(w1, v1)", "multiply(v1, w1)")
    module = _compiled(source, "weighted-product-swapped")
    assert run_named(module, "chain", (True,)).value == _E22
    with pytest.raises(FiniteLawUnsupported, match="nominal algebra operations"):
        eliminate_finite_source(
            module,
            _algebra(module, _EMPTY, _IDENTITY),
            _source_factors(module, ("chain", ("ordered",))),
            ("ordered",),
            discharge_weighted_handlers=True,
        )


def test_weighted_product_state_budget_counts_all_points_before_evaluation(monkeypatch):
    module = _compiled(_product_state_source(4), "weighted-product-budget")
    algebra = _algebra(module, _EMPTY, _IDENTITY)
    (chain,) = _source_factors(module, ("chain", ("ordered",)))
    result = eliminate_finite_source(
        module,
        algebra,
        (chain, chain),
        ("ordered",),
        discharge_weighted_handlers=True,
        max_weighted_state_cells=60,
    )
    assert result.result.factor.cells == (_IDENTITY, _EMPTY)
    assert result.source_evaluations == 4
    assert result.weighted_chain_state_cells == 4 * 3 * 4

    def refuse_evaluation(*args):
        pytest.fail(
            "the state bound precedes all source, algebra, and helper evaluation"
        )

    monkeypatch.setattr(elimination, "_evaluate_finite", refuse_evaluation)
    with pytest.raises(
        FiniteLawLimit, match="need a bound of 60 state cells, exceeding 59"
    ):
        eliminate_finite_source(
            module,
            algebra,
            (chain, chain),
            ("ordered",),
            discharge_weighted_handlers=True,
            max_weighted_state_cells=59,
        )


def test_weighted_product_state_rejects_same_cardinality_type_change():
    source = _product_state_source(2).replace(
        "let s2 <- advance(ordered, s1, b1)\n        finish(ordered, s2)",
        "let s2 <- resize(ordered, s1, b1)\n        finish_resized(ordered, s2)",
    )
    source += f"""
define resize(ordered : Bool, state : (Bool * Bool), b : Bool) : (Bool * Bool * Unit) !{{}} =
    return (state[0], b, unit)

define finish_resized(ordered : Bool, state : (Bool * Bool * Unit)) : {_MATRIX} !{{}} =
    return (true, false, false, true)
"""
    module = _compiled(source, "weighted-product-type-change")
    state_types = {
        item.name: item.type.result
        for item in module.computations
        if item.name in {"initial", "resize"}
    }
    assert state_types["initial"] != state_types["resize"]
    assert {
        elimination._size(elimination._shape(type_)) for type_ in state_types.values()
    } == {4}
    assert run_named(module, "chain", (True,)).value == _E22
    with pytest.raises(FiniteLawUnsupported, match="fixed finite-state chain"):
        eliminate_finite_source(
            module,
            _algebra(module, _EMPTY, _IDENTITY),
            _source_factors(module, ("chain", ("ordered",))),
            ("ordered",),
            discharge_weighted_handlers=True,
        )


def test_weighted_state_bound_clips_before_materializing_a_wide_domain(monkeypatch):
    module = _compiled(_BOOLEAN_SOURCE, "wide-state-bound")
    identity = module.computations[0].id
    boolean = elimination._shape(elimination.BOOL)
    chain = elimination._WeightedChain(
        identity,
        (boolean,) * 4096,
        (((identity, identity), identity),) * 1024,
        identity,
    )

    def refuse_enumeration(*args):
        pytest.fail("the state budget must not enumerate its domain")

    monkeypatch.setattr(elimination, "_values", refuse_enumeration)
    assert elimination._weighted_chain_bound(chain, 65536) == (65537, False)


def _ranked_weighted_source(header, depth, *, state, carrier, handler, fixed):
    return (
        header
        + f"""
define loop(n : Int, {fixed} : Bool, state : {state}) : {carrier} !{{choice}} =
    if n <= 0 then
        finish({fixed}, state)
    else
        let wl <- weight({fixed}, state, false)
        let wr <- weight({fixed}, state, true)
        let b <- perform choice.pick(wl, wr)
        let next_state <- advance({fixed}, state, b)
        loop(n - 1, {fixed}, next_state)

define chain({fixed} : Bool) : {carrier} !{{}} =
    handle choice with {handler} in
        let state <- initial({fixed})
        loop({depth}, {fixed}, state)
"""
    )


def _ranked_product_state_source(depth):
    header = _product_state_source(2).split("define chain(", 1)[0]
    return _ranked_weighted_source(
        header,
        depth,
        state="(Bool * Bool)",
        carrier=_MATRIX,
        handler="fold",
        fixed="ordered",
    )


@pytest.mark.parametrize("depth", (0, 2, 4, 8))
def test_ranked_weighted_chain_preserves_ordered_matrix_words_and_work(depth):
    original = _compiled(_ranked_product_state_source(depth), "weighted-rank-matrix")
    wire = dumps(original)
    module = loads(wire)
    factors = _source_factors(module, ("chain", ("ordered",)))
    expected = tuple(_enumerate_matrix_words(depth, x) for x in (False, True))
    plan = eliminate_finite_source(
        module,
        _algebra(module, _EMPTY, _IDENTITY),
        factors,
        ("ordered",),
        discharge_weighted_handlers=True,
        max_weighted_state_cells=2 * (4 * depth - 1 if depth else 1),
    )
    assert plan.result.factor.cells == expected
    assert plan.result.proof.noncommutative is not None
    assert plan.weighted_chain_computations == (factors[0].computation,)
    assert plan.weighted_chain_state_cells == 2 * (3 * depth if depth else 1)
    assert plan.weighted_chain_helper_calls == 2 * (12 * depth - 8 if depth else 2)
    nonterminal = 2 * (3 * depth - 3 if depth else 0)
    assert plan.weighted_chain_work == FiniteEliminationWork(
        nonterminal, 2 * nonterminal
    )
    for x, value in zip((False, True), expected, strict=True):
        native = run_named(module, "chain", (x,), fuel=1_000_000)
        assert native.value == value
        requests = {
            event.detail["address"]
            for event in native.trace
            if event.event == "operation.requested"
        }
        assert len(requests) == 2**depth - 1
        assert sum(
            event.event == "resumption.invoked" for event in native.trace
        ) == 2 * len(requests)
    if depth == 8:
        (obstacle,) = discharge_module(module).obstacles
        assert obstacle.kind == "recursion" and "`loop`" in obstacle.reason
    assert dumps(module) == wire


@pytest.mark.parametrize("depth", range(5))
def test_ranked_weighted_chain_keeps_formal_tangent_of_zero_primal(depth):
    header = (
        _WEIGHTED_FACTORS.split("define continuation", 1)[0]
        + """
define initial(x : Bool) : Unit !{} =
    return unit

define weight(x : Bool, state : Unit, b : Bool) : Bool * Bool !{} =
    if b then
        return (x, true)
    else
        return (true, false)

define advance(x : Bool, state : Unit, b : Bool) : Unit !{} =
    return unit

define finish(x : Bool, state : Unit) : Bool * Bool !{} =
    return (true, false)
"""
    )
    source = _ranked_weighted_source(
        header,
        depth,
        state="Unit",
        carrier="Bool * Bool",
        handler="sum_weights",
        fixed="x",
    )
    module = _compiled(source, "weighted-rank-dual")
    plan = eliminate_finite_source(
        module,
        _algebra(module, (False, False), (True, False)),
        _source_factors(module, ("chain", ("x",))),
        ("x",),
        discharge_weighted_handlers=True,
        max_weighted_state_cells=2 * (depth + 1),
    )
    # Both branches lead to Unit. Their weight sum is 1+x+epsilon, so
    # the two coordinates are the constant and linear coefficients of its nth power.
    expected = tuple(
        ((1 + x) ** depth % 2, depth * (1 + x) ** (depth - 1) % 2 if depth else 0)
        for x in (False, True)
    )
    assert plan.result.factor.cells == expected
    assert (
        tuple(run_named(module, "chain", (x,)).value for x in (False, True)) == expected
    )
    assert plan.weighted_chain_state_cells == 2 * (depth + 1)
    if depth == 1:
        mutant = _compiled(
            source.replace("return (x, true)", "return (x, false)"), "rank-drop-tangent"
        )
        assert expected[0] == (True, True)
        assert run_named(mutant, "chain", (False,)).value == (True, False)


@pytest.mark.parametrize("depth", (4, (1 << 63) - 1))
def test_ranked_weighted_chain_caps_work_before_helpers_or_schedule(depth, monkeypatch):
    module = _compiled(_ranked_product_state_source(depth), "weighted-rank-cap")
    bound = 2 * (4 * depth - 1)

    def refuse_evaluation(*args):
        pytest.fail("a rank exceeding the cell bound must start no evaluation")

    monkeypatch.setattr(elimination, "_evaluate_finite", refuse_evaluation)
    with pytest.raises(FiniteLawLimit, match=f"need a bound of {bound} state cells"):
        eliminate_finite_source(
            module,
            _algebra(module, _EMPTY, _IDENTITY),
            _source_factors(module, ("chain", ("ordered",))),
            ("ordered",),
            discharge_weighted_handlers=True,
            max_weighted_state_cells=29,
        )


@pytest.mark.parametrize(
    ("old", "new"),
    (
        ("n <= 0", "n < 0"),
        ("n - 1", "n - 2"),
        ("n - 1", "n"),
        ("loop(2, ordered, state)", "loop(1 + 1, ordered, state)"),
        ("loop(2, ordered, state)", "loop(-1, ordered, state)"),
        ("loop(2, ordered, state)", "loop(9223372036854775808, ordered, state)"),
        ("n - 1, ordered, next_state", "n - 1, ordered, state"),
        ("n - 1, ordered, next_state", "n - 1, false, next_state"),
        ("loop(n - 1,", "relay(n - 1,"),
        (
            "loop(n - 1, ordered, next_state)",
            "let suffix <- loop(n - 1, ordered, next_state)\n        return suffix",
        ),
    ),
)
def test_ranked_weighted_chain_refuses_wrong_rank_scope_or_tail_owner(old, new):
    source = (
        _ranked_product_state_source(2).replace(old, new)
        + f"""
define relay(n : Int, ordered : Bool, state : (Bool * Bool)) : {_MATRIX} !{{choice}} =
    loop(n, ordered, state)
"""
    )
    module = _compiled(source, "weighted-rank-malformed")
    with pytest.raises(FiniteLawUnsupported, match="guarded weighted tail recursion"):
        eliminate_finite_source(
            module,
            _algebra(module, _EMPTY, _IDENTITY),
            _source_factors(module, ("chain", ("ordered",))),
            ("ordered",),
            discharge_weighted_handlers=True,
        )


def test_ranked_weighted_chain_refuses_transitive_draw_in_closed_update(monkeypatch):
    source = (
        _ranked_product_state_source(2).replace(
            "let next_state <- advance", "let next_state <- draws_then_updates"
        )
        + _DRAW_FACTORS.split("define raw_factor", 1)[0]
        + """
define draw_observed() : Bool !{} =
    handle random with capture in
        toss()

define draws_then_updates(ordered : Bool, state : (Bool * Bool), b : Bool) : (Bool * Bool) !{} =
    let observed <- draw_observed()
    if observed then
        advance(ordered, state, b)
    else
        return state
"""
    )
    module = _compiled(source, "weighted-rank-closed-draw")
    native = run_named(module, "chain", (True,))
    samples = tuple(
        event.detail["address"]
        for event in native.trace
        if event.event == "operation.requested"
        and event.detail["operation"] == str(RANDOM_SAMPLE)
    )
    assert len(samples) == len(set(samples)) == 6

    def refuse_evaluation(*args):
        pytest.fail("a ranked factor with a draw must start no evaluation")

    monkeypatch.setattr(elimination, "_evaluate_finite", refuse_evaluation)
    with pytest.raises(FiniteLawUnsupported, match="draw_observed.*effect or handler"):
        eliminate_finite_source(
            module,
            _algebra(module, _EMPTY, _IDENTITY),
            _source_factors(module, ("chain", ("ordered",))),
            ("ordered",),
            discharge_weighted_handlers=True,
        )


def _ternary_weighted_source(depth, *, ranked=False):
    header = _product_state_source(2).split("effect Weighted", 1)[0]
    state = "(Bool * Bool)"
    header += f"""
effect Weighted3
    distribute : {_MATRIX} * {_MATRIX} * {_MATRIX} -> {state}

instance choice : Weighted3

handler fold3 for Weighted3 : {_MATRIX} -> {_MATRIX} [coverage=total, forwards=none, implementation=authored]
    distribute(w0 : {_MATRIX}, w1 : {_MATRIX}, w2 : {_MATRIX}) resumes omega =>
        let v0 <- resume((false, false))
        let v1 <- resume((true, false))
        let v2 <- resume((false, true))
        let p0 <- multiply(w0, v0)
        let p1 <- multiply(w1, v1)
        let p2 <- multiply(w2, v2)
        let prefix <- add(p0, p1)
        add(prefix, p2)

define initial(ordered : Bool) : {state} !{{}} =
    return (false, false)

define weight(ordered : Bool, state : {state}, tag : {state}) : {_MATRIX} !{{}} =
    if ordered then
        if tag[1] then
            return (false, false, false, true)
        else
            if tag[0] then
                if state[0] then
                    return (false, false, true, false)
                else
                    return (false, true, false, false)
            else
                return (true, false, false, true)
    else
        return (true, false, false, true)

define advance(ordered : Bool, state : {state}, tag : {state}) : {state} !{{}} =
    if tag[0] then
        return (true, state[0])
    else
        if tag[1] then
            return (true, state[0])
        else
            return state

define finish(ordered : Bool, state : {state}) : {_MATRIX} !{{}} =
    if state[1] then
        return (true, false, false, true)
    else
        return (false, false, false, false)
"""
    entry = f"""
define chain(ordered : Bool) : {_MATRIX} !{{}} =
    handle choice with fold3 in
        let s0 <- initial(ordered)
"""
    layer = """        let w{i}a <- weight(ordered, {previous}, (false, false))
        let w{i}b <- weight(ordered, {previous}, (true, false))
        let w{i}c <- weight(ordered, {previous}, (false, true))
        let b{i} <- perform choice.distribute(w{i}a, w{i}b, w{i}c)
        let s{following} <- advance(ordered, {previous}, b{i})
"""
    if ranked:
        loop = f"""
define loop(n : Int, ordered : Bool, state : {state}) : {_MATRIX} !{{choice}} =
    if n <= 0 then
        finish(ordered, state)
    else
"""
        loop += layer.format(i=0, previous="state", following=1)
        loop += "        loop(n - 1, ordered, s1)\n"
        return header + loop + entry + f"        loop({depth}, ordered, s0)\n"
    layers = "".join(
        layer.format(i=i, previous=f"s{i}", following=i + 1) for i in range(depth)
    )
    return header + entry + layers + f"        finish(ordered, s{depth})\n"


def _enumerate_ternary_matrix_words(depth, ordered, *, omit=False, reverse=False):
    """Enumerate occurrence words using counts and ordinary GF(2) products."""
    total = _EMPTY
    for word in product(range(2 if omit else 3), repeat=depth):
        if sum(tag > 0 for tag in word) < 2:
            continue
        seen = False
        weights = []
        for tag in word:
            weights.append(
                (_IDENTITY, _E21 if seen else _E12, _E22)[tag] if ordered else _IDENTITY
            )
            seen = seen or tag > 0
        value = _IDENTITY
        for weight in reversed(weights) if reverse else weights:
            value = tuple(
                bool(sum(value[2 * i + k] * weight[2 * k + j] for k in range(2)) % 2)
                for i, j in _MATRIX_CASES
            )
        total = tuple(a ^ b for a, b in zip(total, value, strict=True))
    return total


@pytest.mark.parametrize(
    ("depth", "ranked"), ((2, False), (3, False), (6, False), (6, True))
)
def test_multiway_weighted_chain_keeps_each_ordered_occurrence(depth, ranked):
    original = _compiled(
        _ternary_weighted_source(depth, ranked=ranked), "weighted-ternary"
    )
    wire = dumps(original)
    module = loads(wire)
    factors = _source_factors(module, ("chain", ("ordered",)))
    expected = tuple(_enumerate_ternary_matrix_words(depth, x) for x in (False, True))
    assert expected == (_EMPTY, (True,) * 4 if depth % 2 == 0 else _EMPTY)
    plan = eliminate_finite_source(
        module,
        _algebra(module, _EMPTY, _IDENTITY),
        factors,
        ("ordered",),
        discharge_weighted_handlers=True,
        max_weighted_state_cells=8 * depth,
    )
    assert plan.result.factor.cells == expected
    assert plan.result.proof.noncommutative is not None
    assert plan.weighted_chain_computations == (factors[0].computation,)
    assert plan.weighted_chain_state_cells == 6 * depth
    nonterminal = 2 * (3 * depth - 3)
    assert plan.weighted_chain_helper_calls == 2 * (1 + 3) + 6 * nonterminal
    assert plan.weighted_chain_work == FiniteEliminationWork(
        2 * nonterminal, 3 * nonterminal
    )
    for ordered, answer in zip((False, True), expected, strict=True):
        result = run_named(module, "chain", (ordered,), fuel=2_000_000)
        assert result.value == answer
        requests = {
            event.detail["address"]
            for event in result.trace
            if event.event == "operation.requested"
        }
        assert len(requests) == (3**depth - 1) // 2
        assert sum(
            event.event == "resumption.invoked" for event in result.trace
        ) == 3 * len(requests)
    if depth == 2:
        assert _enumerate_ternary_matrix_words(depth, False, omit=True) == _IDENTITY
        assert _enumerate_ternary_matrix_words(depth, True, omit=True) == _E11
    if depth == 6:
        (obstacle,) = discharge_module(module).obstacles
        assert obstacle.kind == ("recursion" if ranked else "growth")
    assert dumps(module) == wire


@pytest.mark.parametrize("ranked", (False, True))
def test_multiway_weighted_chain_checks_the_arity_bound_before_evaluating(
    ranked, monkeypatch
):
    depth = (1 << 63) - 1 if ranked else 6
    module = _compiled(
        _ternary_weighted_source(depth, ranked=ranked), "weighted-ternary-cap"
    )

    def refuse_evaluation(*args):
        pytest.fail(
            "the multiway cell limit must precede source and algebra evaluation"
        )

    monkeypatch.setattr(elimination, "_evaluate_finite", refuse_evaluation)
    with pytest.raises(
        FiniteLawLimit, match=f"need a bound of {8 * depth} state cells, exceeding 47"
    ):
        eliminate_finite_source(
            module,
            _algebra(module, _EMPTY, _IDENTITY),
            _source_factors(module, ("chain", ("ordered",))),
            ("ordered",),
            discharge_weighted_handlers=True,
            max_weighted_state_cells=47,
        )


@pytest.mark.parametrize(
    "mutation", ("wrong operator", "partial", "wrong weight", "wrong summand")
)
def test_multiway_weighted_chain_checks_nominal_and_lexical_occurrences(
    mutation, monkeypatch
):
    source = _ternary_weighted_source(2)
    message = "finite literal resumptions"
    if mutation == "wrong operator":
        source += f"""
define backwards(a : {_MATRIX}, b : {_MATRIX}) : {_MATRIX} !{{}} =
    multiply(b, a)
"""
        for case in range(3):
            source = source.replace(
                f"multiply(w{case}, v{case})", f"backwards(w{case}, v{case})"
            )
    elif mutation == "partial":
        source = source.replace(
            "resume((true, false))", "resume(((1.0 / 1.0) > 0.0, false))"
        )
    elif mutation == "wrong weight":
        source = source.replace(
            "choice.distribute(w0a, w0b, w0c)", "choice.distribute(w0a, w0b, w0b)"
        )
        message = "fixed finite-state chain"
    else:
        source = source.replace("add(prefix, p2)", "add(prefix, p1)")
    module = _compiled(source, "weighted-ternary-invalid")
    if mutation == "wrong operator":
        assert (
            run_named(module, "chain", (True,)).value
            == _enumerate_ternary_matrix_words(2, True, reverse=True)
            == _EMPTY
        )
    if mutation == "partial":
        assert run_named(module, "chain", (True,)).value == (True,) * 4

    def refuse_evaluation(*args):
        pytest.fail("the invalid multiway occurrence must start no evaluation")

    monkeypatch.setattr(elimination, "_evaluate_finite", refuse_evaluation)
    with pytest.raises(FiniteLawUnsupported, match=message):
        eliminate_finite_source(
            module,
            _algebra(module, _EMPTY, _IDENTITY),
            _source_factors(module, ("chain", ("ordered",))),
            ("ordered",),
            discharge_weighted_handlers=True,
        )


def test_four_way_weighted_chain_keeps_repeated_unit_and_zero_primal_tangent():
    source = (
        _FACTOR_DUAL_ALGEBRA
        + """
effect Weighted4
    distribute : (Bool * Bool) * (Bool * Bool) * (Bool * Bool) * (Bool * Bool) -> Unit

instance choice : Weighted4

handler fold4 for Weighted4 : (Bool * Bool) -> (Bool * Bool) [coverage=total, forwards=none, implementation=authored]
    distribute(w0 : Bool * Bool, w1 : Bool * Bool, w2 : Bool * Bool, w3 : Bool * Bool) resumes omega =>
        let v0 <- resume(unit)
        let v1 <- resume(unit)
        let v2 <- resume(unit)
        let v3 <- resume(unit)
        let p0 <- multiply(w0, v0)
        let p1 <- multiply(w1, v1)
        let p2 <- multiply(w2, v2)
        let p3 <- multiply(w3, v3)
        let prefix <- add(p0, p1)
        let subtotal <- add(prefix, p2)
        add(subtotal, p3)

define initial(x : Bool) : Unit !{} =
    return unit

define one(x : Bool, state : Unit, tag : Unit) : Bool * Bool !{} =
    return (true, false)

define tangent(x : Bool, state : Unit, tag : Unit) : Bool * Bool !{} =
    return (x, true)

define primal(x : Bool, state : Unit, tag : Unit) : Bool * Bool !{} =
    return (x, false)

define zero(x : Bool, state : Unit, tag : Unit) : Bool * Bool !{} =
    return (false, false)

define advance(x : Bool, state : Unit, tag : Unit) : Unit !{} =
    return unit

define finish(x : Bool, state : Unit) : Bool * Bool !{} =
    return (true, false)

define loop(n : Int, x : Bool, state : Unit) : Bool * Bool !{choice} =
    if n <= 0 then
        finish(x, state)
    else
        let a <- one(x, state, unit)
        let b <- tangent(x, state, unit)
        let c <- primal(x, state, unit)
        let d <- zero(x, state, unit)
        let tag <- perform choice.distribute(a, b, c, d)
        let next_state <- advance(x, state, tag)
        loop(n - 1, x, next_state)

define chain(x : Bool) : Bool * Bool !{} =
    handle choice with fold4 in
        let state <- initial(x)
        loop(3, x, state)
"""
    )
    module = _compiled(source, "weighted-four-way-dual")
    plan = eliminate_finite_source(
        module,
        _algebra(module, (False, False), (True, False)),
        _source_factors(module, ("chain", ("x",))),
        ("x",),
        discharge_weighted_handlers=True,
        max_weighted_state_cells=8,
    )
    # The four branches have the same successor. The sum of weights is
    # 1 + (x + epsilon) + x + 0 = 1 + epsilon over GF(2).
    expected = ((True, True), (True, True))
    assert plan.result.factor.cells == expected
    assert (
        tuple(run_named(module, "chain", (x,)).value for x in (False, True)) == expected
    )
    assert plan.weighted_chain_state_cells == 8
    assert plan.weighted_chain_helper_calls == 2 * (1 + 8 * 3 + 1)
    assert plan.weighted_chain_work == FiniteEliminationWork(18, 24)
    mutant = _compiled(
        source.replace("return (x, true)", "return (x, false)"),
        "weighted-four-way-drop-tangent",
    )
    assert run_named(mutant, "chain", (False,)).value == (True, False)
