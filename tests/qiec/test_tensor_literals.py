"""Tensor literals and constant tabulations in prepared tensor calls."""

import pytest
import torch

from quivers.dsl import loads
from quivers.qiec import ExecutionFailure
from quivers.qiec._tensor_compile import TensorCompileError
from quivers.qiec.evaluator import EvaluationError

LITERALS = """
define first[v : Nat](rows : Real[Fin 1, Fin v]) : Real[Fin v] !{} =
    return rows[0]
define argument(x : Real[Fin 3]) : Real[Fin 3] !{} =
    first[3]([x])
define comprehended(x : Real[Fin 3]) : Real[Fin 3] !{} =
    first[3](for i : Fin 1. x)
define row(x : Real[Fin 3]) : Real[Fin 1, Fin 3] !{} =
    return [x]
define result(x : Real[Fin 3]) : Real[Fin 2, Fin 3] !{} =
    return [x, [1.0, x[2], -0.5]]
define nested(x : Real[Fin 3]) : Real[Fin 2, Fin 2, Fin 3] !{} =
    return [[x, x + x], [[0.0, 1.0, 2.0], x * x]]
define operand(x : Real[Fin 3]) : Real[Fin 3] !{} =
    return x * [2.0, x[0], 0.1]
define mapped(x : Real[Fin 3]) : Real[Fin 3, Fin 2, Fin 2] !{} =
    return for i : Fin 3. [[x[i], 1.0], [x[0], x[i] * x[i]]]
define deep(x : Real[Fin 3]) : Real[Fin 2, Fin 3, Fin 3] !{} =
    let ends = [x[0], x[1]]
    return for j : Fin 2. for i : Fin 3. [x[i], ends[j], 3.0]
define constant(x : Real[Fin 3]) : Real[Fin 2, Fin 4, Fin 3] !{} =
    return for j : Fin 2. for i : Fin 4. x
define filled(x : Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. 1.5
define reduced(x : Real[Fin 3]) : Real[Fin 3] !{} =
    return for i : Fin 3. sum([x[i], 1.0, x[2]])
define traversed(x : Real[Fin 3]) : Real[Fin 3, Fin 2] !{} =
    let ids = for i : Fin 3. int(i)
    traverse(ids, i -> pair(x[i]))
define pair(a : Real) : Real[Fin 2] !{} =
    return [a, 4.0]
define columns(x : Real[Fin 2, Fin 3]) : Real[Fin 2] !{} =
    return for i : Fin 2. x[i, 1]
define fixed(x : Real[Fin 3], ks : Int[Fin 2]) : Real[Fin 3] !{} =
    let order = [2, ks[0], 0]
    return for i : Fin 3. x[order[i]]
define integers(x : Real[Fin 3], ks : Int[Fin 2]) : Int[Fin 2, Fin 3] !{} =
    return for j : Fin 2. [ks[j], 7, 9007199254740993]
define booleans(x : Real[Fin 3], b : Bool[Fin 2]) : Bool[Fin 2, Fin 2] !{} =
    return for j : Fin 2. [b[j], true]
"""


@pytest.fixture(scope="module")
def literals():
    return loads(LITERALS)


def agree(program, name, args, **kwargs):
    """Compare values, dtypes and one vector-Jacobian product with the machine."""
    compiled = program.compile_tensor(name, **kwargs)
    leaves = [x for x in args if x.is_floating_point()]
    for x in leaves:
        x.requires_grad_()
    actual = compiled(*args)
    expected = program.run(name, *args, fuel=100000, **kwargs).value
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    if actual.is_floating_point():
        seed = torch.linspace(-1, 1, actual.numel(), dtype=actual.dtype)
        seed = seed.reshape_as(actual)
        torch.testing.assert_close(
            torch.autograd.grad(actual, leaves, seed),
            torch.autograd.grad(expected, leaves, seed),
            rtol=1e-8,
            atol=1e-9,
        )
    return actual


@pytest.mark.parametrize(
    "name",
    [
        "argument",
        "comprehended",
        "result",
        "nested",
        "operand",
        "mapped",
        "deep",
        "constant",
        "reduced",
        "traversed",
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_literal_is_a_tensor_term_wherever_one_stands(literals, name, dtype):
    x = torch.tensor([0.5, -2.0, 3.0], dtype=dtype)
    if dtype == torch.float32:
        assert literals.compile_tensor(name)(x).dtype == dtype
    else:
        agree(literals, name, (x,))


def test_a_literal_holds_the_written_entries_in_order(literals):
    x = torch.tensor([0.5, -2.0, 3.0], dtype=torch.float64)
    assert literals.compile_tensor("result")(x).tolist() == [
        [0.5, -2.0, 3.0],
        [1.0, 3.0, -0.5],
    ]
    assert literals.compile_tensor("deep")(x).tolist() == [
        [[0.5, last, 3.0], [-2.0, last, 3.0], [3.0, last, 3.0]] for last in (0.5, -2.0)
    ]


def test_integer_and_boolean_literals_keep_their_element_type(literals):
    x = torch.tensor([0.5, -2.0, 3.0], dtype=torch.float64)
    ks = torch.tensor([1, 2])
    whole = agree(literals, "integers", (x, ks))
    assert whole.tolist() == [[1, 7, 2**53 + 1], [2, 7, 2**53 + 1]]
    b = torch.tensor([False, True])
    assert agree(literals, "booleans", (x, b)).tolist() == [[False, True], [True, True]]
    assert agree(literals, "fixed", (x, ks)).tolist() == [3.0, -2.0, 0.5]


def test_a_literal_position_is_read_at_every_row(literals):
    x = torch.arange(6.0, dtype=torch.float64).reshape(2, 3)
    assert agree(literals, "columns", (x,)).tolist() == [1.0, 4.0]


def test_a_repeated_row_has_its_own_storage(literals):
    x = torch.tensor([0.5, -2.0, 3.0], dtype=torch.float64)
    rows = literals.compile_tensor("constant")(x)
    rows[0, 0, 0] = 9.0
    assert rows[0, 1, 0] == 0.5 and rows[1, 0, 0] == 0.5 and x[0] == 0.5


DROPPED = """
define entry(x : Real[Fin 3], ks : Int[Fin 2]) : Real[Fin 3] !{} =
    let pair = [x[ks[1]] * 2.0, x[1]]
    return for i : Fin 3. pair[1] * x[i]
"""


def test_an_entry_that_is_not_read_is_evaluated():
    program = loads(DROPPED)
    f = program.compile_tensor("entry")
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    torch.testing.assert_close(f(x, torch.tensor([0, 2])), 2 * x)
    outside = (x, torch.tensor([0, 3]))
    with pytest.raises(EvaluationError, match="^gather index is outside 3 slices$"):
        f(*outside)
    with pytest.raises(ExecutionFailure, match="gather index is outside 3 slices"):
        program.run("entry", *outside, fuel=1000)


def test_a_tensor_of_an_unsupported_entry_is_refused_at_its_line():
    program = loads(
        "define draws(x : Real[Fin 3]) : Real[Fin 2] !{} =\n"
        "    return [x[0], cos(x[1])]\n"
    )
    with pytest.raises(
        TensorCompileError, match=r"^<source>:1: draws: unsupported primitive cos$"
    ):
        program.compile_tensor("draws")


def test_the_literal_of_one_tensor_shares_no_storage_with_it(literals):
    x = torch.tensor([0.5, -2.0, 3.0], dtype=torch.float64)
    rows = literals.compile_tensor("row")(x)
    kept = literals.run("row", x, fuel=1000).value
    x[0] = 7.0
    assert rows.tolist() == kept.tolist() == [[0.5, -2.0, 3.0]]
    rows[0, 1] = 9.0
    assert x.tolist() == [7.0, -2.0, 3.0]


def test_a_repeated_constant_has_its_own_storage(literals):
    entries = literals.compile_tensor("filled")(torch.ones(3, dtype=torch.float64))
    entries[1] = 9.0
    assert entries.tolist() == [1.5, 9.0, 1.5]
