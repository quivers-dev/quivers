"""Log densities, their weights and handled programs in prepared tensor calls.

A compiled score is compared with the reference machine, given the same
differentiable backend, in value and derivative, and with a closed form.
"""

import math

import pytest
import torch

from quivers.continuous.tensor_backend import TensorBackend
from quivers.dsl import loads
from quivers.qiec import ExecutionFailure, run_named
from quivers.qiec._tensor_compile import (
    TensorCompileError,
    _Expr,
    _point,
    compile_tensor,
)
from quivers.qiec.elimination import rewrite
from quivers.qiec.evaluator import EvaluationError
from quivers.qiec.execution import parse_static_arguments
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.terms import LogDensity, WeightSum

SCORED = """
import std.weights as W

program symbols[n : Nat, v : Nat](logits : Real[Fin n, Fin v], active : Real[Fin n]) : n -> v
    observe y : n <- Categorical(logits=logits) [weights=active]
    return y
program noisy[n : Nat](loc : Real[Fin n], scale : Real) : n -> Real 1
    observe y : n <- Normal(loc=loc, scale=scale)
    return y

define weighed[n : Nat, v : Nat](logits : Real[Fin n, Fin v], mask : Real[Fin n], events : Int[Fin n]) : (Fin v)[Fin n] * LogWeight !{} =
    handle score with W.weigh in
        symbols[n,v](logits, mask, for i : Fin n. from_int[Fin v](events[i]))
define sequence[n : Nat, v : Nat](logits : Real[Fin n, Fin v], mask : Real[Fin n], events : Int[Fin n]) : Real !{} =
    let (y, w) <- weighed[n,v](logits, mask, events)
    return weight_value(w)
define partly[v : Nat](logits : Real[Fin 2, Fin v], w : Real[Fin 1], events : Int[Fin 2]) : Real !{} =
    sequence[2,v](logits, [1.0, w[0]], events)
define symbol[v : Nat](logits : Real[Fin v], id : Int) : Real !{} =
    let (y, w) <- weighed[1,v]([logits], [1.0], [id])
    return weight_value(w)
define aligned[n : Nat, v : Nat](logits : Real[Fin n, Fin v], target : Int[Fin n]) : Real[Fin n] !{} =
    let positions = for i : Fin n. int(i)
    traverse(positions, i -> row(i))
where
    define row(i : Int) : Real !{} =
        symbol[v](logits[i], target[i])
define batched[m : Nat, n : Nat, v : Nat](logits : Real[Fin m, Fin n, Fin v], mask : Real[Fin n], events : Int[Fin m, Fin n]) : Real[Fin m] !{} =
    let ids = for i : Fin m. int(i)
    traverse(ids, i -> sequence[n,v](logits[i], mask, events[i]))
define residuals[m : Nat, n : Nat](y : Real[Fin m, Fin n], loc : Real[Fin n], scale : Real[Fin m]) : Real[Fin m] !{} =
    let ids = for i : Fin m. int(i)
    traverse(ids, i -> one(i))
where
    define one(i : Int) : Real !{} =
        let (z, w) <- measured[n](loc, scale[i], y[i])
        return weight_value(w)
define measured[n : Nat](loc : Real[Fin n], scale : Real, y : Real[Fin n]) : Real[Fin n] * LogWeight !{} =
    handle score with W.weigh in
        noisy[n](loc, scale, y)
"""


@pytest.fixture(scope="module")
def scored():
    return loads(SCORED)


def logits(*shape):
    rng = torch.Generator().manual_seed(4111)
    return torch.randn(*shape, dtype=torch.float64, generator=rng)


def weighted(weight, density):
    """Total weighted densities, a zero weight absorbing the density it scales."""
    return (weight * torch.where(weight == 0, 0.0, density)).sum(-1)


def machine(program, name, static, args):
    """Run an entry on the reference machine with a differentiable backend.

    The machine computes in the dtype of the arguments, as the compiled call does.
    """
    module = program.qiec
    value = run_named(
        module,
        name,
        args,
        static_arguments=parse_static_arguments(module, name, static),
        distributions=TensorBackend(),
        numbers=NumberDomain.of(next(x for x in args if x.is_floating_point())),
    ).value
    assert isinstance(value, torch.Tensor)
    return value


def compare(program, name, static, args, closed=None):
    """Compare values and derivatives with the machine and a closed form."""
    leaves = [x.requires_grad_() for x in args if x.is_floating_point()]
    actual = program.compile_tensor(name, static_arguments=static)(*args)
    results = [machine(program, name, static, args)]
    if closed is not None:
        results.append(closed(*args))
    seed = torch.linspace(-1, 2, actual.numel(), dtype=actual.dtype).reshape_as(actual)
    given = torch.autograd.grad(actual, leaves, seed)
    for expected in results:
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
        torch.testing.assert_close(
            given, torch.autograd.grad(expected, leaves, seed), rtol=1e-8, atol=1e-9
        )
    return actual


@pytest.mark.parametrize("n, v", [(1, 3), (4, 3), (3, 3), (1, 1)])
def test_a_handled_program_scores_each_row_of_a_traversal(scored, n, v):
    ids = torch.arange(n) % v

    def closed(x, target):
        return x.log_softmax(-1).gather(1, target[:, None])[:, 0]

    compare(scored, "aligned", (f"n={n}", f"v={v}"), (logits(n, v), ids), closed)


@pytest.mark.parametrize("m, n, v", [(2, 4, 3), (3, 3, 3)])
def test_a_mapped_plate_keeps_its_rows_and_weights_apart(scored, m, n, v):
    mask = torch.linspace(0, 2, n, dtype=torch.float64)
    ids = (torch.arange(m * n) % v).reshape(m, n)

    def closed(x, weight, target):
        density = x.log_softmax(-1).gather(2, target[..., None])[..., 0]
        return weighted(weight, density)

    static = (f"m={m}", f"n={n}", f"v={v}")
    compare(scored, "batched", static, (logits(m, n, v), mask, ids), closed)


def test_a_scalar_score_is_a_prepared_result(scored):
    mask = torch.tensor([1.0, 0.0, 0.5], dtype=torch.float64)

    def closed(x, weight, target):
        return weighted(weight, x.log_softmax(-1)[torch.arange(3), target])

    args = (logits(3, 4), mask, torch.tensor([3, 0, 2]))
    compare(scored, "sequence", ("n=3", "v=4"), args, closed)


@pytest.mark.parametrize("m, n", [(2, 3), (3, 3)])
def test_a_shared_parameter_of_a_mapped_plate_keeps_its_axis(scored, m, n):
    y, loc = logits(m, n), torch.linspace(-1, 1, n, dtype=torch.float64)
    scale = torch.arange(1.0, m + 1, dtype=torch.float64)

    def closed(points, mean, spread):
        wide = spread[:, None]
        density = -((points - mean) ** 2) / (2 * wide**2) - wide.log()
        return (density - 0.5 * math.log(2 * math.pi)).sum(-1)

    compare(scored, "residuals", (f"m={m}", f"n={n}"), (y, loc, scale), closed)


def test_a_compiled_score_refuses_what_the_machine_refuses(scored):
    x = logits(2, 3)
    weights = torch.tensor([1.0, 1.0], dtype=torch.float64)
    negative = torch.tensor([1.0, -1.0], dtype=torch.float64)
    ids = torch.tensor([0, 1])
    cases = [
        ("aligned", ("n=2", "v=3"), (x, torch.tensor([0, 3]))),
        ("aligned", ("n=2", "v=3"), (x, torch.tensor([0, -1]))),
        ("sequence", ("n=2", "v=3"), (x, negative, ids)),
        ("sequence", ("n=2", "v=3"), (x, weights * torch.inf, ids)),
        ("residuals", ("m=2", "n=3"), (x, x[0], negative)),
    ]
    reasons = (
        "a position is outside Fin 3, whose positions are 0 to 2",
        "a position is outside Fin 3, whose positions are 0 to 2",
        "observation weights must be finite and nonnegative real values",
        "observation weights must be finite and nonnegative real values",
        "Normal",
    )
    for (name, static, args), reason in zip(cases, reasons, strict=True):
        compiled = scored.compile_tensor(name, static_arguments=static)
        with pytest.raises((EvaluationError, ValueError)) as refused:
            compiled(*args)
        with pytest.raises(ExecutionFailure) as failure:
            machine(scored, name, static, args)
        assert reason in str(refused.value)
        # The machine adds the operation that failed before the same reason.
        assert str(refused.value) in str(failure.value)


TERMS = """
define category(x : Real[Fin 4], id : Int[Fin 2]) : Real[Fin 2] !{} =
    return for i : Fin 2. weight_value(log_prob(Categorical(logits=x), id[i]))
define normal(x : Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. weight_value(log_prob(Normal(loc=x[0], scale=2.0), x[i]))
define gamma(x : Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. weight_value(log_prob(Gamma(concentration=exp(x[i]), rate=3.0), exp(x[1])))
define dirichlet(x : Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. weight_value(log_prob(Dirichlet(concentration=for j : Fin 4. exp(x[j] * x[i])), [0.1, 0.2, 0.3, 0.4]))
define factor(a : Real) : Sampleable[Real[Fin 2, Fin 2]] !{} =
    return LKJCholesky(concentration=a)
define sized(x : Real[Fin 4]) : Real[Fin 4] !{} =
    let ids = for i : Fin 4. int(i)
    traverse(ids, i -> one(i))
where
    define one(i : Int) : Real !{} =
        let law <- factor(exp(x[i]))
        return weight_value(log_prob(law, [[1.0, 0.0], [0.6, 0.8]]))
define constant(x : Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. x[i] + weight_value(weight(1.5))
define wrapped(x : Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. weight_value(weight(x[i] * x[i]))
define checked(x : Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. observation_weight(exp(x[i])) * x[0]
define scaled(x : Real[Fin 4], w : Real[Fin 4], b : Bool[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. weight_value(scale_weight(select(b[i], x[i], 0.0), weight(w[i])))
define doubled(x : Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. weight_value(scale_weight(observation_weight(2.0), weight(x[i])))
define negative(x : Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. weight_value(scale_weight(observation_weight(-1.0), weight(x[i])))
define fractional(x : Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. weight_value(scale_weight(observation_weight(0.25), weight(x[i])))
define large(x : Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. weight_value(scale_weight(observation_weight(1e39), weight(x[i])))
define overflowing(x : Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. weight_value(scale_weight(observation_weight(exp(1000.0)), weight(x[i])))
define undefined(x : Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. weight_value(scale_weight(observation_weight(0.0 * exp(1000.0)), weight(x[i])))
define halved(x : Real[Fin 4]) : Real[Fin 4] !{} =
    return for i : Fin 4. weight_value(scale_weight(0.5, weight(x[i])))
"""


@pytest.fixture(scope="module")
def terms():
    return loads(TERMS)


@pytest.mark.parametrize("name", ["normal", "gamma", "dirichlet", "sized"])
def test_the_density_of_a_registered_family_is_scored(terms, name):
    x = torch.tensor([0.3, -0.7, 1.1, 0.2], dtype=torch.float64)
    compare(terms, name, (), (x,))


def test_a_weight_computed_beside_a_constant_one_scales_its_row(scored):
    x, ids = logits(2, 3), torch.tensor([2, 0])
    w = torch.tensor([0.25], dtype=torch.float64)

    def closed(x, w, ids):
        """The log mass of the first row and the weighted one of the second."""
        rows = x.log_softmax(-1)
        return rows[0, ids[0]] + w[0] * rows[1, ids[1]]

    compare(scored, "partly", ("v=3",), (x, w, ids), closed)


def test_a_density_totals_the_axes_it_does_not_keep(scored):
    """One total over a plate equals the sum of the densities it keeps apart."""

    def total(_node: object, item: object) -> object:
        """Replace a sum of kept densities by the total density."""
        if isinstance(item, WeightSum) and isinstance(item.value, LogDensity):
            return item.value.with_(batch=())
        return item

    y = logits(2, 3)
    loc = torch.tensor([0.1, 0.4, -0.3], dtype=torch.float64)
    scale = torch.tensor([0.5, 1.5], dtype=torch.float64)
    module = rewrite(scored.qiec, total)
    assert module != scored.qiec
    given = compile_tensor(module, "residuals", ("m=2", "n=3"))
    expected = torch.distributions.Normal(loc, scale[:, None]).log_prob(y).sum(-1)
    torch.testing.assert_close(given(y, loc, scale), expected, rtol=1e-9, atol=1e-10)


FILLED = """
import std.weights as W

program mixed[m : Nat, n : Nat](a : Real) : m -> Real 1
    observe y : m <- Dirichlet(concentration=a) [over=n]
    return a

define weighed[m : Nat, n : Nat](a : Real, y : Real[Fin m, Fin n]) : Real * LogWeight !{} =
    handle score with W.weigh in
        mixed[m,n](a, y)
define filled[k : Nat, m : Nat, n : Nat](a : Real[Fin k], y : Real[Fin m, Fin n]) : Real[Fin k] !{} =
    let ids = for i : Fin k. int(i)
    traverse(ids, i -> one(i))
where
    define one(i : Int) : Real !{} =
        let (z, w) <- weighed[m,n](a[i], y)
        return weight_value(w)
"""


def test_a_scalar_fills_a_tensor_parameter_of_a_density():
    a = torch.tensor([0.5, 1.5, 3.0], dtype=torch.float64)
    y = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]], dtype=torch.float64)

    def closed(a, y):
        """The symmetric Dirichlet density of two rows of four."""
        kernel = (a - 1) * y.log().sum()
        return kernel + 2 * (torch.lgamma(4 * a) - 4 * torch.lgamma(a))

    compare(loads(FILLED), "filled", ("k=3", "m=2", "n=4"), (a, y), closed)


def test_a_class_probability_is_scored_at_each_position(terms):
    x = torch.tensor([0.3, -0.7, 1.1, 0.2], dtype=torch.float64)
    ids = torch.tensor([2, 0])
    compare(terms, "category", (), (x, ids), lambda x, k: x.log_softmax(-1)[k])


@pytest.mark.parametrize(
    "name, closed",
    [
        ("constant", lambda x: x + 1.5),
        ("wrapped", lambda x: x * x),
        ("checked", lambda x: x.exp() * x[0]),
        ("doubled", lambda x: 2 * x),
        ("halved", lambda x: 0.5 * x),
        ("fractional", lambda x: 0.25 * x),
        ("large", lambda x: 1e39 * x),
    ],
)
def test_a_log_weight_primitive_keeps_its_value(terms, name, closed):
    x = torch.tensor([0.3, -0.7, 1.1, 0.2], dtype=torch.float64)
    compare(terms, name, (), (x,), closed)


@pytest.mark.parametrize(
    "name, dtype",
    [
        ("negative", torch.float64),
        ("large", torch.float32),
        ("overflowing", torch.float64),
        ("undefined", torch.float64),
    ],
)
def test_a_constant_weight_outside_the_domain_is_refused(terms, name, dtype):
    x = torch.ones(4, dtype=dtype)
    with pytest.raises(ValueError, match="finite and nonnegative") as refused:
        terms.compile_tensor(name)(x)
    with pytest.raises(ExecutionFailure) as failure:
        machine(terms, name, (), (x,))
    assert str(refused.value) in str(failure.value)


@pytest.mark.parametrize("number", [-1.0, 0.5, 2.0**11 + 1, math.inf, math.nan])
def test_a_constant_weight_that_is_no_small_whole_number_keeps_its_check(number):
    entry = _Expr("literal", (), number=number)
    assert _point("observation_weight", (), (entry,)).op == "observation_weight"


def test_a_zero_coefficient_absorbs_an_infinite_weight(terms):
    x = torch.tensor([0.3, 0.7, 1.1, 0.2], dtype=torch.float64)
    keep = torch.tensor([True, False, True, False])
    weights = torch.tensor([2.0, -torch.inf, -1.0, -torch.inf], dtype=torch.float64)
    scores = terms.compile_tensor("scaled")(x, weights, keep)
    torch.testing.assert_close(scores, x.new_tensor([0.6, 0.0, -1.1, 0.0]))
    torch.testing.assert_close(scores, machine(terms, "scaled", (), (x, weights, keep)))


STRICT = """
define both(x : Real[Fin 3], ks : Int[Fin 2]) : Real[Fin 2] * Real[Fin 3] !{} =
    let a = for j : Fin 2. x[ks[j]]
    let b = x + x
    return (a, b)
define dropped(x : Real[Fin 3], ks : Int[Fin 2]) : Real[Fin 3] !{} =
    let (a, b) <- both(x, ks)
    return b
"""


def test_a_dropped_component_of_a_product_is_evaluated():
    program = loads(STRICT)
    f = program.compile_tensor("dropped")
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    torch.testing.assert_close(f(x, torch.tensor([0, 2])), 2 * x)
    outside = (x, torch.tensor([0, 3]))
    with pytest.raises((IndexError, RuntimeError)):
        f(*outside)
    with pytest.raises(ExecutionFailure):
        program.run("dropped", *outside, fuel=1000)


def test_a_dropped_computed_binding_is_refused():
    program = loads(
        "define g(x : Real[Fin 3]) : Real[Fin 3] !{} =\n"
        "    let y = x[0]\n"
        "    return for i : Fin 3. x[i] + 1.0\n"
    )
    with pytest.raises(TensorCompileError, match="unused strict"):
        program.compile_tensor("g")
