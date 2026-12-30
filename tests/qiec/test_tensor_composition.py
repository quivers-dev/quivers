"""Prepared tensor entries used by the language model packages."""

import math
import re

import pytest
import torch

from quivers.dsl import loads
from quivers.inference import trace
from quivers.qiec import _tensor_compile
from quivers.qiec._tensor_compile import TensorCompileError
from quivers.qiec.evaluator import RuntimeRecord


GUARDS = """
define sum_reduction(positions : Real[Fin 3], position : Real[Fin 1]) : Real[Fin 1] !{} =
    return for j : Fin 1. sum(positions)

define comparison_guard(positions : Real[Fin 3], position : Real[Fin 1]) : Real[Fin 3] !{} =
    return select(positions[0] < 2.0, positions, positions * 2.0)

define amax_guard(positions : Real[Fin 3], position : Real[Fin 1]) : Real[Fin 3] !{} =
    let latest = amax(for i : Fin 3. positions[i])
    return select(latest < 2.0, positions, positions * 2.0)

define unguarded(positions : Real[Fin 3], position : Real[Fin 1]) : Real[Fin 3] !{} =
    return positions * 2.0

define append(positions : Real[Fin 3], position : Real[Fin 1]) : Real[Fin 3] !{} =
    return select(amax(positions) < position[0], positions + position[0], positions)
"""


@pytest.mark.parametrize("value", [0.0, 1.0, 2.0, 3.0])
def test_prepared_guards_agree_at_and_around_ties(value):
    p = loads(GUARDS)
    x = torch.tensor([value, 1.0, 1.0], dtype=torch.float64, requires_grad=True)
    pos = x.new_tensor([2.0])
    for name in (
        "sum_reduction",
        "comparison_guard",
        "amax_guard",
        "unguarded",
        "append",
    ):
        y = p.compile_tensor(name)(x, pos)
        torch.testing.assert_close(y, p.run(name, x, pos).value)
    if value >= 2:
        torch.testing.assert_close(y, x)


@pytest.mark.parametrize("op", ["sum", "prod", "amax", "amin"])
@pytest.mark.parametrize("body", ["x", "for i : Fin 3. x[i]"])
def test_static_reductions_preserve_reverse_mode(op, body):
    p = loads(f"""
define reduce(x : Real[Fin 3]) : Real[Fin 2] !{{}} =
    return for j : Fin 2. {op}({body})
""")
    x = torch.tensor([0.0, 2.0, 2.0], dtype=torch.float64, requires_grad=True)
    y = p.compile_tensor("reduce")(x)
    reference = p.run("reduce", x).value
    assert isinstance(y, torch.Tensor) and isinstance(reference, torch.Tensor)
    torch.testing.assert_close(y, reference)
    torch.testing.assert_close(
        torch.autograd.grad(y.sum(), x), torch.autograd.grad(reference.sum(), x)
    )


RECORDS = """
family A : Type = {gain : Real[Fin 2], up : Real[Fin 2, Fin 2]}
family B : Type = {left : A, right : A}

define f(p : B, x : Real[Fin 1, Fin 2]) : Real[Fin 1, Fin 2] !{} =
    return matmul(x, p.left.up) + matmul(x, p.right.up)

define h(p : A, x : Real[Fin 1, Fin 2]) : Real[Fin 1, Fin 2] !{} =
    return matmul(x, p.up)

define g(a : Real[Fin 2, Fin 2], gain : Real[Fin 2], x : Real[Fin 1, Fin 2]) : Real[Fin 1, Fin 2] !{} =
    let q : A = {gain = gain, up = a}
    h(q, x)

define n(a : Real[Fin 2, Fin 2], gain : Real[Fin 2], x : Real[Fin 1, Fin 2]) : Real[Fin 1, Fin 2] !{} =
    let q : A = {gain = gain, up = a}
    let p : B = {left = q, right = q}
    f(p, x)
"""


def test_nested_record_inputs_and_intermediates():
    p = loads(RECORDS)
    a = torch.eye(2, dtype=torch.float64, requires_grad=True)
    x = torch.tensor([[2.0, -3.0]], dtype=a.dtype, requires_grad=True)
    gain = x[0].detach()
    q = {"up": a, "gain": gain}
    record = RuntimeRecord(labels=("gain", "up"), values=(gain, a))
    pair = RuntimeRecord(labels=("left", "right"), values=(record, record))
    for name, inputs, machine in (
        ("f", ({"right": q, "left": q}, x), (pair, x)),
        ("h", (q, x), (record, x)),
        ("g", (a, gain, x), (a, gain, x)),
        ("n", (a, gain, x), (a, gain, x)),
    ):
        y = p.compile_tensor(name)(*inputs)
        reference = p.run(name, *machine).value
        assert isinstance(y, torch.Tensor) and isinstance(reference, torch.Tensor)
        torch.testing.assert_close(y, reference)
        torch.testing.assert_close(
            torch.autograd.grad(y.sum(), (a, x)),
            torch.autograd.grad(reference.sum(), (a, x)),
        )
    f = p.compile_tensor("f")
    for bad, field in (({"up": a}, "gain"), ({**q, "bias": a}, "bias")):
        with pytest.raises(TypeError, match=rf"<source>:\d+: f.*p.right.*{field}"):
            f({"left": q, "right": bad}, x)


FUNCTIONS = """
family Rows : Type = Real[Fin 1, Fin 2]

define branch(w : Real[Fin 2, Fin 2], x : Rows) : Rows !{} =
    return relu(matmul(x, w))

define sum_rows(x : Rows, u : Rows) : Rows !{} =
    return x + u

define residual[P : Type, X : Type](inner : P * X -> X !{}, combine : X * X -> X !{}, p : P, x : X) : X !{} =
    let u <- inner(p, x)
    combine(x, u)

define top_functions(w : Real[Fin 2, Fin 2], x : Rows) : Rows !{} =
    residual[Real[Fin 2, Fin 2], Rows](branch, sum_rows, w, x)

define local_functions(w : Real[Fin 2, Fin 2], x : Rows) : Rows !{} =
    residual[Real[Fin 2, Fin 2], Rows](inner, plus, w, x)
where
    define inner(q : Real[Fin 2, Fin 2], r : Rows) : Rows !{} =
        branch(q, r)
    define plus(r : Rows, u : Rows) : Rows !{} =
        sum_rows(r, u)

define first_order(w : Real[Fin 2, Fin 2], x : Rows) : Rows !{} =
    let u <- branch(w, x)
    sum_rows(x, u)
"""


def test_statically_known_functions_use_the_checked_specialization():
    p = loads(FUNCTIONS)
    w = torch.tensor([[1.0, 2.0], [0.0, 3.0]], dtype=torch.float64, requires_grad=True)
    x = torch.tensor([[-1.0, 2.0]], dtype=w.dtype, requires_grad=True)
    for name in ("first_order", "local_functions", "top_functions"):
        reference = p.run(name, w, x).value
        y = p.compile_tensor(name)(w, x)
        assert isinstance(y, torch.Tensor) and isinstance(reference, torch.Tensor)
        torch.testing.assert_close(y, reference)
        torch.testing.assert_close(
            torch.autograd.grad(y.sum(), (w, x)),
            torch.autograd.grad(reference.sum(), (w, x)),
        )


def test_dynamic_function_selection_is_located():
    p = loads("""
family Row : Type = Real[Fin 2]

define choose(x : Row) : (Row -> Row !{}) !{} =
    if x[0] > 0.0 then
        return a -> a + a
    else
        return a -> a * a

define dispatch(x : Row) : Row !{} =
    let f <- choose(x)
    f(x)
""")
    with pytest.raises(TensorCompileError, match=r"<source>:\d+: dispatch") as reason:
        p.compile_tensor("dispatch")
    assert "Lambda" not in str(reason.value)
    assert "LetRec" not in str(reason.value)


def test_nontensor_record_leaf_is_located():
    p = loads("""
family Row : Type = Real[Fin 2]
family Params : Type = {gain : Row, transform : Row -> Row !{}}

define use(p : Params, x : Row) : Row !{} =
    return x * p.gain
""")
    with pytest.raises(TensorCompileError, match=r"<source>:\d+: use.*p.transform"):
        p.compile_tensor("use")


SCORES = """
define pairs(q : Real[Fin I, Fin D], k : Real[Fin J, Fin D]) : Real[Fin I, Fin J OUT] !{} =
    return for i : Fin I. for j : Fin J. APPLY<for d : Fin D. q[i, d] * k[j, d]>

define scaled(a : Real[Fin I], k : Real[Fin J, Fin D]) : Real[Fin I, Fin J OUT] !{} =
    return for i : Fin I. for j : Fin J. APPLY<for d : Fin D. a[i] * k[j, d]>

define chosen(q : Real[Fin I, Fin D], k : Real[Fin J, Fin D]) : Real[Fin I, Fin J OUT] !{} =
    return for i : Fin I. for j : Fin J. APPLY<for d : Fin D. select(q[i, d] > k[j, d], q[i, d], k[j, d])>

define heads(q : Real[Fin H, Fin I, Fin D], k : Real[Fin H, Fin J, Fin D], c : Real[Fin D]) : Real[Fin H, Fin I, Fin J OUT] !{} =
    return for h : Fin H. for i : Fin I. for j : Fin J. APPLY<for d : Fin D. (q[h, i, d] - k[h, j, d]) * c[d]>

define grid(q : Real[Fin I, Fin D], k : Real[Fin H, Fin J, Fin D]) : Real[Fin I, Fin H, Fin J OUT] !{} =
    return for i : Fin I. for h : Fin H. for j : Fin J. APPLY<for d : Fin D. q[i, d] * k[h, j, d]>
"""


def root_mean_square(row):
    """Divide a row by its regularized root mean square."""
    return row / torch.sqrt((row * row).mean() + 0.5)


# Every operation on a row that survives an outer mapped axis: its source on
# a row ROW, whether it returns a scalar, and its value on one row.
ROW_OPERATIONS = {
    "sum": ("sum(ROW)", True, torch.sum),
    "mean": ("mean(ROW)", True, torch.mean),
    "prod": ("prod(ROW)", True, torch.prod),
    "amax": ("amax(ROW)", True, torch.amax),
    "amin": ("amin(ROW)", True, torch.amin),
    "sum_axis": ("sum(ROW, axis=0)", True, torch.sum),
    "softmax_axis": (
        "softmax(ROW, axis=0)",
        False,
        lambda row: torch.softmax(row, -1),
    ),
    "normalize": (
        "(ROW) / sqrt(mean((ROW) * (ROW)) + 0.5)",
        False,
        root_mean_square,
    ),
}

# Distinct extents make a misplaced axis a shape error. Equal extents, and
# extents of one, make it a wrong value or a wrong result shape.
EXTENTS = [(2, 3, 5, 7), (7, 5, 3, 2), (3, 3, 3, 3), (1, 1, 1, 3)]


def at_extents(source, extents):
    """Write four concrete extents into a source."""
    for name, n in zip("HIJD", extents, strict=True):
        for form in (f"Fin {name}", f"FinSet {name}", f": Real {name}\n"):
            source = source.replace(form, form.replace(f" {name}", f" {n}"))
    return source


def stacked(rows, value):
    """Apply a function to each leading slice and stack the results."""
    return torch.stack([value(row) for row in rows])


@pytest.mark.parametrize("extents", EXTENTS)
@pytest.mark.parametrize("op", ROW_OPERATIONS)
def test_mapped_operands_keep_their_axes_in_every_row_operation(op, extents):
    written, scalar, apply = ROW_OPERATIONS[op]
    source = re.sub(
        "APPLY<(.*)>", lambda body: written.replace("ROW", body[1]), SCORES
    ).replace(" OUT", "" if scalar else ", Fin D")
    p = loads(at_extents(source, extents))
    h, i, j, d = extents
    rng = torch.Generator().manual_seed(23)

    def draw(*shape):
        return torch.randn(*shape, dtype=torch.float64, generator=rng).requires_grad_()

    q, k, a, c = draw(h, i, d), draw(h, j, d), draw(i), draw(d)
    cases = {
        "pairs": (
            (q[0], k[0]),
            lambda q, k: stacked(q, lambda x: stacked(k, lambda y: apply(x * y))),
        ),
        "scaled": (
            (a, k[0]),
            lambda a, k: stacked(a, lambda x: stacked(k, lambda y: apply(x * y))),
        ),
        "chosen": (
            (q[0], k[0]),
            lambda q, k: stacked(
                q, lambda x: stacked(k, lambda y: apply(torch.where(x > y, x, y)))
            ),
        ),
        "heads": (
            (q, k, c),
            lambda q, k, c: torch.stack(
                [
                    stacked(xs, lambda x: stacked(ys, lambda y: apply((x - y) * c)))
                    for xs, ys in zip(q, k, strict=True)
                ]
            ),
        ),
        "grid": (
            (q[0], k),
            lambda q, k: stacked(
                q,
                lambda x: stacked(k, lambda ys: stacked(ys, lambda y: apply(x * y))),
            ),
        ),
    }
    for name, (args, direct) in cases.items():
        want = direct(*args)
        cotangent = torch.randn(want.shape, dtype=want.dtype, generator=rng)
        slopes = torch.autograd.grad(want, args, cotangent, retain_graph=True)
        # A run with fuel takes every step of the machine. A run without it
        # may replace pure steps by one tensor region.
        for value in (
            p.run(name, *args).value,
            p.run(name, *args, fuel=1_000_000).value,
            p.compile_tensor(name)(*args),
        ):
            assert isinstance(value, torch.Tensor)
            torch.testing.assert_close(value, want)
            got = torch.autograd.grad(value, args, cotangent, retain_graph=True)
            for have, slope in zip(got, slopes, strict=True):
                torch.testing.assert_close(have, slope)


def test_an_operand_that_does_not_end_the_slice_shape_is_refused():
    expr = _tensor_compile._Expr
    axis = expr("axis", (), number=2)
    q = expr("gather", (3,), (expr("parameter", (2, 3)), axis))
    k = expr("parameter", (3, 5))
    product = expr("mul_real", (3, 5), (q, k))
    with pytest.raises(TensorCompileError, match=r"\(3,\).*\(3, 5\)"):
        _tensor_compile._lift(axis, product)


SCORED = """
object Query : FinSet I
object Key : FinSet J
object Width : FinSet D
object Row : Real I

program scored : Unit -> Row
    let q : Query <- sample Normal(loc=0.0, scale=1.0) [over=Width, iid_over=Query]
    let k : Key <- sample Normal(loc=0.0, scale=1.0) [over=Width, iid_over=Key]
    let s = factor i : Query, j : Key in 0.5 * RED(factor d : Width in q[i, d] * k[j, d])
    observe y : Query <- Categorical(logits=s)
    let r = factor i : Query in s[i, 0]
    return r

export scored
"""


@pytest.mark.parametrize("extents", EXTENTS)
@pytest.mark.parametrize("op", ["sum", "mean", "prod", "amax", "amin"])
def test_machine_and_compiled_program_score_the_written_density(op, extents):
    p = loads(at_extents(SCORED.replace("RED", op), extents))
    _, i, j, d = extents
    rng = torch.Generator().manual_seed(29)
    q = torch.randn(i, d, dtype=torch.float64, generator=rng)
    k = torch.randn(j, d, dtype=torch.float64, generator=rng)
    y = torch.randint(j, (i,), generator=rng)
    drawn = torch.cat((q, k))
    expected = -0.5 * float((drawn**2).sum() + drawn.numel() * math.log(2 * math.pi))
    for row, t in zip(q, y.tolist(), strict=True):
        s = torch.stack([0.5 * getattr(row * other, op)() for other in k])
        expected += float(s[t] - s.logsumexp(0))
    sites = {
        name: tuple(tuple(map(float, row)) for row in value)
        for name, value in (("q", q), ("k", k))
    }
    for fuel in (None, 1_000_000):
        run = p.run("scored", data={"y": tuple(y.tolist())}, sites=sites, fuel=fuel)
        assert run.log_joint is not None
        assert float(run.log_joint) == pytest.approx(expected, rel=1e-12)
    recorded = trace(
        p.morphism,
        torch.zeros(1, 1, dtype=torch.float64),
        observations={"y": y, "q": q[None], "k": k[None]},
    )
    assert recorded.log_joint is not None
    assert float(recorded.log_joint) == pytest.approx(expected, rel=1e-6)
