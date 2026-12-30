"""Axis arguments, order statistics, indexing, and compaction in QVR source.

Each builtin is checked and run on the reference machine against an
independent ``numpy`` or ``torch`` oracle, along every axis of a rank
three tensor where it takes one. Program lets that call the builtins run
on the compiled runtime with one and with two runs and are held to the
same oracle, and the compiled joint's gradient to the oracle's. The
checked terms are pinned: a call without an axis keeps the term it had,
and ``axis=0`` and ``axis=-3`` of a rank three tensor are one term. Data
checks abort with their codes on both runtimes, and every static refusal
names the builtin as written.
"""

from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.distributions as D

from quivers.continuous.programs import MonadicProgram
from quivers.core.exact import RationalTensor
from quivers.dsl import loads
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.effects.forward_plan import ForwardPlan, compiled_forward
from quivers.inference import trace
from quivers.qiec.entries import HostValue
from quivers.qiec.execution import ExecutionFailure
from quivers.qiec.tensor_kernels import KernelAbort
from quivers.qiec.numbers import NumberDomain

_SHAPE = (2, 3, 4)
_CUBE = np.random.default_rng(7).normal(size=_SHAPE)
_CUBE_TYPE = "Real[Fin 2, Fin 3, Fin 4]"


def _nested(value: np.ndarray) -> HostValue:
    """A host value of an array, nested tuples of floats.

    Parameters
    ----------
    value : np.ndarray
        The array.

    Returns
    -------
    HostValue
        Its entries as nested tuples.
    """
    if value.ndim == 0:
        return float(value)
    return tuple(_nested(entry) for entry in value)


def _indices(value: np.ndarray) -> HostValue:
    """A host value of an integer array, nested tuples of ints.

    Parameters
    ----------
    value : np.ndarray
        The array.

    Returns
    -------
    HostValue
        Its entries as nested tuples.
    """
    if value.ndim == 0:
        return int(value)
    return tuple(_indices(entry) for entry in value)


def _type(element: str, shape: tuple[int, ...]) -> str:
    """The QVR tensor type of a shape.

    Parameters
    ----------
    element : str
        The element type.
    shape : tuple[int, ...]
        The extents.

    Returns
    -------
    str
        ``element`` over ``Fin`` axes, or ``element`` for a scalar.
    """
    if not shape:
        return element
    return f"{element}[{', '.join(f'Fin {extent}' for extent in shape)}]"


def _run(
    body: str, result: str, *arguments: HostValue, params: str = ""
) -> torch.Tensor:
    """Run one returned expression on the reference machine.

    Parameters
    ----------
    body : str
        The returned expression, over ``x`` and any ``params``.
    result : str
        The result type.
    *arguments : HostValue
        The arguments, ``x`` first.
    params : str
        Further parameters after ``x``, with their types.

    Returns
    -------
    torch.Tensor
        The value.
    """
    extra = f", {params}" if params else ""
    source = (
        f"define f(x : {_CUBE_TYPE}{extra}) : {result} !{{}} =\n"
        f"    return {body}\n"
        "export f\n"
    )
    value = loads(source).run("f", *arguments).value
    return torch.as_tensor(value)


def _without(shape: tuple[int, ...], axis: int) -> tuple[int, ...]:
    return tuple(
        extent for position, extent in enumerate(shape) if position != axis % len(shape)
    )


_REDUCTIONS = {
    "sum": np.sum,
    "prod": np.prod,
    "mean": np.mean,
    "max": np.max,
    "min": np.min,
    "amax": np.max,
    "amin": np.min,
    "median": np.median,
    "var": lambda value, axis: np.var(value, axis=axis, ddof=1),
    "std": lambda value, axis: np.std(value, axis=axis, ddof=1),
}


@pytest.mark.parametrize("axis", [0, 1, 2, -1, -2, -3])
@pytest.mark.parametrize("name", sorted(_REDUCTIONS))
def test_reductions_along_every_axis_match_numpy(name: str, axis: int) -> None:
    result = _type("Real", _without(_SHAPE, axis))
    value = _run(f"{name}(x, axis={axis})", result, _nested(_CUBE))
    expected = _REDUCTIONS[name](_CUBE, axis=axis)
    np.testing.assert_allclose(value.numpy(), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_logsumexp_and_argmax_along_an_axis(axis: int) -> None:
    from_scipy = np.log(np.sum(np.exp(_CUBE), axis=axis))
    value = _run(
        f"logsumexp(x, axis={axis})",
        _type("Real", _without(_SHAPE, axis)),
        _nested(_CUBE),
    )
    np.testing.assert_allclose(value.numpy(), from_scipy, rtol=1e-12)
    for name, oracle in (("argmax", np.argmax), ("argmin", np.argmin)):
        positions = _run(
            f"int({name}(x, axis={axis}))",
            _type("Int", _without(_SHAPE, axis)),
            _nested(_CUBE),
        )
        np.testing.assert_array_equal(positions.numpy(), oracle(_CUBE, axis=axis))


_SCANS = {
    "cumsum": np.cumsum,
    "cumprod": np.cumprod,
    "cummax": np.maximum.accumulate,
    "cummin": np.minimum.accumulate,
    "flip": np.flip,
    "sort": np.sort,
    "softmax": lambda value, axis: (
        np.exp(value) / np.exp(value).sum(axis, keepdims=True)
    ),
    "softmin": lambda value, axis: (
        np.exp(-value) / np.exp(-value).sum(axis, keepdims=True)
    ),
    "log_softmax": lambda value, axis: (
        value - np.log(np.exp(value).sum(axis, keepdims=True))
    ),
}


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("name", sorted(_SCANS))
def test_shape_keeping_operations_along_every_axis_match_numpy(
    name: str, axis: int
) -> None:
    value = _run(f"{name}(x, axis={axis})", _CUBE_TYPE, _nested(_CUBE))
    np.testing.assert_allclose(
        value.numpy(), _SCANS[name](_CUBE, axis=axis), rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_argsort_and_descending_sort_are_stable(axis: int) -> None:
    ties = np.round(_CUBE)
    order = _run(f"int(argsort(x, axis={axis}))", _type("Int", _SHAPE), _nested(ties))
    np.testing.assert_array_equal(
        order.numpy(), np.argsort(ties, axis=axis, kind="stable")
    )
    down = _run(
        f"int(argsort(x, axis={axis}, descending=true))",
        _type("Int", _SHAPE),
        _nested(ties),
    )
    # Descending and stable: equal entries keep their order, which the
    # stable ascending sort of the negation states.
    np.testing.assert_array_equal(
        down.numpy(), np.argsort(-ties, axis=axis, kind="stable")
    )


def test_quantile_matches_numpy_linear_interpolation() -> None:
    value = _run("quantile(x, 0.3, axis=1)", "Real[Fin 2, Fin 4]", _nested(_CUBE))
    np.testing.assert_allclose(
        value.numpy(), np.quantile(_CUBE, 0.3, axis=1), rtol=1e-12
    )
    levels = (0.0, 0.25, 0.9)
    many = _run(
        "quantile(x, q, axis=2)",
        "Real[Fin 2, Fin 3, Fin 3]",
        _nested(_CUBE),
        levels,
        params="q : Real[Fin 3]",
    )
    expected = np.moveaxis(np.quantile(_CUBE, levels, axis=2), 0, -1)
    np.testing.assert_allclose(many.numpy(), expected, rtol=1e-12)


def test_topk_keeps_the_extremes_in_order() -> None:
    values = _run(
        "topk(x, k=2, axis=1).values", "Real[Fin 2, Fin 2, Fin 4]", _nested(_CUBE)
    )
    np.testing.assert_allclose(values.numpy(), -np.sort(-_CUBE, axis=1)[:, :2, :])
    indices = _run(
        "int(topk(x, k=3, largest=false).indices)",
        "Int[Fin 2, Fin 3, Fin 3]",
        _nested(_CUBE),
    )
    np.testing.assert_array_equal(
        indices.numpy(), np.argsort(_CUBE, axis=-1, kind="stable")[..., :3]
    )


def test_gather_and_scatter_add_match_numpy() -> None:
    index = np.random.default_rng(3).integers(0, 3, size=(2, 5, 4))
    taken = _run(
        "gather(x, i, axis=1)",
        "Real[Fin 2, Fin 5, Fin 4]",
        _nested(_CUBE),
        _indices(index),
        params="i : Int[Fin 2, Fin 5, Fin 4]",
    )
    np.testing.assert_allclose(taken.numpy(), np.take_along_axis(_CUBE, index, axis=1))
    added = _run(
        "scatter_add(x, i, v, axis=1)",
        _CUBE_TYPE,
        _nested(_CUBE),
        _indices(index),
        _nested(np.ones((2, 5, 4))),
        params="i : Int[Fin 2, Fin 5, Fin 4], v : Real[Fin 2, Fin 5, Fin 4]",
    )
    expected = _CUBE.copy()
    for a, b, c in itertools.product(range(2), range(5), range(4)):
        expected[a, index[a, b, c], c] += 1.0
    np.testing.assert_allclose(added.numpy(), expected)


@pytest.mark.parametrize("name", ["sum", "max", "min"])
def test_segment_reductions_match_a_loop(name: str) -> None:
    ids = (2, 0, 2, 0)
    value = _run(
        f"segment_{name}(x, s, count=3, axis=2)",
        "Real[Fin 2, Fin 3, Fin 3]",
        _nested(_CUBE),
        ids,
        params="s : Int[Fin 4]",
    )
    combine = {"sum": np.sum, "max": np.max, "min": np.min}[name]
    empty = {"sum": 0.0, "max": -np.inf, "min": np.inf}[name]
    expected = np.stack(
        [
            combine(_CUBE[..., [p for p, i in enumerate(ids) if i == segment]], axis=-1)
            if segment in ids
            else np.full(_SHAPE[:2], empty)
            for segment in range(3)
        ],
        axis=-1,
    )
    np.testing.assert_allclose(value.numpy(), expected)


def test_interpolate_matches_a_bilinear_oracle() -> None:
    grid = _CUBE[0]
    points = ((0.5, 1.25), (1.0, 3.0), (2.0, 0.0), (-1.0, 5.0))
    value = _run(
        'interpolate(x[0], p, padding="border")',
        "Real[Fin 4]",
        _nested(_CUBE),
        points,
        params="p : Real[Fin 4, Fin 2]",
    )
    expected = []
    for row, column in points:
        row = min(max(row, 0.0), 2.0)
        column = min(max(column, 0.0), 3.0)
        r0, c0 = int(np.floor(row)), int(np.floor(column))
        r1, c1 = min(r0 + 1, 2), min(c0 + 1, 3)
        fr, fc = row - r0, column - c0
        expected.append(
            (1 - fr) * (1 - fc) * grid[r0, c0]
            + (1 - fr) * fc * grid[r0, c1]
            + fr * (1 - fc) * grid[r1, c0]
            + fr * fc * grid[r1, c1]
        )
    np.testing.assert_allclose(value.numpy(), expected, rtol=1e-12)


def test_windows_at_run_time_starts_and_along_an_axis() -> None:
    value = _run(
        "slice(x, s, 2, axis=1)",
        "Real[Fin 2, Fin 2, Fin 4]",
        _nested(_CUBE),
        1,
        params="s : Int",
    )
    np.testing.assert_allclose(value.numpy(), _CUBE[:, 1:3, :])
    last = _run(
        "slice(x, s, 3)",
        "Real[Fin 2, Fin 3, Fin 3]",
        _nested(_CUBE),
        1,
        params="s : Int",
    )
    np.testing.assert_allclose(last.numpy(), _CUBE[..., 1:4])
    joined = _run(
        "reindex_axis[Fin 4](concat(x, x, axis=0), axis=0)",
        "Real[Fin 4, Fin 3, Fin 4]",
        _nested(_CUBE),
    )
    np.testing.assert_allclose(joined.numpy(), np.concatenate([_CUBE, _CUBE], axis=0))


def test_compact_and_bounded_filter_equal_pythons_filter() -> None:
    rng = np.random.default_rng(11)
    source = (
        "define f(v : Real[Fin 6]) : Real[Fin 6] !{} =\n"
        "    let kept = filter(v, item -> item > 0.0, capacity=6)\n"
        "    return kept.values\n"
        "define n(v : Real[Fin 6]) : Int !{} =\n"
        "    let kept = compact(v > 0.0, v, capacity=6)\n"
        "    return kept.count\n"
        "export f\nexport n\n"
    )
    module = loads(source)
    for _ in range(20):
        vector = rng.normal(size=6)
        kept = [item for item in vector if item > 0.0]
        values = torch.as_tensor(module.run("f", tuple(vector.tolist())).value)
        np.testing.assert_allclose(values.numpy()[: len(kept)], kept)
        assert int(
            torch.as_tensor(module.run("n", tuple(vector.tolist())).value)
        ) == len(kept)


def test_runs_encodes_equal_labels() -> None:
    labels = (1, 1, 0, 0, 0, 2, 1)
    source = (
        "define f(v : Int[Fin 7]) : Int[Fin 5] !{} =\n"
        "    let r = runs(v, capacity=5)\n"
        "    return r.lengths\n"
        "export f\n"
    )
    lengths = torch.as_tensor(loads(source).run("f", labels).value)
    expected = [len(list(group)) for _, group in itertools.groupby(labels)]
    assert lengths.tolist()[: len(expected)] == expected


def test_repeated_median_recovers_the_line_through_an_outlier() -> None:
    source = """
object N : FinSet 5

define rm(x : Real[Fin N], y : Real[Fin N]) : Real * Real !{} =
    let slopes = factor i : N, j : N in (y[j] - y[i]) / select(i == j, 1.0, x[j] - x[i])
    let others = factor i : N, j : N in i != j
    let kept = compact(others, slopes, capacity=4)
    let slope = median(median(kept.values))
    let intercept = median(y - slope * x)
    return (slope, intercept)
export rm
"""
    pair = (
        loads(source)
        .run("rm", (0.0, 1.0, 2.0, 3.0, 4.0), (0.0, 1.0, 2.0, 3.0, 40.0))
        .value
    )
    assert isinstance(pair, tuple)
    slope, intercept = pair
    assert float(slope) == 1.0
    assert float(intercept) == 0.0


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------


def test_axis_spellings_of_one_axis_are_one_term() -> None:
    def checked(body: str, result: str) -> str:
        source = f"define f(x : {_CUBE_TYPE}) : {result} !{{}} =\n    return {body}\nexport f\n"
        checked_module = loads(source).qiec
        assert checked_module is not None
        return repr(checked_module.computations)

    assert checked("sum(x, axis=0)", "Real[Fin 3, Fin 4]") == checked(
        "sum(x, axis=-3)", "Real[Fin 3, Fin 4]"
    )
    assert checked("sum(x)", "Real[Fin 2, Fin 3]") != checked(
        "sum(x, axis=-1)", "Real[Fin 2, Fin 3]"
    )
    assert "Reduction" in checked("sum(x)", "Real[Fin 2, Fin 3]")
    assert "sum_axis" in checked("sum(x, axis=-1)", "Real[Fin 2, Fin 3]")


# ---------------------------------------------------------------------------
# Refusals and aborts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "result", "code", "words"),
    [
        ("sum(x, axis=3)", "Real", "kernel:sum:axis", "sum acts along axis 3"),
        (
            "median(x, axis=-4)",
            "Real",
            "kernel:median:axis",
            "median acts along axis -4",
        ),
        ("topk(x, k=5)", "Real", "kernel:topk:k", "topk keeps 5"),
        ("slice(x, 1, 5, axis=1)", "Real", "kernel:slice:length", "does not fit"),
        ('interpolate(x, x, padding="mirror")', "Real", "kernel:interpolate", "mirror"),
        ("sort(x, axis=1.5)", "Real", "kernel:sort", "axis"),
        ("int(argsort(x > 0.0))", "Real", "kernel:argsort:element", "Bool"),
    ],
)
def test_static_refusals_name_the_builtin(
    body: str, result: str, code: str, words: str
) -> None:
    source = (
        f"define f(x : {_CUBE_TYPE}) : {result} !{{}} =\n    return {body}\nexport f\n"
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    assert raised.value.code.startswith(code)
    assert words in str(raised.value)


def test_filter_without_a_capacity_says_how_to_declare_one() -> None:
    source = (
        "define f(v : Real[Fin 3]) : Real !{} =\n"
        "    let kept = filter(v, item -> item > 0.0)\n"
        "    return 0.0\n"
        "export f\n"
    )
    with pytest.raises(QiecDiagnosticError, match="capacity=c"):
        loads(source)


@pytest.mark.parametrize(
    ("body", "params", "arguments", "code"),
    [
        ("slice(x, s, 2, axis=1)", "s : Int", (2,), "tensor-slice:range"),
        ("slice(x, s, 2, axis=1)", "s : Int", (-1,), "tensor-slice:range"),
        (
            "gather(x, i, axis=0)",
            "i : Int[Fin 1, Fin 3, Fin 4]",
            None,
            "tensor-index:range",
        ),
        ("quantile(x, q)", "q : Real", (1.5,), "tensor-quantile:level"),
        (
            "segment_sum(x, s, count=2)",
            "s : Int[Fin 4]",
            ((0, 1, 2, 0),),
            "tensor-index:range",
        ),
    ],
)
def test_data_checks_abort_the_reference_run_with_their_code(
    body: str,
    params: str,
    arguments: tuple[HostValue, ...] | None,
    code: str,
) -> None:
    if arguments is None:
        arguments = ((((0, 1, 2, 3), (0, 5, 0, 0), (0, 0, 0, 0)),),)
    source = (
        f"define f(x : {_CUBE_TYPE}, {params}) : Real !{{}} =\n"
        f"    let probe = {body}\n"
        "    return 0.0\n"
        "export f\n"
    )
    with pytest.raises(ExecutionFailure) as raised:
        loads(source).run("f", _nested(_CUBE), *arguments)
    assert raised.value.diagnostic.code == code


def test_filter_overflow_aborts_with_its_code() -> None:
    source = (
        "define f(v : Real[Fin 4]) : Int !{} =\n"
        "    let kept = filter(v, item -> item > 0.0, capacity=2)\n"
        "    return kept.count\n"
        "export f\n"
    )
    module = loads(source)
    assert int(torch.as_tensor(module.run("f", (1.0, -1.0, 2.0, -3.0)).value)) == 2
    with pytest.raises(ExecutionFailure) as raised:
        module.run("f", (1.0, 1.0, 2.0, -3.0))
    assert raised.value.diagnostic.code == "tensor-compact:capacity"


# ---------------------------------------------------------------------------
# The compiled runtime
# ---------------------------------------------------------------------------

_PROGRAM = """
object Row : FinSet 1
object H : FinSet 3
object K : FinSet 2
object Out : Real 1
program p : Row -> Out
    let h : H <- sample Normal(loc=0.0, scale=1.0)
    let table = factor k : K, j : H in real(k + 1) * h[j] + real(j)
    let columns = sum(table, axis=0)
    let running = cummax(table, axis=0)
    let middle = median(table, axis=0)
    let order = sort(h, descending=true)
    let window = slice(table, 1, 2, axis=1)
    let top = topk(h, k=2)
    let kept = filter(h, item -> item > -10.0, capacity=3)
    let total = sum(columns) + sum(sum(running)) + sum(middle) + order[0] + sum(sum(window)) + sum(top.values) + sum(kept.values)
    observe y <- Normal(loc=total, scale=1.0)
    return total
export p
"""

_H = torch.tensor([[0.4, -1.2, 0.7], [1.1, 0.3, -0.5]], dtype=torch.float64)
_Y = torch.tensor([1.3, -0.4], dtype=torch.float64)


def _lets(h: torch.Tensor) -> dict[str, torch.Tensor]:
    """Every let of one run of ``_PROGRAM``, computed with ``torch`` alone.

    Parameters
    ----------
    h : torch.Tensor
        The sampled vector, shape ``(3,)``.

    Returns
    -------
    dict[str, torch.Tensor]
        Each let by name.
    """
    table = torch.stack(
        [(k + 1.0) * h + torch.arange(3, dtype=h.dtype) for k in range(2)]
    )
    lets = {
        "columns": table.sum(0),
        "running": torch.cummax(table, 0).values,
        "middle": table.mean(0),
        "order": torch.sort(h, descending=True).values,
        "window": table[:, 1:3],
        "top": torch.topk(h, 2).values,
        "kept": h,
    }
    lets["total"] = (
        lets["columns"].sum()
        + lets["running"].sum()
        + lets["middle"].sum()
        + lets["order"][0]
        + lets["window"].sum()
        + lets["top"].sum()
        + lets["kept"].sum()
    )
    return lets


def _model(source: str) -> MonadicProgram:
    """The compiled program of a source.

    Parameters
    ----------
    source : str
        The source.

    Returns
    -------
    MonadicProgram
        Its exported program.
    """
    model = loads(source).morphism
    assert isinstance(model, MonadicProgram)
    return model


def _joint(h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return D.Normal(0.0, 1.0).log_prob(h).sum() + D.Normal(
        _lets(h)["total"], 1.0
    ).log_prob(y)


@pytest.mark.parametrize("runs", [1, 2])
def test_compiled_runtime_matches_the_oracle(runs: int) -> None:
    model = _model(_PROGRAM)
    sites = {"h": _H[:runs].float(), "y": _Y[:runs].float()}
    recorded = trace(model, torch.zeros(runs, 1), observations={**sites})
    for run in range(runs):
        expected = _lets(_H[run])
        for name in ("columns", "running", "middle", "order", "window"):
            held = recorded.sites[name].value
            assert isinstance(held, torch.Tensor)
            value = held.reshape(runs, *expected[name].shape)
            torch.testing.assert_close(
                value[run].double(), expected[name], rtol=1e-6, atol=1e-6
            )
    joints = model.log_joint(torch.zeros(runs, 1), sites)
    for run in range(runs):
        assert float(joints[run]) == pytest.approx(
            float(_joint(_H[run], _Y[run])), rel=1e-5
        )


def test_reference_machine_matches_the_oracle() -> None:
    run = loads(_PROGRAM).run(
        "p", data={"y": float(_Y[0])}, sites={"h": tuple(_H[0].tolist())}, seed=0
    )
    assert float(torch.as_tensor(run.value)) == pytest.approx(
        float(_lets(_H[0])["total"]), rel=1e-12
    )
    assert run.log_joint == pytest.approx(float(_joint(_H[0], _Y[0])), rel=1e-12)


def test_compiled_gradient_matches_the_oracle() -> None:
    model = _model(_PROGRAM)
    h = _H[0].clone().requires_grad_(True)
    model.log_joint(
        torch.zeros(1, 1, dtype=torch.float64), {"h": h.unsqueeze(0), "y": _Y[:1]}
    ).sum().backward()
    oracle = _H[0].clone().requires_grad_(True)
    _joint(oracle, _Y[0]).backward()
    assert h.grad is not None and oracle.grad is not None
    torch.testing.assert_close(h.grad, oracle.grad, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    ("original", "misread"),
    [
        ("cummax(table, axis=0)", "cummax(table, axis=1)"),
        ("slice(table, 1, 2, axis=1)", "slice(table, 0, 2, axis=1)"),
        ("sort(h, descending=true)", "sort(h)"),
    ],
)
def test_the_pinned_joint_rejects_a_misread(original: str, misread: str) -> None:
    # The oracle stays fixed; the program is changed, and its joint must
    # leave the oracle's, so the comparisons above can tell them apart.
    model = _model(_PROGRAM.replace(original, misread))
    sites = {"h": _H[:1].float(), "y": _Y[:1].float()}
    joint = float(model.log_joint(torch.zeros(1, 1), sites)[0])
    assert joint != pytest.approx(float(_joint(_H[0], _Y[0])), rel=1e-4)


def test_compiled_overflow_aborts_with_its_code() -> None:
    program = _PROGRAM.replace("item > -10.0, capacity=3", "item > -10.0, capacity=2")
    model = _model(program)
    with pytest.raises(Exception) as raised:
        model.log_joint(torch.zeros(1, 1), {"h": _H[:1].float(), "y": _Y[:1].float()})
    cause: BaseException | None = raised.value
    while cause is not None and not isinstance(cause, KernelAbort):
        cause = cause.__cause__
    assert isinstance(cause, KernelAbort)
    assert cause.code == "tensor-compact:capacity"


# ---------------------------------------------------------------------------
# Local functions keep their meaning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["median", "gather", "compact", "runs", "topk", "sum", "slice", "concat", "filter"],
)
def test_a_local_function_named_like_a_builtin_is_applied(name: str) -> None:
    source = (
        "define f(v : Real[Fin 3]) : Real[Fin 3] !{} =\n"
        f"    let {name} = item -> item * 2.0\n"
        f"    return {name}(v)\n"
        "export f\n"
    )
    value = torch.as_tensor(loads(source).run("f", (1.0, -2.0, 3.0)).value)
    torch.testing.assert_close(value, torch.tensor([2.0, -4.0, 6.0], dtype=value.dtype))


def test_pairwise_slope_medians_reaches_the_compiled_axis_kernel() -> None:
    source = """
object One : FinSet 1
object Rows : Real 4
program slopes(x : Real[Fin 4], y : Real[Fin 4]) : One -> Rows
    let result = pairwise_slope_medians(x, y)
    return result
export slopes
"""
    model = loads(source).morphism
    assert isinstance(model, MonadicProgram)
    domain = torch.zeros((1, 1), dtype=torch.float64)
    data = {
        "x": torch.tensor([0.0, 0.0, 1.0, 2.0], dtype=domain.dtype),
        "y": torch.tensor([1.0, 8.0, 3.0, 5.0], dtype=domain.dtype),
    }
    with torch.no_grad():
        assert isinstance(compiled_forward(model, domain, data), ForwardPlan)
        result = model.rsample(domain, observations=data)
        assert isinstance(result, torch.Tensor)
        expected = torch.tensor([2.0, -3.25, 2.0, 2.0], dtype=domain.dtype)
        torch.testing.assert_close(
            result.reshape_as(expected), expected, rtol=0.0, atol=0.0
        )


def test_exact_medians_and_first_extrema() -> None:
    """Neither a central average nor the first index of a tie needs rounding."""
    program = loads("""
export define middle() : Real !{} =
    let x = [[1.0, 3.0], [2.0, 1.0], [4.0, 4.0]]
    let pair = median(x, axis=0)
    return median(pair / 3.0)

export define slopes() : Real !{} =
    let x = [0.0, 0.0, 3.0, 6.0]
    let y = [0.0, 0.0, 1.0, 2.0]
    return median(pairwise_slope_medians(x, y))

export define first() : Int !{} =
    let x = [0.0, 1.0, 1.0]
    return int(argmax(x)) + int(argmin(-x))
""")
    value = program.run("middle", numbers=NumberDomain.exact()).value
    assert isinstance(value, RationalTensor)
    assert value.entries.item() == Fraction(5, 6)
    slopes = program.run("slopes", numbers=NumberDomain.exact()).value
    assert isinstance(slopes, RationalTensor)
    assert slopes.entries.item() == Fraction(1, 3)
    assert program.run("first", numbers=NumberDomain.exact()).value == 2
