"""Tabulations run on whole tensors, in the dtype of what they read.

A program whose ``let`` tabulates, ``for k : Fin K, c : Fin C, n : Fin N.
x[c, n] * tapers[k, n]``, runs on native steps and through the checked
evaluator. The nested comprehension is one table over the product of its
index ranges, evaluated by mapping the body over every index tuple, so
the run does a fixed number of tensor operations whatever the table's
size. A run computes in the promotion of its input's dtype and the
dtypes of the data it is given, so ``float64`` data give a ``float64``
log joint even when the run's own input is ``float32``. Each value is
held to an oracle written in torch and to the reference machine.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributions as D

import quivers.qiec.evaluator as evaluator_module
from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads
from quivers.inference import trace
from quivers.qiec import sample_program
from quivers.qiec.kinds import NAT
from quivers.qiec.types import IndexLiteral
from tests.dsl._checked_runtime import checked_program

_SOURCE = """object K : FinSet 3
object C : FinSet 4
object N : FinSet 5
object One : FinSet 1

object Values : Real 1

program p(x : Real[Fin C, Fin N], tapers : Real[Fin K, Fin N]) : One -> Values
    let s <- sample HalfNormal(scale=1.0)
    let t = for k : Fin K, c : Fin C, n : Fin N. x[c, n] * tapers[k, n]
    let m = sum(sum(sum(t * t)))
    observe w : One <- Normal(loc=m, scale=s)
    return w

export p
"""

_X = torch.linspace(-1.0, 1.3, 20, dtype=torch.float64).reshape(4, 5)
_TAPERS = torch.linspace(0.2, 1.1, 15, dtype=torch.float64).reshape(3, 5).sin()
_S = torch.tensor(1.7, dtype=torch.float64)
_W = torch.tensor([0.3], dtype=torch.float64)


def _model() -> MonadicProgram:
    model = loads(_SOURCE).morphism
    assert isinstance(model, MonadicProgram)
    return model


def _oracle(x: torch.Tensor, tapers: torch.Tensor) -> torch.Tensor:
    table = x[None, :, :] * tapers[:, None, :]
    mean = (table * table).sum()
    return D.HalfNormal(torch.tensor(1.0, dtype=torch.float64)).log_prob(_S) + D.Normal(
        mean, _S
    ).log_prob(_W[0])


def _joint(
    model: MonadicProgram, run: torch.Tensor, x: torch.Tensor, tapers: torch.Tensor
) -> torch.Tensor:
    return model.log_joint(run, {"x": x, "tapers": tapers, "s": _S, "w": _W}).sum()


@pytest.mark.parametrize("run_dtype", [torch.float32, torch.float64])
def test_float64_data_give_a_float64_joint(run_dtype: torch.dtype) -> None:
    joint = _joint(_model(), torch.zeros(1, 1, dtype=run_dtype), _X, _TAPERS)
    assert joint.dtype == torch.float64
    torch.testing.assert_close(joint, _oracle(_X, _TAPERS), rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64])
def test_float32_data_and_run_compute_in_float32(default_dtype: torch.dtype) -> None:
    """Keep the configured input precision under either ambient default.

    Parameters
    ----------
    default_dtype : torch.dtype
        The ambient default when the program builds and runs.
    """
    given = {
        "x": _X.float(),
        "tapers": _TAPERS.float(),
        "s": _S.float(),
        "w": _W.float(),
    }
    previous = torch.get_default_dtype()
    torch.set_default_dtype(default_dtype)
    try:
        run = torch.zeros(1, 1, dtype=torch.float32)
        model = _model()
        joint = model.log_joint(run, given).sum()
        traced = trace(model, run, observations=given).log_joint
        assert traced is not None
        torch.testing.assert_close(traced.sum(), joint)
    finally:
        torch.set_default_dtype(previous)
    assert joint.dtype == torch.float32
    torch.testing.assert_close(joint, _oracle(_X, _TAPERS).float(), rtol=1e-5, atol=0.0)


def test_the_gradient_matches_the_oracle() -> None:
    x = _X.clone().requires_grad_(True)
    tapers = _TAPERS.clone().requires_grad_(True)
    joint = _joint(_model(), torch.zeros(1, 1), x, tapers)
    oracle_x = _X.clone().requires_grad_(True)
    oracle_tapers = _TAPERS.clone().requires_grad_(True)
    expected = _oracle(oracle_x, oracle_tapers)
    for got, want in zip(
        torch.autograd.grad(joint, (x, tapers)),
        torch.autograd.grad(expected, (oracle_x, oracle_tapers)),
        strict=True,
    ):
        torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-14)


def test_a_checked_table_replays_with_new_values_and_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The warm score uses changed table data and computes fresh gradients."""
    model = checked_program(_SOURCE)
    calls = 0
    original = model._calls

    def counted(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(model, "_calls", counted)
    for multiplier in (1.0, 0.4):
        x = (_X * multiplier).requires_grad_(True)
        tapers = _TAPERS.clone().requires_grad_(True)
        joint = _joint(model, torch.zeros(1, 1), x, tapers)
        expected = _oracle(x, tapers)
        torch.testing.assert_close(joint, expected, rtol=1e-13, atol=0.0)
        for got, want in zip(
            torch.autograd.grad(joint, (x, tapers)),
            torch.autograd.grad(expected, (x, tapers)),
            strict=True,
        ):
            torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-14)
    assert calls == 1


def test_the_reference_machine_agrees() -> None:
    reference = loads(_SOURCE).run(
        "p", _X, _TAPERS, data={"w": _W}, sites={"s": _S}, seed=0
    )
    assert float(torch.as_tensor(reference.log_joint)) == pytest.approx(
        float(_oracle(_X, _TAPERS)), rel=1e-13
    )


def test_the_table_is_evaluated_once_not_entry_by_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gathers = 0
    original = evaluator_module._gather

    def counted(source: object, index: object) -> object:
        nonlocal gathers
        gathers += 1
        return original(source, index)

    monkeypatch.setattr(evaluator_module, "_gather", counted)
    _joint(_model(), torch.zeros(1, 1), _X, _TAPERS)
    # The body reads x[c, n] and tapers[k, n]: four gathers in all, where
    # an entry-by-entry evaluation makes four for each of the 60 entries.
    assert gathers <= 4


_INDEXED = """object N : FinSet 5
object One : FinSet 1

object Values : Real 1

program p(x : Real[Fin 4, Fin N], idx : Int[Fin N]) : One -> Values
    let s <- sample HalfNormal(scale=1.0)
    let t = for n : Fin N. x[1, idx[n]]
    let m = sum(t)
    observe w : One <- Normal(loc=m, scale=s)
    return w

export p
"""


def _indexed(idx: tuple[int, ...]) -> torch.Tensor:
    model = loads(_INDEXED).morphism
    assert isinstance(model, MonadicProgram)
    given = {"x": _X, "idx": torch.tensor(idx), "s": _S, "w": _W}
    return model.log_joint(torch.zeros(1, 1), given).sum()


def test_an_index_read_from_data_selects_entries() -> None:
    idx = (4, 0, 2, 2, 1)
    mean = _X[1, list(idx)].sum()
    expected = D.HalfNormal(torch.tensor(1.0, dtype=torch.float64)).log_prob(
        _S
    ) + D.Normal(mean, _S).log_prob(_W[0])
    torch.testing.assert_close(_indexed(idx), expected, rtol=1e-13, atol=0.0)


def test_a_warm_joint_rechecks_indices_and_reads_new_values() -> None:
    """One layout sees changed indices, a new stride, and fresh gradients."""
    model = loads(_INDEXED).morphism
    assert isinstance(model, MonadicProgram)
    run = torch.zeros(1, 1)
    indices = torch.tensor([4, 0, 2, 2, 1])
    data = {"x": _X, "idx": indices, "s": _S, "w": _W}
    with torch.no_grad():
        first = model.log_joint(run, data)
        indices[0] = 0
        changed = model.log_joint(run, data)
        assert not torch.equal(first, changed)
        indices[1] = -1
        with pytest.raises(ValueError, match="index datum 'idx'"):
            model.log_joint(run, data)
        indices[1] = 4
        torch.testing.assert_close(model.log_joint(run, data), first)
    for x in (_X.clone(), _X.T.contiguous().T):
        x.requires_grad_()
        got = model.log_joint(run, {**data, "x": x}).sum()
        expected = D.HalfNormal(torch.ones_like(_S)).log_prob(_S) + D.Normal(
            x[1, indices].sum(), _S
        ).log_prob(_W[0])
        torch.testing.assert_close(got, expected)
        torch.testing.assert_close(
            torch.autograd.grad(got, x), torch.autograd.grad(expected, x)
        )


def test_an_out_of_range_index_in_a_table_is_refused() -> None:
    with pytest.raises(
        ValueError, match=r"index datum 'idx' must contain indices in \[0, 5\)"
    ):
        _indexed((4, 0, 7, 2, 1))


_SCALED = _SOURCE.replace("x[c, n] * tapers[k, n]\n", "x[c, n] * tapers[k, n] * s\n")


@pytest.mark.parametrize("source", [_SOURCE, _SCALED], ids=["shared", "per-run"])
def test_a_table_inside_many_runs_agrees_with_each_run_alone(source: str) -> None:
    # Many runs are one evaluation mapped over the runs, and the table's
    # own mapping nests inside it; with ``* s`` the entries vary with the run.
    model = loads(source).morphism
    assert isinstance(model, MonadicProgram)
    scales = torch.tensor([0.5, 1.7, 2.0], dtype=torch.float64)
    given = {"x": _X, "tapers": _TAPERS, "w": _W}
    together = model.log_joint(
        torch.zeros(3, 1, dtype=torch.float64), {**given, "s": scales}
    )
    alone = torch.cat(
        [
            model.log_joint(torch.zeros(1, 1, dtype=torch.float64), {**given, "s": s})
            for s in scales
        ]
    )
    torch.testing.assert_close(together, alone, rtol=1e-13, atol=0.0)


@pytest.mark.parametrize(
    ("binding", "argument"),
    [
        ("let probs = table[idx]", "normalize(probs)"),
        ("let probs = normalize(table[idx])", "probs"),
        ("let probs = table[idx]", "normalize(normalize(probs))"),
        ("", "normalize(table[idx])"),
    ],
)
def test_rowwise_calls_keep_the_event_axis_of_a_host_table(
    binding: str, argument: str
) -> None:
    before = f"    {binding}\n" if binding else ""
    source = f"""object Row : FinSet 5
object Kind : FinSet 3
object Out : Real 1
program predict : Row -> Out
    let e : Kind <- sample Normal(loc=0.0, scale=1.0)
{before}    observe y : Row <- Categorical(probs={argument})
    return e
export predict
"""
    module = loads(source).qiec
    assert module is not None
    table = torch.tensor([[3.0, 1.0], [2.0, 2.0], [1.0, 3.0]], dtype=torch.float64)
    idx = torch.tensor([0, 1, 2, 1, 0])
    labels = torch.tensor([0, 1, 1, 0, 0])
    effects = torch.ones(3, dtype=torch.float64)
    run = sample_program(
        module,
        "predict",
        data={"idx": idx, "table": table, "y": labels},
        sites={"e": effects},
    )
    prior = D.Normal(0.0, 1.0).log_prob(effects).sum()
    likelihood = D.Categorical(probs=table[idx]).log_prob(labels).sum()
    torch.testing.assert_close(torch.as_tensor(run.log_joint), prior + likelihood)


def test_a_warm_joint_rechecks_replaced_host_declarations() -> None:
    """A cached index range only holds for the contract that checked it."""
    model = loads(_INDEXED).morphism
    assert isinstance(model, MonadicProgram)
    run = torch.zeros(1, 1)
    data = {"x": _X, "idx": torch.tensor([4, 0, 2, 2, 1]), "s": _S, "w": _W}
    expected = model.log_joint(run, data)
    torch.testing.assert_close(model.log_joint(run, data), expected)
    bounds = model.host_index_bounds
    model.host_index_bounds = {"idx": (IndexLiteral(value=3, sort=NAT),)}
    with pytest.raises(ValueError, match=r"index datum 'idx' must contain indices"):
        model.log_joint(run, data)
    model.host_index_bounds = bounds
    torch.testing.assert_close(model.log_joint(run, data), expected)
