"""Checked pure forward replay reads live values and preserves ordinary runs."""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import loads
from quivers.effects.checked_program import CheckedProgram, _FORWARD_GRAPHS
from quivers.effects.trace_handler import TraceHandler
from quivers.qiec.evaluator import EvaluationError

_PURE = """object Run : FinSet 1
object Out : Real 3
program run(xs : Real[Fin 3]) : Run -> Out
    let root = sqrt(sum(xs))
    let result = for i : Fin 3. xs[i] + root
    return result
export run
"""

_LITERAL = """object Run : FinSet 1
object Out : Real 3
program run : Run -> Out
    let result = for i : Fin 3. 0.5
    return result
export run
"""

_RANDOM = """object Run : FinSet 1
object Out : Real 3
program run : Run -> Out
    let shift <- sample Normal(loc=0.0, scale=1.0)
    let result = for i : Fin 3. shift + real(int(i))
    return result
export run
"""


def _program(source: str) -> CheckedProgram:
    """Build the source's checked entry point.

    Parameters
    ----------
    source : str
        A program that requires the checked evaluator.

    Returns
    -------
    CheckedProgram
        The executable checked entry.
    """
    program = loads(source).morphism
    assert isinstance(program, CheckedProgram)
    return program


def test_pure_forward_replay_reads_live_inputs_and_revalidates() -> None:
    """Replay reads replacements and mutations and recovers after refusal."""
    program = _program(_PURE)
    domain = torch.zeros((1, 1), dtype=torch.long)
    xs = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    with torch.no_grad():
        first = program.rsample(domain, observations={"xs": xs})
        assert _FORWARD_GRAPHS.entries(program)
        xs.add_(0.125)
        second = program.rsample(domain, observations={"xs": xs})
        torch.testing.assert_close(second, (xs + xs.sum().sqrt()).unsqueeze(0))
        assert not torch.equal(first, second)
        fresh = 2 * xs
        third = program.rsample(domain, observations={"xs": fresh})
        torch.testing.assert_close(third, (fresh + fresh.sum().sqrt()).unsqueeze(0))
        with pytest.raises(EvaluationError, match="sqrt is applied outside its domain"):
            program.rsample(domain, observations={"xs": -fresh})
        restored = program.rsample(domain, observations={"xs": xs})
        torch.testing.assert_close(restored, second)
        assert program.work.iterations == 1


def test_checked_pure_forwards_preserve_autograd_and_sample_dimensions() -> None:
    """Gradient-bearing calls and additional samples use their usual layout."""
    program = _program(_PURE)
    domain = torch.zeros((1, 1), dtype=torch.long)
    xs = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64, requires_grad=True)
    samples = program.rsample(domain, torch.Size((2,)), {"xs": xs})
    expected = (xs + xs.sum().sqrt()).expand(2, 1, 3)
    torch.testing.assert_close(samples, expected)
    (actual_gradient,) = torch.autograd.grad(samples.square().sum(), (xs,))
    (expected_gradient,) = torch.autograd.grad(expected.square().sum(), (xs,))
    torch.testing.assert_close(actual_gradient, expected_gradient)
    assert not _FORWARD_GRAPHS.entries(program)


def test_pure_forward_keys_include_the_ambient_default_dtype() -> None:
    """The same integer input uses the current floating-point default."""
    program = _program(_LITERAL)
    domain = torch.zeros((1, 1), dtype=torch.long)
    previous = torch.get_default_dtype()
    try:
        with torch.no_grad():
            for dtype in (torch.float64, torch.float32, torch.float64):
                torch.set_default_dtype(dtype)
                observed = program.rsample(domain)
                assert observed.dtype == dtype
                torch.testing.assert_close(observed, torch.full((1, 3), 0.5))
    finally:
        torch.set_default_dtype(previous)


def test_forward_purity_preserves_the_normal_generator_stream() -> None:
    """A pure warm call consumes no random draws and a sample still draws."""
    pure = _program(_LITERAL)
    sampled = _program(_RANDOM)
    domain = torch.zeros((1, 1), dtype=torch.float64)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(239)
        before = torch.random.get_rng_state()
        pure.rsample(domain)
        pure.rsample(domain)
        torch.testing.assert_close(torch.random.get_rng_state(), before)
        samples = [sampled.rsample(domain) for _ in range(2)]
        after = torch.random.get_rng_state()
        torch.random.set_rng_state(before)
        expected = [
            torch.randn((), dtype=domain.dtype) + torch.arange(3, dtype=domain.dtype)
            for _ in range(2)
        ]
        for actual, wanted in zip(samples, expected, strict=True):
            torch.testing.assert_close(actual, wanted.reshape(1, 3), rtol=0.0, atol=0.0)
        torch.testing.assert_close(torch.random.get_rng_state(), after)
        assert not _FORWARD_GRAPHS.entries(sampled)


def test_checked_pure_forward_replays_after_aliased_inputs_and_handlers() -> None:
    """Duplicate arguments and an active trace use the ordinary runner."""
    source = _PURE.replace("xs : Real[Fin 3]", "xs : Real[Fin 3], offset : Real[Fin 3]")
    source = source.replace("xs[i] + root", "xs[i] + offset[i] + root")
    program = _program(source)
    domain = torch.zeros((1, 1), dtype=torch.long)
    xs = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    offset = torch.tensor([0.2, 0.3, 0.4], dtype=torch.float64)
    with torch.no_grad():
        alias = program.rsample(domain, observations={"xs": xs, "offset": xs})
        torch.testing.assert_close(alias, (2 * xs + xs.sum().sqrt()).unsqueeze(0))
        assert not _FORWARD_GRAPHS.entries(program)
        with TraceHandler():
            run = program.rsample(domain, observations={"xs": xs, "offset": offset})
        torch.testing.assert_close(run, (xs + offset + xs.sum().sqrt()).unsqueeze(0))
        assert not _FORWARD_GRAPHS.entries(program)
        warm = program.rsample(domain, observations={"xs": xs, "offset": offset})
        torch.testing.assert_close(warm, run)
        assert _FORWARD_GRAPHS.entries(program)


def test_warm_checked_forward_accepts_native_forward_ad() -> None:
    """A warmed primal plan does not erase a dual input's tangent."""
    program = _program(_PURE)
    domain = torch.zeros((1, 1), dtype=torch.long)
    xs = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64)
    tangent = torch.tensor([0.25, -0.125, 0.5], dtype=torch.float64)
    forward = torch.autograd.forward_ad
    with torch.no_grad():
        ordinary = program.rsample(domain, observations={"xs": xs})
        graphs = _FORWARD_GRAPHS.entries(program)
        assert graphs
        with forward.dual_level():
            dual = forward.make_dual(xs, tangent)
            result = forward.unpack_dual(
                program.rsample(domain, observations={"xs": dual})
            )
            torch.testing.assert_close(result.primal, ordinary)
            expected = tangent + tangent.sum() / (2.0 * xs.sum().sqrt())
            torch.testing.assert_close(result.tangent, expected.unsqueeze(0))
        assert _FORWARD_GRAPHS.entries(program) == graphs


def test_pure_replay_reads_changes_to_overlapping_tensor_views() -> None:
    """Distinct views retain their independent positions after shared writes."""
    source = _PURE.replace("xs : Real[Fin 3]", "xs : Real[Fin 3], offset : Real[Fin 3]")
    source = source.replace("xs[i] + root", "xs[i] + offset[i] + root")
    program = _program(source)
    domain = torch.zeros((1, 1), dtype=torch.long)
    storage = torch.arange(1, 5, dtype=torch.float64)
    xs, offset = storage[:-1], storage[1:]
    with torch.no_grad():
        first = program.rsample(domain, observations={"xs": xs, "offset": offset})
        torch.testing.assert_close(first, (xs + offset + xs.sum().sqrt()).unsqueeze(0))
        assert _FORWARD_GRAPHS.entries(program)
        storage[1:3].mul_(1.5)
        second = program.rsample(domain, observations={"xs": xs, "offset": offset})
        torch.testing.assert_close(second, (xs + offset + xs.sum().sqrt()).unsqueeze(0))
        assert not torch.equal(first, second)
        fresh = offset.clone() + 0.25
        third = program.rsample(domain, observations={"xs": xs, "offset": fresh})
        torch.testing.assert_close(third, (xs + fresh + xs.sum().sqrt()).unsqueeze(0))
