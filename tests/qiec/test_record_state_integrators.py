"""Integrators over a record state run on the compiled runtime.

A record state is held by the compiled runtime as a table of products, one
tensor per field. A diffusion that returns a list of records is a tensor
written entry by entry whose entries are products, so the compiled loop
stacks it field by field, and a field that is itself a record the same
way. Each program's log joint is pinned at fixed draws and observations,
and the scan's is also checked against the recursion written in torch.
The index-generic forms reach the compiled runtime through a lowered call
to a computation that keeps its index binders.
"""

from __future__ import annotations

import pytest
import torch
from torch.distributions import Normal

from quivers.continuous.programs import MonadicProgram
from quivers.dsl import loads

_RUN = torch.zeros(1, 1)

_HEAD = """
record Filter {voltage : Real, velocity : Real}

object Once : FinSet 1
object Steps : FinSet 2
object Obs : FinSet 3

define start(voltage : Real) : Filter !{} =
    let state : Filter = {voltage = voltage, velocity = 0.0}
    return state
"""

_SDEINT = (
    _HEAD
    + """
define path[Step : Nat, Time : Nat](initial : Filter, times : Real[Fin Time], innovations : Real[Fin Step, Fin 1]) : Filter[Fin Time] !{} =
    return sdeint(field, intensity, initial, times, innovations, noise="general", additive=true)
where
    define field(time : Real, state : Filter) : Filter !{} =
        let next : Filter = {voltage = state.velocity, velocity = -2.0 * state.velocity - state.voltage}
        return next
    define intensity(time : Real, state : Filter) : Filter[Fin 1] !{} =
        let push : Filter = {voltage = 0.0, velocity = 2.0}
        return [push]

define velocities[Step : Nat](first : Real[Fin Step]) : Real[Fin 3] !{} =
    let initial <- start(0.5)
    let innovations = for k : Fin Step, j : Fin 1. first[k]
    let states <- path[Step, 3](initial, [0.0, 0.25, 0.5], innovations)
    return map(states, state -> state.velocity)

object Values : Real 1

program noisy() : Once -> Values
    let first : Steps <- sample Normal(loc=0.0, scale=1.0)
    let level <- velocities(first)
    observe y : Obs <- Normal(loc=level, scale=1.0)
    let w <- sample Normal(loc=0.0, scale=1.0)
    return w
export noisy
"""
)

_ODEINT = (
    _HEAD
    + """
define path(initial : Filter, times : Real[Fin 3]) : Filter[Fin 3] !{} =
    return odeint(field, initial, times, method="rk4", adaptive=false)
where
    define field(time : Real, state : Filter) : Filter !{} =
        let next : Filter = {voltage = state.velocity, velocity = -2.0 * state.velocity - state.voltage}
        return next

object Values : Real 1

program noisy() : Once -> Values
    let first <- sample Normal(loc=0.0, scale=1.0)
    let initial <- start(first)
    let states <- path(initial, [0.0, 0.25, 0.5])
    let level = map(states, state -> state.voltage)
    observe y : Obs <- Normal(loc=level, scale=1.0)
    let w <- sample Normal(loc=0.0, scale=1.0)
    return w
export noisy
"""
)

_SCAN = (
    _HEAD
    + """
define step(state : Filter, input : Real) : Filter !{} =
    let next : Filter = {voltage = state.voltage + 0.25 * state.velocity, velocity = state.velocity + input}
    return next

object Values : Real 1

program noisy() : Once -> Values
    let first : Obs <- sample Normal(loc=0.0, scale=1.0)
    let initial <- start(0.0)
    let states <- scan(first, initial, state -> input -> step(state, input))
    let level = map(states, state -> state.voltage)
    observe y : Obs <- Normal(loc=level, scale=1.0)
    let w <- sample Normal(loc=0.0, scale=1.0)
    return w
export noisy
"""
)

_NESTED_SDEINT = """
record Pair {level : Real, rate : Real}
record Column {left : Pair, right : Pair}

object Once : FinSet 1
object Steps : FinSet 2
object Obs : FinSet 3

define start(level : Real) : Column !{} =
    let left : Pair = {level = level, rate = 0.0}
    let right : Pair = {level = 0.0, rate = 0.5}
    let state : Column = {left = left, right = right}
    return state

define path[Step : Nat, Time : Nat](initial : Column, times : Real[Fin Time], innovations : Real[Fin Step, Fin 2]) : Column[Fin Time] !{} =
    return sdeint(field, intensity, initial, times, innovations, noise="general", additive=true)
where
    define field(time : Real, state : Column) : Column !{} =
        let left : Pair = {level = state.left.rate, rate = -2.0 * state.left.rate - state.left.level + state.right.level}
        let right : Pair = {level = state.right.rate, rate = -state.right.level}
        let next : Column = {left = left, right = right}
        return next
    define intensity(time : Real, state : Column) : Column[Fin 2] !{} =
        let zero : Pair = {level = 0.0, rate = 0.0}
        let push : Pair = {level = 0.0, rate = 2.0}
        let first : Column = {left = push, right = zero}
        let second : Column = {left = zero, right = push}
        return [first, second]

define levels[Step : Nat](first : Real[Fin Step]) : Real[Fin 3] !{} =
    let initial <- start(0.5)
    let innovations = for k : Fin Step, j : Fin 2. first[k] * (1.0 + int(j))
    let states <- path[Step, 3](initial, [0.0, 0.25, 0.5], innovations)
    return map(states, state -> state.left.rate + state.right.level)

object Values : Real 1

program noisy() : Once -> Values
    let first : Steps <- sample Normal(loc=0.0, scale=1.0)
    let level <- levels(first)
    observe y : Obs <- Normal(loc=level, scale=1.0)
    let w <- sample Normal(loc=0.0, scale=1.0)
    return w
export noisy
"""

_GENERIC_ODEINT = (
    _HEAD
    + """
define path[Time : Nat](initial : Filter, times : Real[Fin Time]) : Filter[Fin Time] !{} =
    return odeint(field, initial, times, method="rk4", adaptive=false)
where
    define field(time : Real, state : Filter) : Filter !{} =
        let next : Filter = {voltage = state.velocity, velocity = -2.0 * state.velocity - state.voltage}
        return next

define voltages[Time : Nat](first : Real, times : Real[Fin Time]) : Real[Fin Time] !{} =
    let initial <- start(first)
    let states <- path[Time](initial, times)
    return map(states, state -> state.voltage)

object Values : Real 1

program noisy() : Once -> Values
    let first <- sample Normal(loc=0.0, scale=1.0)
    let level <- voltages[3](first, [0.0, 0.25, 0.5])
    observe y : Obs <- Normal(loc=level, scale=1.0)
    let w <- sample Normal(loc=0.0, scale=1.0)
    return w
export noisy
"""
)

_GENERIC_SCAN = (
    _HEAD
    + """
define step(state : Filter, input : Real) : Filter !{} =
    let next : Filter = {voltage = state.voltage + 0.25 * state.velocity, velocity = state.velocity + input}
    return next

define voltages[Time : Nat](first : Real[Fin Time]) : Real[Fin Time] !{} =
    let initial <- start(0.0)
    let states <- scan(first, initial, state -> input -> step(state, input))
    return map(states, state -> state.voltage)

object Values : Real 1

program noisy() : Once -> Values
    let first : Obs <- sample Normal(loc=0.0, scale=1.0)
    let level <- voltages(first)
    observe y : Obs <- Normal(loc=level, scale=1.0)
    let w <- sample Normal(loc=0.0, scale=1.0)
    return w
export noisy
"""
)

_INDEX_GENERIC_POWER = """record Filter {voltage : Real, velocity : Real}

define path[Step : Nat, Time : Nat](initial : Filter, times : Real[Fin Time], innovations : Real[Fin Step, Fin 1]) : Filter[Fin Time] !{} =
    return sdeint(field, intensity, initial, times, innovations, noise="general", additive=true)
where
    define field(time : Real, state : Filter) : Filter !{} =
        let next : Filter = {voltage = state.velocity, velocity = -2.0 * state.velocity - state.voltage}
        return next
    define intensity(time : Real, state : Filter) : Filter[Fin 1] !{} =
        let push : Filter = {voltage = 0.0, velocity = 2.0}
        return [push]

define grid() : Real[Fin 3] !{} =
    return [0.0, 0.25, 0.5]

define rest() : Filter !{} =
    let zero : Filter = {voltage = 0.0, velocity = 0.0}
    return zero

object Once : FinSet 1
object Steps : FinSet 2

define power[Step : Nat](first : Real[Fin Step]) : Real !{} =
    let initial <- rest()
    let times <- grid()
    let innovations = for k : Fin Step, j : Fin 1. first[k]
    let states <- path[Step, 3](initial, times, innovations)
    let velocities = map(states, state -> state.velocity)
    return sum(velocities * velocities)

object Values : Real 1

program final_power() : Once -> Values
    let first : Steps <- sample Normal(loc=0.0, scale=1.0)
    let value <- power(first)
    return value

export final_power
"""

_FIRST = (0.7, -0.3, 1.1)
_OBSERVED = (0.2, -0.4, 0.9)


def _program(source: str) -> MonadicProgram:
    """The compiled program a source exports.

    Parameters
    ----------
    source : str
        The module source.

    Returns
    -------
    MonadicProgram
        Its program.
    """
    program = loads(source).morphism
    assert isinstance(program, MonadicProgram)
    return program


def _joint(source: str, draws: int) -> torch.Tensor:
    """The log joint of a program at fixed draws and observations.

    Parameters
    ----------
    source : str
        The module source.
    draws : int
        How many entries the program's first site draws.

    Returns
    -------
    torch.Tensor
        The log joint, a scalar.
    """
    values = {
        "first": torch.tensor(_FIRST[:draws], dtype=torch.float64),
        "w": torch.zeros(1, dtype=torch.float64),
        "y": torch.tensor(_OBSERVED, dtype=torch.float64),
    }
    with torch.no_grad():
        return _program(source).log_joint(_RUN, values).reshape(())


@pytest.mark.parametrize(
    ("source", "draws", "expected"),
    [
        pytest.param(_SDEINT, 2, -6.837146824228036, id="sdeint"),
        pytest.param(_NESTED_SDEINT, 2, -6.511150730478036, id="sdeint-nested-records"),
        pytest.param(_ODEINT, 1, -5.584067428547078, id="odeint"),
        pytest.param(_SCAN, 3, -7.708194732432709, id="scan"),
        pytest.param(_GENERIC_ODEINT, 1, -5.584067428547078, id="odeint-index-generic"),
        pytest.param(_GENERIC_SCAN, 3, -7.708194732432709, id="scan-index-generic"),
    ],
)
def test_record_state_log_joint_is_pinned(
    source: str, draws: int, expected: float
) -> None:
    joint = _joint(source, draws)
    torch.testing.assert_close(
        joint, torch.tensor(expected, dtype=torch.float64), rtol=0.0, atol=1e-12
    )


def test_scan_over_a_record_state_is_its_recursion() -> None:
    one = torch.tensor(1.0, dtype=torch.float64)
    first = torch.tensor(_FIRST, dtype=torch.float64)
    observed = torch.tensor(_OBSERVED, dtype=torch.float64)
    voltage, velocity, levels = 0.0 * one, 0.0 * one, []
    for drive in first:
        voltage, velocity = voltage + 0.25 * velocity, velocity + drive
        levels.append(voltage)
    expected = (
        Normal(0.0 * one, one).log_prob(first).sum()
        + Normal(torch.stack(levels), one).log_prob(observed).sum()
        + Normal(0.0 * one, one).log_prob(0.0 * one)
    )
    torch.testing.assert_close(_joint(_SCAN, 3), expected, rtol=0.0, atol=1e-12)


def test_index_generic_computation_integrating_a_record_state_loads() -> None:
    _program(_INDEX_GENERIC_POWER)
