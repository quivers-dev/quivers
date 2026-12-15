"""Convergent iterations over batches, run on the elements still converging.

The series and continued fractions of the special-function kernels converge
at different rates at different arguments. An iteration here advances every
unconverged element of a batch by one step at a time, as one tensor operation
over those elements, and drops elements from the active set as they converge,
so the cost follows the slowest elements without spending work on the rest.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from quivers.special._jets import Jet

#: The machine epsilon the iterations converge to, for binary64.
EPSILON = torch.finfo(torch.float64).eps

#: How many steps run between compactions of the active set.
_CHUNK = 8


class NonConvergence(ArithmeticError):
    """A series or continued fraction failed to converge within its bound."""


type State = tuple[Jet, ...]
type Step = Callable[[State, int, torch.Tensor], tuple[State, Jet]]


def converge(
    state: State,
    step: Step,
    *,
    accumulator: int,
    limit: int,
    name: str,
    first: int = 1,
) -> State:
    """Iterate a step until every element's increment is negligible.

    Parameters
    ----------
    state : State
        The initial jets, each over the same batch.
    step : Step
        ``step(state, n, active)`` returns the next state and the increment
        whose smallness ends the iteration, for the step count ``n`` and the
        positions ``active`` of the elements still iterating (into the
        original batch). Every jet in the state is indexed to those
        positions.
    accumulator : int
        Which jet of the state the increment is measured against.
    limit : int
        The largest number of steps.
    name : str
        The iteration's name, for the error message.
    first : int
        The step count of the first step.

    Returns
    -------
    State
        The converged state over the whole batch.

    Raises
    ------
    NonConvergence
        If some element has not converged after ``limit`` steps.
    """
    batch = state[0].value.shape[0]
    device = state[0].value.device
    active = torch.arange(batch, device=device)
    current = state
    finished = [
        {index: value.clone() for index, value in jet.coefficients.items()}
        for jet in state
    ]
    count = first
    while active.numel() > 0:
        current, increment = step(current, count, active)
        count += 1
        for _ in range(_CHUNK - 1):
            current, increment = step(current, count, active)
            count += 1
        # Every series and fraction here has increments that decrease in
        # magnitude once they are below the tolerance, so the last step of a
        # chunk decides convergence.
        total = current[accumulator]
        scale = total.value.abs()
        done = torch.ones(active.shape[0], dtype=torch.bool, device=device)
        for index, value in increment.coefficients.items():
            reference = total.coefficients.get(index)
            bound = scale if reference is None else scale + reference.abs()
            done &= value.abs() <= EPSILON * bound
        if count - first > limit:
            raise NonConvergence(
                f"{name} did not converge in {limit} steps at "
                f"{int((~done).sum())} of {batch} arguments"
            )
        if bool(done.any()):
            positions = active[done]
            for store, jet in zip(finished, current, strict=True):
                for index, value in jet.coefficients.items():
                    target = store.get(index)
                    if target is None:
                        target = torch.zeros(
                            batch, dtype=value.dtype, device=value.device
                        )
                        store[index] = target
                    target[positions] = value[done]
            keep = ~done
            active = active[keep]
            current = tuple(jet.map(lambda value: value[keep]) for jet in current)
    return tuple(
        Jet(jet.order, store) for jet, store in zip(state, finished, strict=True)
    )


__all__ = ["EPSILON", "NonConvergence", "converge"]
