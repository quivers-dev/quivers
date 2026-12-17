"""Stochastic Variational Inference (SVI) training loop.

SVI optimizes a [`quivers.inference.objectives.Objective`][quivers.inference.objectives.Objective]
(the ELBO, IWAE, Rényi, or VR-IWAE bound) by taking gradient
steps on the guide and model parameters. The ``objective``
parameter accepts any `Objective` subclass.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
import math

import torch

from quivers._aten_graph import (
    AtenGraph,
    AtenGraphs,
    GraphRefused,
    ModuleStamp,
    declared_graph_state,
    given_layout,
    tensor_layout,
)
from quivers._positions import evaluating
from quivers.continuous.programs import MonadicProgram
from quivers.effects.base import fixed_site_values
from quivers.effects.subsample import active_subsets
from quivers.inference.guides import Guide
from quivers.inference.objectives import Objective


def _unique_parameters(*sources: Iterable[torch.Tensor]) -> list[torch.Tensor]:
    """Retain shared model and guide parameters exactly once, in stable order."""
    return list(
        {
            id(parameter): parameter
            for source in sources
            for parameter in source
            if parameter.requires_grad
        }.values()
    )


def _prepare_optimizer(
    *sources: Iterable[torch.Tensor],
    learning_rate: float,
    factory: Callable[[Iterable[torch.Tensor]], torch.optim.Optimizer] | None = None,
) -> torch.optim.Optimizer | None:
    """Prepare one optimizer over unique trainable parameters, if any exist."""
    parameters = _unique_parameters(*sources)
    if not parameters:
        return None
    return (
        factory(parameters)
        if factory is not None
        else torch.optim.Adam(parameters, lr=learning_rate)
    )


INITIAL_ATTEMPTS = 100
"""How many times `SVI.run` draws the objective of its first step before it
reports a non-finite start, the budget `MCMC` gives an initial position."""


class _NonFiniteObjective(ValueError):
    """A variational objective that evaluated without error to a non-finite value."""


class SVI:
    """Stochastic Variational Inference optimizer.

    Parameters
    ----------
    model : MonadicProgram
        Generative model.
    guide : Guide
        Variational guide.
    optim : torch.optim.Optimizer or None
        Optimizer for model and guide parameters. None is valid only when
        neither has trainable parameters; steps then evaluate the objective
        without constructing phantom parameters or taking a gradient step.
    objective : Objective
        Variational objective (ELBO, IWAEBound, RenyiBound,
        VRIWAEBound, …).
    """

    def __init__(
        self,
        model: MonadicProgram,
        guide: Guide,
        optim: torch.optim.Optimizer | None,
        objective: Objective,
    ) -> None:
        if optim is None and _unique_parameters(model.parameters(), guide.parameters()):
            raise ValueError(
                "an optimizer is required for trainable model or guide parameters"
            )
        self.model = model
        self.guide = guide
        self.optim = optim
        self.objective = objective
        # The objective and its gradient recorded as an aten graph per
        # layout and Python state, with which of the step's trainable
        # tensors each graph's gradient reaches.
        self._graphs = AtenGraphs()
        self._reached: dict[Hashable, tuple[torch.Tensor, ...]] = {}
        self._stamps = (ModuleStamp(model), ModuleStamp(guide), ModuleStamp(objective))

    def step(
        self,
        x: torch.Tensor,
        observations: dict[str, torch.Tensor],
    ) -> float:
        """One SVI step.

        Parameters
        ----------
        x : torch.Tensor
            Program input. Shape ``(batch, ...)``.
        observations : dict[str, torch.Tensor]
            Observed variable values + host data (the
            non-site keys are exposed to the trace via the
            ``condition`` machinery).

        Returns
        -------
        float
            Scalar loss for this step.
        """
        if self.optim is not None:
            self.optim.zero_grad()
            recorded = self._graph_objective(x, observations)
            if recorded is not None:
                loss, reached, gradients = recorded
                value = loss.item()
                if not math.isfinite(value):
                    raise _NonFiniteObjective("nonfinite variational objective")
                for tensor, gradient in zip(reached, gradients, strict=True):
                    if tensor.grad is None:
                        tensor.grad = gradient
                    else:
                        tensor.grad.add_(gradient)
                self.optim.step()
                return value
        loss_val = self.objective(self.model, self.guide, x, observations)
        if not bool(torch.isfinite(loss_val).all()):
            raise _NonFiniteObjective("nonfinite variational objective")
        if self.optim is not None:
            loss_val.backward()
            self.optim.step()
        return loss_val.item()

    def _graph_objective(
        self, x: torch.Tensor, observations: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None:
        """The objective and its gradient by the step's aten graph.

        The objective's value and its gradient with respect to the step's
        trainable tensors are recorded once per layout of the input and
        data, Python state of the objective, guide and estimator, and
        identity of the modules' tensors (`quivers._aten_graph`); later
        steps replay the recorded aten calls, random draws included, with
        no Python in between. The step's own path runs instead where the
        objective or guide declares no graph state (`Objective.graph_state`,
        `Guide.graph_state`), a handler is on the stack, a plate is
        subsampled, the data carry a gradient, a guard of the graph does
        not hold, or the graph would read a tensor that requires a
        gradient other than a trainable one.

        Parameters
        ----------
        x : torch.Tensor
            Program input.
        observations : Mapping[str, torch.Tensor]
            Observed values and host data.

        Returns
        -------
        tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None
            The loss, the trainable tensors the gradient reaches, and the
            gradient of each; ``None`` when the step's own path must run.
        """
        objective_state = declared_graph_state(self.objective)
        guide_state = declared_graph_state(self.guide)
        if (
            objective_state is None
            or guide_state is None
            or self.optim is None
            or not torch.is_grad_enabled()
            # Inference mode would discard a forward tangent of a gradient.
            or torch.autograd.forward_ad._current_level >= 0
            or torch._C._are_functorch_transforms_active()
            or evaluating()
            or fixed_site_values() != {}
            or active_subsets()
        ):
            return None
        data = given_layout(observations)
        if data is None or x.requires_grad:
            return None
        values = tuple(observations.values())
        if any(value.requires_grad for value in values):
            return None
        optimized = tuple(
            parameter
            for group in self.optim.param_groups
            for parameter in group["params"]
        )
        trainable = tuple(
            {
                id(tensor): tensor
                for tensor in (
                    *(
                        tensor
                        for stamp in self._stamps
                        for tensor in stamp.parameters()
                    ),
                    *optimized,
                )
                if tensor.requires_grad
            }.values()
        )
        key = (
            tensor_layout(x),
            data,
            objective_state,
            guide_state,
            tuple(stamp() for stamp in self._stamps),
            tuple(id(tensor) for tensor in trainable),
            torch.get_default_dtype(),
        )
        inputs = (x, *values)
        entry = self._graphs.entry(key)
        if isinstance(entry, str):
            return None
        if isinstance(entry, AtenGraph):
            # Replay includes the backward pass. Its intermediate tensors
            # need neither autograd views nor version counters. Only the
            # gradients escape the step, and an optimizer may mutate them.
            with torch.inference_mode():
                produced = entry.run(inputs)
            if produced is not None:
                with torch.no_grad():
                    gradients = tuple(value.clone() for value in produced[1:])
                return produced[0], self._reached[key], gradients
            if not entry.stale:
                return None

        names = tuple(observations)
        reached = self._reached

        def objective_and_gradient(
            position: torch.Tensor, *given: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            with torch.enable_grad():
                loss = self.objective(
                    self.model, self.guide, position, dict(zip(names, given))
                )
                gradients = torch.autograd.grad(loss, trainable, allow_unused=True)
            reached[key] = tuple(
                tensor
                for tensor, gradient in zip(trainable, gradients, strict=True)
                if gradient is not None
            )
            return (
                loss.detach(),
                *(gradient for gradient in gradients if gradient is not None),
            )

        known = {id(tensor) for tensor in trainable}

        def admit(graph: AtenGraph) -> None:
            # The step's own backward accumulates a gradient into every
            # tensor the objective reads that requires one.
            if any(id(tensor) not in known for tensor in graph.live):
                raise GraphRefused(
                    "the objective reads a tensor that requires a gradient "
                    "and is not trainable"
                )

        produced = self._graphs.run(key, objective_and_gradient, inputs, admit=admit)
        if produced is None:
            return None
        return produced[0], reached[key], produced[1:]

    def run(
        self,
        x: torch.Tensor,
        observations: Mapping[str, torch.Tensor]
        | Callable[[int], Mapping[str, torch.Tensor]],
        *,
        num_steps: int,
        callback: Callable[[int, float], None] | None = None,
    ) -> tuple[float, ...]:
        """Optimize one posterior and retain its finite loss history.

        Parameters
        ----------
        x : torch.Tensor
            Model execution input.
        observations : Mapping[str, torch.Tensor] or Callable
            Fixed bindings, or a step-indexed supplier that recomputes
            differentiable predictors for the current parameter values.
        num_steps : int
            Nonnegative optimization budget. Zero retains initialization
            without evaluating the objective or updating parameters.
        callback : Callable[[int, float], None] or None
            Receives each zero-based step index and its scalar loss.

        Returns
        -------
        tuple[float, ...]
            Losses in optimization order.

        Raises
        ------
        ValueError
            If the budget is invalid or an objective is nonfinite. The first
            step's objective is drawn up to `INITIAL_ATTEMPTS` times, without
            a parameter update, before a nonfinite start is reported.
        """
        if (
            isinstance(num_steps, bool)
            or not isinstance(num_steps, int)
            or num_steps < 0
        ):
            raise ValueError("num_steps must be a nonnegative integer")
        losses: list[float] = []
        for index in range(num_steps):
            bindings = observations(index) if callable(observations) else observations
            # The objective is a Monte Carlo estimate. At the start a draw of
            # the untrained guide may fall outside the model's support, so a
            # non-finite first objective is drawn again, as a sampler redraws
            # a non-finite initial position.
            attempts = INITIAL_ATTEMPTS if index == 0 else 1
            attempt = 1
            while True:
                try:
                    loss = self.step(x, dict(bindings))
                except _NonFiniteObjective as exc:
                    if attempt < attempts:
                        attempt += 1
                        continue
                    tried = f" after {attempt} draws" if attempts > 1 else ""
                    raise ValueError(
                        f"variational optimization at step {index}: {exc}{tried}"
                    ) from exc
                except ValueError as exc:
                    raise ValueError(
                        f"variational optimization at step {index}: {exc}"
                    ) from exc
                break
            losses.append(loss)
            if callback is not None:
                callback(index, loss)
        return tuple(losses)


__all__ = ["SVI"]
