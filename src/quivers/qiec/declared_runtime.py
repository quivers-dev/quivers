"""The reference runtime of a distribution family a module declares.

A law of a declared family is a
[`RuntimeDistribution`][quivers.qiec.distributions.RuntimeDistribution]
whose backend is a [`DeclaredFamilyBackend`][quivers.qiec.declared_runtime.DeclaredFamilyBackend].
The backend scores and samples position by position of the law's plate: at
each position it slices every argument and the point, reads the static
binders off their shapes, and runs the member computation. A pure member
(``log_density`` and the tails, quantile, and moments) runs inside the
evaluator that holds the law, through the ``evaluate`` callback it supplies.
The ``sample`` member runs as its own computation under a handler that serves
the canonical ``random`` instance by drawing from the reference generator,
so its inner draws record no site.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import torch

from quivers._lazy import lazy_module
from quivers._values import HeldValue
from quivers.qiec.declared_families import DeclaredFamily, solve_binders
from quivers.qiec.distributions import DistributionBackend, RuntimeDistribution
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.types import IndexLiteral, TypeExpr

if TYPE_CHECKING:
    from quivers.qiec import entries, execution, program_runtime
    from quivers.qiec.module import QiecModule
else:
    # the entry and execution layers import the evaluator, which imports
    # this module; they are read only when a declared law is sampled
    entries = lazy_module("quivers.qiec.entries")
    execution = lazy_module("quivers.qiec.execution")
    program_runtime = lazy_module("quivers.qiec.program_runtime")

type MemberEvaluator = Callable[
    [ComputationId, tuple[IndexLiteral, ...], tuple[HeldValue, ...]], HeldValue
]
"""Run a pure member computation at static and value arguments."""


def _rank(type_: TypeExpr) -> int:
    """The number of tensor axes of a type.

    Parameters
    ----------
    type_ : TypeExpr
        A scalar or tensor type.

    Returns
    -------
    int
        Its rank; zero for a scalar.
    """
    shape = tensor_shape(type_)
    return 0 if shape is None else len(shape[1])


def _at(value: HeldValue, position: tuple[int, ...], rank: int) -> HeldValue:
    """A value at one plate position, read through its leading plate axes.

    Parameters
    ----------
    value : HeldValue
        The value as the machine holds it.
    position : tuple[int, ...]
        The plate position, outermost first.
    rank : int
        The rank of one value at a position.

    Returns
    -------
    HeldValue
        The value at the position; a value with no plate axes is the
        same at every position, and one with fewer than the plate's
        broadcasts over the outer ones.

    Raises
    ------
    ValueError
        If the value has more axes than the plate and its own.
    """
    if not isinstance(value, torch.Tensor):
        return value
    plated = value.ndim - rank
    if plated < 0 or plated > len(position):
        raise ValueError(
            f"a value of shape {tuple(value.shape)} does not carry rank-{rank} "
            f"entries over a plate of rank {len(position)}"
        )
    selected = position[len(position) - plated :]
    index: list[int] = []
    for entry, extent in zip(selected, value.shape[:plated], strict=True):
        if extent != 1 and entry >= extent:
            raise ValueError(f"plate position {entry} is outside an axis of {extent}")
        index.append(0 if extent == 1 else entry)
    return value[tuple(index)]


def _shape(value: HeldValue) -> tuple[int, ...] | None:
    """The shape of a value at one position.

    Parameters
    ----------
    value : HeldValue
        A value at one plate position.

    Returns
    -------
    tuple[int, ...] | None
        Its shape, ``()`` for a number, ``None`` for anything else.
    """
    if isinstance(value, torch.Tensor):
        return tuple(value.shape)
    if isinstance(value, int | float):
        return ()
    return None


class DeclaredFamilyBackend:
    """Sample and score a law of a declared family through its members.

    Parameters
    ----------
    module : QiecModule
        The module declaring the family.
    family : DeclaredFamily
        The declaration.
    evaluate : MemberEvaluator
        Runs a pure member inside the evaluator holding the law.
    inner : DistributionBackend
        The backend the run samples and scores the laws inside the members
        with; it fixes whether results are differentiable.
    """

    def __init__(
        self,
        module: QiecModule,
        family: DeclaredFamily,
        evaluate: MemberEvaluator,
        inner: DistributionBackend,
    ) -> None:
        self.module = module
        self.family = family
        self.evaluate = evaluate
        self.inner = inner
        self._names = tuple(parameter.name for parameter in family.contract.parameters)
        self._ranks = tuple(_rank(type_) for type_ in family.parameter_types)
        self._value_rank = _rank(family.value_type)
        self._names_by_id = {item.id: item.name for item in module.computations}

    @property
    def differentiable(self) -> bool:
        """Whether densities keep their gradients, as the inner backend does.

        Returns
        -------
        bool
            The inner backend's answer.
        """
        return self.inner.differentiable

    def _positions(self, distribution: RuntimeDistribution) -> list[tuple[int, ...]]:
        """Every position of a law's plate, in row-major order.

        Parameters
        ----------
        distribution : RuntimeDistribution
            The law.

        Returns
        -------
        list[tuple[int, ...]]
            The positions; the single empty position for an unplated law.
        """
        shape = (*distribution.batch, *distribution.event)
        return list(itertools.product(*(range(extent) for extent in shape)))

    def _arguments(
        self, distribution: RuntimeDistribution, position: tuple[int, ...]
    ) -> tuple[HeldValue, ...]:
        """The family's arguments at one position, in positional order.

        Parameters
        ----------
        distribution : RuntimeDistribution
            The law.
        position : tuple[int, ...]
            The plate position.

        Returns
        -------
        tuple[HeldValue, ...]
            The arguments.

        Raises
        ------
        ValueError
            If an argument is missing or does not fit the plate.
        """
        values: list[HeldValue] = []
        for name, rank in zip(self._names, self._ranks, strict=True):
            if name not in distribution.arguments:
                raise ValueError(
                    f"distribution {self.family.name!r} is missing its parameter "
                    f"{name!r}"
                )
            values.append(_at(distribution.arguments[name], position, rank))
        return tuple(values)

    def _statics(
        self, arguments: tuple[HeldValue, ...], value_shape: tuple[int, ...] | None
    ) -> tuple[IndexLiteral, ...]:
        """Read the static binders off the shapes at one position.

        Parameters
        ----------
        arguments : tuple[HeldValue, ...]
            The arguments at the position.
        value_shape : tuple[int, ...] | None
            The shape of the value at the position, when known.

        Returns
        -------
        tuple[IndexLiteral, ...]
            The binders' extents.
        """
        return solve_binders(
            self.family.telescope,
            (*self.family.parameter_types, self.family.value_type),
            (*(_shape(argument) for argument in arguments), value_shape),
        )

    def _member(self, role: str) -> ComputationId:
        """The computation of a member the family gives.

        Parameters
        ----------
        role : str
            The member's role.

        Returns
        -------
        ComputationId
            Its computation.

        Raises
        ------
        ValueError
            If the family does not give the member.
        """
        member = self.family.member(role)
        if member is None:
            raise ValueError(
                f"distribution {self.family.name!r} declares no {role} member"
            )
        return member

    def _stack(
        self, values: list[torch.Tensor], distribution: RuntimeDistribution
    ) -> torch.Tensor:
        """Stack one result per position into the plate's shape.

        Parameters
        ----------
        values : list[torch.Tensor]
            One result per position, in row-major order.
        distribution : RuntimeDistribution
            The law, whose plate shapes the result.

        Returns
        -------
        torch.Tensor
            The results over the plate.
        """
        shape = (*distribution.batch, *distribution.event)
        if not shape:
            return values[0]
        stacked = torch.stack(values)
        return stacked.reshape(*shape, *stacked.shape[1:])

    def point_member(
        self, role: str, distribution: RuntimeDistribution, value: HeldValue
    ) -> torch.Tensor:
        """Evaluate a member taking a point at every position of the plate.

        Parameters
        ----------
        role : str
            ``log_density``, ``log_cdf``, ``log_ccdf``, or ``quantile``.
        distribution : RuntimeDistribution
            The law.
        value : HeldValue
            The points (or probabilities), shaped by the plate.

        Returns
        -------
        torch.Tensor
            One result per position, over the plate.
        """
        member = self._member(role)
        point_rank = 0 if role == "quantile" else self._value_rank
        results: list[torch.Tensor] = []
        for position in self._positions(distribution):
            arguments = self._arguments(distribution, position)
            point = _at(value, position, point_rank)
            statics = self._statics(
                arguments, None if role == "quantile" else _shape(point)
            )
            results.append(
                torch.as_tensor(self.evaluate(member, statics, (*arguments, point)))
            )
        return self._stack(results, distribution)

    def moment(self, role: str, distribution: RuntimeDistribution) -> torch.Tensor:
        """Evaluate ``mean`` or ``variance`` at every position of the plate.

        Parameters
        ----------
        role : str
            ``mean`` or ``variance``.
        distribution : RuntimeDistribution
            The law.

        Returns
        -------
        torch.Tensor
            The moment over the plate.
        """
        member = self._member(role)
        natural = tuple(distribution.natural)
        results = [
            torch.as_tensor(
                self.evaluate(
                    member,
                    self._statics(arguments, natural),
                    arguments,
                )
            )
            for arguments in (
                self._arguments(distribution, position)
                for position in self._positions(distribution)
            )
        ]
        return self._stack(results, distribution)

    def sample(self, distribution: RuntimeDistribution, rng: random.Random) -> HeldValue:
        """Draw at every position of the plate by running the sampler.

        Parameters
        ----------
        distribution : RuntimeDistribution
            The law.
        rng : random.Random
            Unused: the sampler draws from the reference generator the run
            seeds, as every draw of the run does.

        Returns
        -------
        HeldValue
            One draw per position, over the plate.
        """
        del rng
        name = self._names_by_id[self._member("sample")]
        wrapped = entries._draw_wrapper(self.module, name)
        if wrapped is None:
            raise ValueError(
                f"the sampler of distribution {self.family.name!r} does not draw "
                "from the module's random instance"
            )
        runtime = entries._with_draw_handler(
            program_runtime.computation_runtime(*wrapped)
        )
        if runtime is None:
            raise ValueError(
                f"the sampler of distribution {self.family.name!r} has no core "
                "runtime to serve its draws"
            )
        target, target_name = wrapped
        natural = tuple(distribution.natural)
        draws: list[torch.Tensor] = []
        for position in self._positions(distribution):
            arguments = self._arguments(distribution, position)
            result = execution.run_named(
                target,
                target_name,
                arguments,
                static_arguments=self._statics(arguments, natural),
                runtime=runtime,
                record_trace=False,
                numbers=distribution.numbers,
                distributions=self.inner,
            )
            draws.append(torch.as_tensor(result.value))
        return self._stack(draws, distribution)

    def log_prob(
        self, distribution: RuntimeDistribution, value: HeldValue, keep_batch: bool
    ) -> torch.Tensor:
        """Score points by the declared ``log_density``.

        Parameters
        ----------
        distribution : RuntimeDistribution
            The law.
        value : HeldValue
            The points, shaped by the plate and the value type.
        keep_batch : bool
            Whether to keep one density per batch position.

        Returns
        -------
        torch.Tensor
            The log density, totalled over the event axes and, unless kept,
            the batch axes.
        """
        scores = self.point_member("log_density", distribution, value)
        if not keep_batch:
            return scores.sum()
        batch = len(distribution.batch)
        return scores.reshape(*scores.shape[:batch], -1).sum(-1)

    def log_mass(
        self, distribution: RuntimeDistribution, batch_axes: int
    ) -> torch.Tensor:
        """The log total mass of a probability law: zero.

        Parameters
        ----------
        distribution : RuntimeDistribution
            The law.
        batch_axes : int
            The leading batch axes kept.

        Returns
        -------
        torch.Tensor
            Zeros over the kept batch axes.
        """
        return torch.zeros(
            distribution.batch[:batch_axes],
            dtype=distribution.numbers.real_dtype,
            device=distribution.numbers.torch_device,
        )


def declared_family_table(
    module: QiecModule,
) -> Mapping[str, DeclaredFamily]:
    """The families a module declares, by name.

    Parameters
    ----------
    module : QiecModule
        The module.

    Returns
    -------
    Mapping[str, DeclaredFamily]
        Each declaration under its name.
    """
    return {family.name: family for family in module.declared_families}


__all__ = ["DeclaredFamilyBackend", "MemberEvaluator", "declared_family_table"]
