"""The reference runtime of a distribution family a module declares.

A law of a declared family is a
[`RuntimeDistribution`][quivers.qiec.distributions.RuntimeDistribution]
whose backend is a [`DeclaredFamilyBackend`][quivers.qiec.declared_runtime.DeclaredFamilyBackend].
A pure member (``log_density`` and the tails, quantile, and moments) runs
inside the evaluator that holds the law, through the ``evaluate`` callback
it supplies. Over floating numbers it runs once over the whole plate, mapped over the
plate's positions by `quivers._positions.map_position_values`, under which
a branch, a check, and a draw are each a branch, check, or draw of one
position. A member that decides a branch, or hands a reference family an
argument, by a value that varies with the position cannot run once over
the plate (`quivers.qiec.numbers.PositionDependentControl`), and runs
position by position instead. Over exact numbers it runs position by
position: at each
position the backend slices every argument and the point, reads the
static binders off their shapes, and runs the member computation.
The ``sample`` member runs as its own computation under a handler that serves
the canonical ``random`` instance by drawing from the reference generator,
so its inner draws record no site.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Literal, overload

import torch

from quivers._lazy import lazy_module
from quivers._positions import evaluating, map_position_values
from quivers._values import HeldValue
from quivers.qiec.declared_families import DeclaredFamily, solve_binders
from quivers.qiec.distributions import DistributionBackend, RuntimeDistribution
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.numbers import PositionDependentControl, host_value
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.types import IndexLiteral, TypeExpr

if TYPE_CHECKING:
    from quivers.qiec import entries, execution, program_runtime
    from quivers.qiec import module as qiec_module
else:
    # the entry and execution layers import the evaluator, which imports
    # this module; they are read only when a declared law is sampled
    entries = lazy_module("quivers.qiec.entries")
    execution = lazy_module("quivers.qiec.execution")
    program_runtime = lazy_module("quivers.qiec.program_runtime")
    qiec_module = lazy_module("quivers.qiec.module")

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


def _plated(value: torch.Tensor, plate: tuple[int, ...], rank: int) -> torch.Tensor:
    """A value laid over the whole plate, its positions flattened.

    Parameters
    ----------
    value : torch.Tensor
        The value as the machine holds it, its plate axes the plate's
        trailing ones, each of the plate's extent or one.
    plate : tuple[int, ...]
        The plate's shape.
    rank : int
        The rank of one value at a position.

    Returns
    -------
    torch.Tensor
        The value shaped ``(positions, *own)``.

    Raises
    ------
    ValueError
        If the value has more axes than the plate and its own.
    """
    plated = value.ndim - rank
    if plated < 0 or plated > len(plate):
        raise ValueError(
            f"a value of shape {tuple(value.shape)} does not carry rank-{rank} "
            f"entries over a plate of rank {len(plate)}"
        )
    own = tuple(value.shape[plated:])
    aligned = value.reshape((*(1,) * (len(plate) - plated), *value.shape))
    return aligned.expand((*plate, *own)).reshape((-1, *own))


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
    static_arguments : tuple[IndexLiteral, ...]
        The sizes written for the family's static binders, or none when the
        shapes of the arguments and value fix them.
    """

    def __init__(
        self,
        module: qiec_module.QiecModule,
        family: DeclaredFamily,
        evaluate: MemberEvaluator,
        inner: DistributionBackend,
        static_arguments: tuple[IndexLiteral, ...] = (),
    ) -> None:
        self.module = module
        self.family = family
        self.static_arguments = static_arguments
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
            self.static_arguments,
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
        if self._vectorizes(distribution):
            return self._mapped(
                member,
                distribution,
                (value, point_rank),
                None if role == "quantile" else "point",
            )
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
        if self._vectorizes(distribution):
            return self._mapped(member, distribution, None, "natural")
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

    def _vectorizes(self, distribution: RuntimeDistribution) -> bool:
        """Whether members run once over the plate.

        Parameters
        ----------
        distribution : RuntimeDistribution
            The law.

        Returns
        -------
        bool
            True for a plated law over floating numbers.
        """
        if distribution.numbers.is_exact:
            return False
        return bool((*distribution.batch, *distribution.event)) and all(
            parameter.structured_type is None
            for parameter in self.family.contract.parameters
        )

    def _mapped(
        self,
        member: ComputationId,
        distribution: RuntimeDistribution,
        point: tuple[HeldValue, int] | None,
        shaped_by: str | None,
    ) -> torch.Tensor:
        """Run a member once, mapped over every position of the plate.

        Parameters
        ----------
        member : ComputationId
            The member.
        distribution : RuntimeDistribution
            The law.
        point : tuple[HeldValue, int] or None
            The points and the rank of one, when the member takes one.
        shaped_by : str or None
            What fixes the value's shape for the static binders: ``point``,
            ``natural`` (the law's natural extents), or nothing.

        Returns
        -------
        torch.Tensor
            The results over the plate.

        Raises
        ------
        ValueError
            If an argument is missing or does not fit the plate.
        """
        plate = (*distribution.batch, *distribution.event)
        operands: list[HeldValue] = []
        mapped: list[bool] = []
        own: list[tuple[int, ...] | None] = []
        for name, rank in zip(self._names, self._ranks, strict=True):
            if name not in distribution.arguments:
                raise ValueError(
                    f"distribution {self.family.name!r} is missing its parameter "
                    f"{name!r}"
                )
            argument = distribution.arguments[name]
            if isinstance(argument, torch.Tensor):
                operands.append(_plated(argument, plate, rank))
                mapped.append(True)
                own.append(tuple(argument.shape[argument.ndim - rank :]))
            else:
                operands.append(argument)
                mapped.append(False)
                own.append(_shape(argument))
        value_shape: tuple[int, ...] | None = None
        if point is not None:
            points, rank = point
            tensor = torch.as_tensor(points)
            operands.append(_plated(tensor, plate, rank))
            mapped.append(True)
            if shaped_by == "point":
                value_shape = tuple(tensor.shape[tensor.ndim - rank :])
        if shaped_by == "natural":
            value_shape = tuple(distribution.natural)
        statics = solve_binders(
            self.family.telescope,
            (*self.family.parameter_types, self.family.value_type),
            (*own, value_shape),
            self.static_arguments,
        )
        return self._over_plate(
            lambda arguments: self.evaluate(member, statics, arguments),
            plate,
            tuple(operands),
            tuple(mapped),
        )

    def _mapped_run(
        self,
        run: Callable[[tuple[HeldValue, ...], tuple[IndexLiteral, ...]], HeldValue],
        distribution: RuntimeDistribution,
        natural: tuple[int, ...],
    ) -> torch.Tensor:
        """Run a computation of the parameters once over the plate.

        Parameters
        ----------
        run : Callable
            Runs the computation at arguments and static binders.
        distribution : RuntimeDistribution
            The law.
        natural : tuple[int, ...]
            The extents of one value.

        Returns
        -------
        torch.Tensor
            The results over the plate.
        """
        plate = (*distribution.batch, *distribution.event)
        operands: list[HeldValue] = []
        mapped: list[bool] = []
        own: list[tuple[int, ...] | None] = []
        for name, rank in zip(self._names, self._ranks, strict=True):
            argument = distribution.arguments[name]
            if isinstance(argument, torch.Tensor):
                operands.append(_plated(argument, plate, rank))
                mapped.append(True)
                own.append(tuple(argument.shape[argument.ndim - rank :]))
            else:
                operands.append(argument)
                mapped.append(False)
                own.append(_shape(argument))
        statics = solve_binders(
            self.family.telescope,
            (*self.family.parameter_types, self.family.value_type),
            (*own, natural),
            self.static_arguments,
        )
        return self._over_plate(
            lambda arguments: run(arguments, statics),
            plate,
            tuple(operands),
            tuple(mapped),
            every_position=True,
        )

    def _over_plate(
        self,
        function: Callable[[tuple[HeldValue, ...]], HeldValue],
        plate: tuple[int, ...],
        operands: tuple[HeldValue, ...],
        mapped: tuple[bool, ...],
        *,
        every_position: bool = False,
    ) -> torch.Tensor:
        """Evaluate a function of the arguments at every plate position.

        Parameters
        ----------
        function : Callable[[tuple[HeldValue, ...]], HeldValue]
            The function at one position's arguments.
        plate : tuple[int, ...]
            The plate's shape.
        operands : tuple[HeldValue, ...]
            The arguments, a mapped one with its positions flattened leading.
        mapped : tuple[bool, ...]
            Which arguments vary with the position.
        every_position : bool
            Whether the function must run at each position even when no
            argument varies, as a sampler must, to draw independently.

        Returns
        -------
        torch.Tensor
            The results over the plate.

        Raises
        ------
        ValueError
            If a mapped argument is not a tensor, or the function refuses a
            position.
        PositionDependentControl
            If the function reads a value that varies with the position as a
            host value inside an enclosing evaluation at many positions,
            which then evaluates its own positions one at a time.

        Notes
        -----
        The function runs once over every position. When it reads a value
        that varies with the position as a host value, to decide a branch
        or to give a reference family an argument, it runs at each position
        in turn instead.
        """
        if not any(mapped) and not every_position:
            single = torch.as_tensor(function(operands))
            return single.expand((*plate, *single.shape))
        count = 1
        for extent in plate:
            count *= extent
        tensors = tuple(
            operand
            for operand, flag in zip(operands, mapped, strict=True)
            if flag and isinstance(operand, torch.Tensor)
        )
        if len(tensors) != sum(mapped):
            raise ValueError(
                f"a mapped argument of distribution {self.family.name!r} is not a "
                "tensor"
            )
        if count == 1:
            # One position: the member at it is the map over the plate.
            firsts = iter(tensor[0] for tensor in tensors)
            single = torch.as_tensor(
                function(
                    tuple(
                        next(firsts) if flag else operand
                        for operand, flag in zip(operands, mapped, strict=True)
                    )
                )
            )
            return single.reshape((*plate, *single.shape))
        index = torch.arange(count)
        varying = (index, *tensors)

        def at(position: tuple[torch.Tensor, ...]) -> torch.Tensor:
            """Invoke the member for one position of its broadcast batch.

            Parameters
            ----------
            position : tuple[torch.Tensor, ...]
                The mapping token followed by the operands that vary across
                positions.

            Returns
            -------
            torch.Tensor
                The runtime result at the position as a tensor.
            """
            supplied = iter(position[1:])
            arguments = tuple(
                next(supplied) if flag else operand
                for operand, flag in zip(operands, mapped, strict=True)
            )
            return torch.as_tensor(function(arguments))

        enclosed = evaluating()
        try:
            results, accepted = map_position_values(at, varying)
        except PositionDependentControl:
            if enclosed:
                raise
            return self._each_position(function, plate, operands, mapped, count)
        if not bool(accepted.all()):
            raise ValueError(
                f"a member of distribution {self.family.name!r} refused a "
                "position of its plate"
            )
        assert isinstance(results, torch.Tensor)
        return results.reshape((*plate, *results.shape[1:]))

    def _each_position(
        self,
        function: Callable[[tuple[HeldValue, ...]], HeldValue],
        plate: tuple[int, ...],
        operands: tuple[HeldValue, ...],
        mapped: tuple[bool, ...],
        count: int,
    ) -> torch.Tensor:
        """Evaluate a function of the arguments at each plate position in turn.

        Parameters
        ----------
        function : Callable[[tuple[HeldValue, ...]], HeldValue]
            The function at one position's arguments.
        plate : tuple[int, ...]
            The plate's shape.
        operands : tuple[HeldValue, ...]
            The arguments, a mapped one with its positions flattened leading.
        mapped : tuple[bool, ...]
            Which arguments vary with the position.
        count : int
            The number of positions.

        Returns
        -------
        torch.Tensor
            The results over the plate.
        """
        results = [
            torch.as_tensor(
                function(
                    tuple(
                        operand[index]
                        if flag and isinstance(operand, torch.Tensor)
                        else operand
                        for operand, flag in zip(operands, mapped, strict=True)
                    )
                )
            )
            for index in range(count)
        ]
        stacked = torch.stack(results)
        return stacked.reshape((*plate, *stacked.shape[1:]))

    def sample(
        self, distribution: RuntimeDistribution, rng: random.Random
    ) -> HeldValue:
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

        Raises
        ------
        ValueError
            If the sampler has no checked runtime to serve its draws.

        Notes
        -----
        A sampler whose row names no ``Random`` instance draws nothing, and
        runs as it is: its law is the point mass at the value it returns.
        """
        del rng
        name = self._names_by_id[self._member("sample")]
        drawing = entries._draw_wrapper(self.module, name)
        wrapped = (self.module, name) if drawing is None else drawing
        served = program_runtime.computation_runtime(*wrapped)
        runtime = served if drawing is None else entries._with_draw_handler(served)
        if runtime is None:
            raise ValueError(
                f"the sampler of distribution {self.family.name!r} has no core "
                "runtime to serve its draws"
            )
        target, target_name = wrapped
        natural = tuple(distribution.natural)
        if self._vectorizes(distribution):

            def run(
                arguments: tuple[HeldValue, ...], statics: tuple[IndexLiteral, ...]
            ) -> HeldValue:
                """Run the checked sampler for one choice of arguments.

                Parameters
                ----------
                arguments : tuple[HeldValue, ...]
                    The sampler parameters.
                statics : tuple[IndexLiteral, ...]
                    The inferred static dimensions.

                Returns
                -------
                HeldValue
                    The sampled value, boxed as a runtime value.
                """
                return execution.run_named(
                    target,
                    target_name,
                    arguments,
                    static_arguments=statics,
                    runtime=runtime,
                    record_trace=False,
                    numbers=distribution.numbers,
                    distributions=self.inner,
                ).value

            return self._mapped_run(run, distribution, natural)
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

    def hosted(self, distribution: RuntimeDistribution) -> DeclaredHostLaw:
        """The host form of a law, for the reference families that nest it.

        Parameters
        ----------
        distribution : RuntimeDistribution
            The law.

        Returns
        -------
        DeclaredHostLaw
            A tailed host law when the declaration gives both tails.
        """
        if (
            self.family.member("log_cdf") is not None
            and self.family.member("log_ccdf") is not None
        ):
            return TailedDeclaredHostLaw(self, distribution)
        return DeclaredHostLaw(self, distribution)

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


def _prefix_at(
    value: HeldValue, position: tuple[int, ...], rank: int, plate_rank: int
) -> HeldValue:
    """A value with the plate's leading axes fixed at a position.

    Parameters
    ----------
    value : HeldValue
        The value, its plate axes the plate's trailing ones.
    position : tuple[int, ...]
        Indices of the plate's leading axes.
    rank : int
        The rank of one value at a full position.
    plate_rank : int
        The plate's rank.

    Returns
    -------
    HeldValue
        The value at the position, still carrying the plate's later axes.
    """
    if not isinstance(value, torch.Tensor):
        return value
    plated = value.ndim - rank
    skipped = plate_rank - plated
    index: list[int] = []
    for axis, entry in enumerate(position):
        if axis < skipped:
            continue
        extent = value.shape[axis - skipped]
        index.append(0 if extent == 1 else entry)
    return value[tuple(index)] if index else value


class DeclaredHostLaw:
    """A law of a declared family, as the reference backend computes with it.

    Parameters
    ----------
    backend : DeclaredFamilyBackend
        The family's backend.
    law : RuntimeDistribution
        The law.
    """

    def __init__(
        self, backend: DeclaredFamilyBackend, law: RuntimeDistribution
    ) -> None:
        self._backend = backend
        self._law = law

    @property
    def family(self) -> str:
        """The family's name.

        Returns
        -------
        str
            The declaration's name.
        """
        return self._law.family

    @property
    def discrete(self) -> bool:
        """Whether the declared family is discrete.

        Returns
        -------
        bool
            The contract's discreteness.
        """
        return self._backend.family.contract.discrete

    @property
    def batch(self) -> tuple[int, ...]:
        """The batch extents.

        Returns
        -------
        tuple[int, ...]
            The law's batch.
        """
        return tuple(self._law.batch)

    @property
    def event(self) -> tuple[int, ...]:
        """The plate's event extents.

        Returns
        -------
        tuple[int, ...]
            The law's plate event.
        """
        return tuple(self._law.event)

    @property
    def plated(self) -> bool:
        """Whether the law has plate axes.

        Returns
        -------
        bool
            True over a plate.
        """
        return bool((*self._law.batch, *self._law.event))

    def _point(self, value: HeldValue) -> torch.Tensor:
        """A host point as the members take it.

        Parameters
        ----------
        value : HeldValue
            Host numbers.

        Returns
        -------
        torch.Tensor
            The point, integral for a discrete family.
        """
        numbers = self._law.numbers
        if self.discrete:
            return torch.as_tensor(
                value, dtype=torch.int64, device=numbers.torch_device
            )
        return torch.as_tensor(
            value, dtype=numbers.real_dtype, device=numbers.torch_device
        )

    def at(self, position: tuple[int, ...]) -> DeclaredHostLaw:
        """The law at leading plate indices.

        Parameters
        ----------
        position : tuple[int, ...]
            Indices of the plate's leading axes.

        Returns
        -------
        DeclaredHostLaw
            The law with those axes dropped.
        """
        plate = (*self._law.batch, *self._law.event)
        ranks = dict(self._law.ranks)
        arguments = {
            name: _prefix_at(value, position, ranks.get(name, 0), len(plate))
            for name, value in self._law.arguments.items()
        }
        remaining = len(position)
        batch = tuple(self._law.batch[remaining:])
        event = tuple(self._law.event[max(remaining - len(self._law.batch), 0) :])
        return type(self)(
            self._backend,
            self._law.with_(arguments=arguments, batch=batch, event=event),
        )

    @overload
    def log_prob(self, value: HeldValue, keep_batch: Literal[False] = False) -> float:
        """Aggregate the scores at a host value.

        Parameters
        ----------
        value : HeldValue
            The value to score.
        keep_batch : Literal[False]
            Collapse the batch to a scalar log density.
        """
        ...

    @overload
    def log_prob(self, value: HeldValue, keep_batch: bool) -> HeldValue:
        """Score a host value with optional batch preservation.

        Parameters
        ----------
        value : HeldValue
            The value to score.
        keep_batch : bool
            Whether to keep one score per batch position.
        """
        ...

    def log_prob(self, value: HeldValue, keep_batch: bool = False) -> HeldValue:
        """The declared log density at a host point.

        Parameters
        ----------
        value : HeldValue
            The point.
        keep_batch : bool
            Whether to keep one density per batch position.

        Returns
        -------
        HeldValue
            A float, or nested tuples of floats over the batch.
        """
        return host_value(
            self._backend.log_prob(self._law, self._point(value), keep_batch)
        )

    def sample(self, rng: random.Random | None = None) -> HeldValue:
        """One draw from the declared sampler.

        Parameters
        ----------
        rng : random.Random or None
            The reference generator, which the sampler's run seeds itself.

        Returns
        -------
        HeldValue
            The draw as host numbers.
        """
        return host_value(self._backend.sample(self._law, rng or random.Random()))

    def log_mass(self) -> float:
        """The log total mass of a probability law.

        Returns
        -------
        float
            Zero.
        """
        return 0.0


class TailedDeclaredHostLaw(DeclaredHostLaw):
    """A hosted declared law whose declaration gives ``log_cdf`` and ``log_ccdf``."""

    def _tail(self, role: str, value: float) -> float:
        """A declared tail at a point.

        Parameters
        ----------
        role : str
            ``log_cdf`` or ``log_ccdf``.
        value : float
            The point.

        Returns
        -------
        float
            The log probability.
        """
        return float(self._backend.point_member(role, self._law, self._point(value)))

    def log_cdf(self, value: float) -> float:
        """The declared ``log P(X <= value)``.

        Parameters
        ----------
        value : float
            The point.

        Returns
        -------
        float
            The log probability.
        """
        return self._tail("log_cdf", value)

    def log_ccdf(self, value: float) -> float:
        """The declared ``log P(X > value)``.

        Parameters
        ----------
        value : float
            The point.

        Returns
        -------
        float
            The log probability.
        """
        return self._tail("log_ccdf", value)


def declared_family_table(
    module: qiec_module.QiecModule,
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


__all__ = [
    "DeclaredFamilyBackend",
    "DeclaredHostLaw",
    "MemberEvaluator",
    "declared_family_table",
]
