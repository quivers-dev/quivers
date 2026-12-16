"""The compiled runtime's law of a distribution family a module declares.

A declared family has no native torch implementation: its density and
sampler are computations of the checked module. The compiled runtime builds
a [`DeclaredTorchDistribution`][quivers.continuous.declared_laws.DeclaredTorchDistribution]
for each draw or observation of one. Its ``log_prob`` runs the
``log_density`` member at every batch position through the reference
evaluator over the torch backend, so the score keeps its gradient in the
parameters; its ``sample`` runs the ``sample`` member, whose inner draws
record no site, seeded from torch's generator so a seeded run is
reproducible.

[`DeclaredLawFactory`][quivers.continuous.declared_laws.DeclaredLawFactory]
is the implementation a [`FamilyCatalog`][quivers.FamilyCatalog] holds for a
declared family; unlike a parameter-only factory it receives the event
shape the checked program gives the draw, since a declared value's extents
may be fixed by no parameter.
"""

from __future__ import annotations

import random
from collections.abc import Mapping

import torch
from torch.distributions import Distribution, constraints

from quivers.continuous.tensor_backend import TensorBackend
from quivers.qiec.declared_families import DeclaredFamily, solve_binders, type_rank
from quivers.qiec.declared_runtime import DeclaredFamilyBackend
from quivers.qiec.distributions import RuntimeDistribution, seed_reference_rng
from quivers.qiec.execution import run_named
from quivers.qiec.module import QiecModule
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.types import BOOL, INT, IndexLiteral
from quivers._values import HeldValue

_SUPPORTS: Mapping[str, constraints.Constraint] = {
    "real": constraints.real,
    "positive": constraints.positive,
    "unit_interval": constraints.unit_interval,
    "integer": constraints.integer_interval(-(2**62), 2**62),
    "nonnegative_integer": constraints.nonnegative_integer,
    "boolean": constraints.boolean,
}
"""The torch constraint of each support a declaration may name."""


def declared_support(family: DeclaredFamily) -> constraints.Constraint:
    """The torch support of a declared family.

    Parameters
    ----------
    family : DeclaredFamily
        The declaration.

    Returns
    -------
    torch.distributions.constraints.Constraint
        Its support, made independent over its event axes.

    Raises
    ------
    ValueError
        If the declared support has no torch constraint.
    """
    support = _SUPPORTS.get(family.contract.support)
    if support is None:
        raise ValueError(
            f"distribution {family.name!r} declares the support "
            f"{family.contract.support!r}, which the compiled runtime does not know"
        )
    rank = family.contract.event_rank
    return constraints.independent(support, rank) if rank else support


def _carried(family: DeclaredFamily, value: torch.Tensor) -> torch.Tensor:
    """Points in the dtype of the family's value type.

    Torch holds a discrete law's values as floats; a declared member takes
    them as the integers or booleans its value type names.

    Parameters
    ----------
    family : DeclaredFamily
        The declaration.
    value : torch.Tensor
        The points.

    Returns
    -------
    torch.Tensor
        The points as integers for an ``Int`` value, booleans for a
        ``Bool`` value, and unchanged otherwise.

    Raises
    ------
    ValueError
        If an integer or boolean point is not integral.
    """
    shape = tensor_shape(family.value_type)
    element = family.value_type if shape is None else shape[0]
    if element not in (INT, BOOL) or not value.is_floating_point():
        return value
    if not bool((value == value.round()).all()):
        raise ValueError(
            f"distribution {family.name!r} takes integral points, not {value}"
        )
    return value.to(torch.int64 if element == INT else torch.bool)


class DeclaredTorchDistribution(Distribution):
    """A law of a declared family, scored and sampled through its members.

    Parameters
    ----------
    module : QiecModule
        The checked module declaring the family.
    family : DeclaredFamily
        The declaration.
    arguments : Mapping[str, torch.Tensor]
        The parameters by name, each with leading batch axes.
    event_shape : tuple[int, ...]
        The extents of one value.
    """

    has_rsample = False

    def __init__(
        self,
        module: QiecModule,
        family: DeclaredFamily,
        arguments: Mapping[str, torch.Tensor],
        event_shape: tuple[int, ...],
    ) -> None:
        self.module = module
        self.family = family
        self.arguments = dict(arguments)
        ranks = tuple(type_rank(type_) for type_ in family.parameter_types)
        names = tuple(parameter.name for parameter in family.contract.parameters)
        batches = [
            self.arguments[name].shape[: self.arguments[name].ndim - rank]
            for name, rank in zip(names, ranks, strict=True)
        ]
        batch_shape = torch.broadcast_shapes(*batches) if batches else torch.Size()
        self._support = declared_support(family)
        floating = next(
            (value for value in self.arguments.values() if value.is_floating_point()),
            None,
        )
        self._numbers = (
            NumberDomain() if floating is None else NumberDomain.of(floating)
        )
        self._backend = DeclaredFamilyBackend(
            module, family, self._evaluate, TensorBackend()
        )
        super().__init__(
            batch_shape=batch_shape,
            event_shape=torch.Size(event_shape),
            validate_args=False,
        )

    @property
    def arg_constraints(self) -> dict[str, constraints.Constraint]:
        """No torch-side argument checks: the module checks the parameters.

        Returns
        -------
        dict[str, torch.distributions.constraints.Constraint]
            Empty.
        """
        return {}

    @property
    def support(self) -> constraints.Constraint:
        """The declared support.

        Returns
        -------
        torch.distributions.constraints.Constraint
            The support over one value.
        """
        return self._support

    def _evaluate(
        self,
        member: ComputationId,
        statics: tuple[IndexLiteral, ...],
        arguments: tuple[HeldValue, ...],
    ) -> HeldValue:
        """Run a pure member computation of the module.

        Parameters
        ----------
        member : ComputationId
            The member.
        statics : tuple[IndexLiteral, ...]
            Its static binders' extents.
        arguments : tuple[HeldValue, ...]
            Its value arguments.

        Returns
        -------
        HeldValue
            What it returns.
        """
        name = next(item.name for item in self.module.computations if item.id == member)
        return run_named(
            self.module,
            name,
            arguments,
            static_arguments=statics,
            record_trace=False,
            numbers=self._numbers,
            distributions=TensorBackend(),
        ).value

    def _law(self, batch_shape: torch.Size) -> RuntimeDistribution:
        """The law as the reference machine holds it, over a batch.

        Parameters
        ----------
        batch_shape : torch.Size
            The batch the law is laid over.

        Returns
        -------
        RuntimeDistribution
            The law, its arguments expanded over the batch.
        """
        ranks = {
            parameter.name: type_rank(type_)
            for parameter, type_ in zip(
                self.family.contract.parameters,
                self.family.parameter_types,
                strict=True,
            )
        }
        return RuntimeDistribution(
            backend=self._backend,
            numbers=self._numbers,
            family=self.family.name,
            arguments={
                name: value.expand(
                    torch.Size(
                        (*batch_shape, *value.shape[value.ndim - ranks[name] :])
                    )
                )
                for name, value in self.arguments.items()
            },
            batch=tuple(batch_shape),
            ranks=ranks,
            natural=tuple(self.event_shape),
        )

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """Score values by the declared ``log_density``.

        Parameters
        ----------
        value : torch.Tensor
            Values shaped ``sample + batch + event``.

        Returns
        -------
        torch.Tensor
            One log density per sample and batch position.
        """
        event = len(self.event_shape)
        outer = value.shape[: value.ndim - event]
        law = self._law(torch.Size(outer))
        return self._backend.log_prob(
            law, _carried(self.family, value), keep_batch=True
        ).reshape(outer)

    def has_member(self, role: str) -> bool:
        """Whether the declaration gives a member.

        Parameters
        ----------
        role : str
            The member's role, such as ``log_cdf`` or ``mean``.

        Returns
        -------
        bool
            Whether the family gives it.
        """
        return self.family.member(role) is not None

    def _point(self, role: str, value: torch.Tensor, rank: int) -> torch.Tensor:
        """Evaluate a member that takes a point, at every position.

        Parameters
        ----------
        role : str
            ``log_cdf``, ``log_ccdf`` or ``quantile``.
        value : torch.Tensor
            Points shaped ``sample + batch`` followed by ``rank`` axes.
        rank : int
            The rank of one point.

        Returns
        -------
        torch.Tensor
            One result per sample and batch position.

        Raises
        ------
        NotImplementedError
            If the declaration does not give the member.
        """
        if not self.has_member(role):
            raise NotImplementedError(
                f"distribution {self.family.name!r} declares no {role} member"
            )
        outer = value.shape[: value.ndim - rank]
        law = self._law(torch.Size(outer))
        point = value if role == "quantile" else _carried(self.family, value)
        return self._backend.point_member(role, law, point).reshape(outer)

    def log_cdf(self, value: torch.Tensor) -> torch.Tensor:
        """The declared log distribution function.

        Parameters
        ----------
        value : torch.Tensor
            Points shaped ``sample + batch + event``.

        Returns
        -------
        torch.Tensor
            ``log P(X <= value)`` per sample and batch position.
        """
        return self._point("log_cdf", value, len(self.event_shape))

    def log_ccdf(self, value: torch.Tensor) -> torch.Tensor:
        """The declared log survival function.

        Parameters
        ----------
        value : torch.Tensor
            Points shaped ``sample + batch + event``.

        Returns
        -------
        torch.Tensor
            ``log P(X > value)`` per sample and batch position.
        """
        return self._point("log_ccdf", value, len(self.event_shape))

    def cdf(self, value: torch.Tensor) -> torch.Tensor:
        """The declared distribution function.

        Parameters
        ----------
        value : torch.Tensor
            Points shaped ``sample + batch + event``.

        Returns
        -------
        torch.Tensor
            ``P(X <= value)`` per sample and batch position.
        """
        return self.log_cdf(value).exp()

    def icdf(self, value: torch.Tensor) -> torch.Tensor:
        """The declared quantile function.

        Parameters
        ----------
        value : torch.Tensor
            Probabilities shaped ``sample + batch``.

        Returns
        -------
        torch.Tensor
            The quantile at each probability.
        """
        return self._point("quantile", value, 0)

    def _moment(self, role: str) -> torch.Tensor:
        """A declared moment over the batch.

        Parameters
        ----------
        role : str
            ``mean`` or ``variance``.

        Returns
        -------
        torch.Tensor
            The moment, shaped ``batch + event``.

        Raises
        ------
        NotImplementedError
            If the declaration does not give the member.
        """
        if not self.has_member(role):
            raise NotImplementedError(
                f"distribution {self.family.name!r} declares no {role} member"
            )
        law = self._law(self.batch_shape)
        return self._backend.moment(role, law).reshape(
            (*self.batch_shape, *self.event_shape)
        )

    @property
    def mean(self) -> torch.Tensor:
        """The declared mean.

        Returns
        -------
        torch.Tensor
            The mean, shaped ``batch + event``.
        """
        return self._moment("mean")

    @property
    def variance(self) -> torch.Tensor:
        """The declared variance.

        Returns
        -------
        torch.Tensor
            The variance, shaped ``batch + event``.
        """
        return self._moment("variance")

    def sample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        """Draw by running the declared ``sample`` member at every position.

        Parameters
        ----------
        sample_shape : torch.Size
            Leading sample axes.

        Returns
        -------
        torch.Tensor
            Draws shaped ``sample + batch + event``.
        """
        seed_reference_rng(int(torch.randint(0, 2**62, ()).item()))
        shape = torch.Size(tuple(sample_shape) + tuple(self.batch_shape))
        with torch.no_grad():
            law = self._law(shape)
            drawn = self._backend.sample(law, random.Random(0))
        return torch.as_tensor(drawn).reshape((*shape, *self.event_shape))


class DeclaredLawFactory:
    """The catalog implementation of a declared family.

    Parameters
    ----------
    module : QiecModule
        The checked module declaring the family.
    family : DeclaredFamily
        The declaration.
    """

    def __init__(self, module: QiecModule, family: DeclaredFamily) -> None:
        self.module = module
        self.family = family

    @property
    def support(self) -> constraints.Constraint:
        """The family's torch support.

        Returns
        -------
        torch.distributions.constraints.Constraint
            The declared support.
        """
        return declared_support(self.family)

    def at_event(
        self, arguments: Mapping[str, torch.Tensor], event_shape: tuple[int, ...]
    ) -> DeclaredTorchDistribution:
        """Build the law at named parameters and a value shape.

        Parameters
        ----------
        arguments : Mapping[str, torch.Tensor]
            The parameters by name.
        event_shape : tuple[int, ...]
            The extents of one value, as the checked program gives them.

        Returns
        -------
        DeclaredTorchDistribution
            The law.

        Raises
        ------
        ValueError
            If the shapes fix the declaration's binders inconsistently.
        """
        ranks = tuple(type_rank(type_) for type_ in self.family.parameter_types)
        names = tuple(parameter.name for parameter in self.family.contract.parameters)
        solve_binders(
            self.family.telescope,
            (*self.family.parameter_types, self.family.value_type),
            (
                *(
                    tuple(arguments[name].shape[arguments[name].ndim - rank :])
                    for name, rank in zip(names, ranks, strict=True)
                ),
                tuple(event_shape),
            ),
        )
        return DeclaredTorchDistribution(
            self.module, self.family, arguments, tuple(event_shape)
        )


__all__ = [
    "DeclaredLawFactory",
    "DeclaredTorchDistribution",
    "declared_support",
]
