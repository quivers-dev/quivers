"""The compiled runtime's law of a distribution family a module declares.

A declared family has no native torch implementation: its density and
sampler are computations of the checked module. The compiled runtime builds
a [`DeclaredTorchDistribution`][quivers.continuous.declared_laws.DeclaredTorchDistribution]
for each draw or observation of one. Its ``log_prob`` runs the
``log_density`` member at every batch position through the reference
evaluator over the torch backend, so the score keeps its gradient in the
parameters. A member of scalar real arithmetic can run on broadcast
tensors of the parameters and points. The ``sample`` member draws from
torch's generator and records no inner sites.

[`DeclaredLawFactory`][quivers.continuous.declared_laws.DeclaredLawFactory]
is the implementation a [`FamilyCatalog`][quivers.family_catalog.FamilyCatalog] holds for a
declared family; unlike a parameter-only factory it receives the event
shape the checked program gives the draw, since a declared value's extents
may be fixed by no parameter.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from torch.distributions import Distribution, constraints
from torch._C._functorch import is_functorch_wrapped_tensor

from quivers._lazy import lazy_module
from quivers._positions import evaluating
from quivers.continuous.tensor_backend import TensorBackend
from quivers.qiec.declared_families import DeclaredFamily, solve_binders, type_rank
from quivers.qiec.declared_runtime import DeclaredFamilyBackend
from quivers.qiec.distributions import RuntimeDistribution, seed_reference_rng
from quivers.qiec.execution import run_named
from quivers.qiec.evaluator import Evaluator, RuntimeAttachments, RuntimeRecord
from quivers.qiec.kinds import NAT
from quivers.qiec.module import QiecModule
from quivers.qiec.identifiers import ComputationId
from quivers.qiec.program_runtime import computation_runtime
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.canonical import tensor_shape
from quivers.qiec.terms import (
    Bind,
    LetBinding,
    LetValue,
    LiteralValue,
    Local,
    PrimitiveApplication,
    Return,
    Value,
    Var,
)
from quivers.qiec.types import BOOL, INT, REAL, IndexLiteral
from quivers._values import HeldValue

if TYPE_CHECKING:
    from quivers import special as _special
else:
    _special = lazy_module("quivers.special")

_SUPPORTS: Mapping[str, constraints.Constraint] = {
    "real": constraints.real,
    "positive": constraints.positive,
    "extended_positive": constraints.positive,
    "unit_interval": constraints.unit_interval,
    "integer": constraints.integer_interval(-(2**62), 2**62),
    "nonnegative_integer": constraints.nonnegative_integer,
    "boolean": constraints.boolean,
}
"""The torch constraint of each support a declaration may name."""


def support_constraint(support: str) -> constraints.Constraint:
    """The torch constraint of a support a declaration names.

    Parameters
    ----------
    support : str
        The support, such as ``real`` or ``positive``.

    Returns
    -------
    torch.distributions.constraints.Constraint
        Its constraint, for one entry.

    Raises
    ------
    ValueError
        If the support has no torch constraint.
    """
    constraint = _SUPPORTS.get(support)
    if constraint is None:
        raise ValueError(
            f"the support {support!r} has no constraint in the compiled runtime; "
            f"the supports are {', '.join(sorted(_SUPPORTS))}"
        )
    return constraint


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
    try:
        support = support_constraint(family.contract.support)
    except ValueError as error:
        raise ValueError(f"distribution {family.name!r}: {error}") from error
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


INTERVAL_NODES = 256
"""Gauss-Legendre nodes of an interval integral of a declared density."""


def _endpoint(
    value: torch.Tensor | float | None,
    unbounded: float,
    batch: torch.Size,
    reference: torch.Tensor,
) -> torch.Tensor:
    """An interval endpoint laid over the batch.

    Parameters
    ----------
    value : torch.Tensor or float or None
        The endpoint; ``None`` is unbounded.
    unbounded : float
        The endpoint an absent one stands for.
    batch : torch.Size
        The batch.
    reference : torch.Tensor
        A tensor whose dtype and device the endpoint takes.

    Returns
    -------
    torch.Tensor
        The endpoint over the batch.
    """
    dtype = reference.dtype if reference.is_floating_point() else torch.float64
    tensor = torch.as_tensor(
        unbounded if value is None else value, dtype=dtype, device=reference.device
    )
    return tensor.expand(batch).clone()


def _log_difference(larger: torch.Tensor, smaller: torch.Tensor) -> torch.Tensor:
    """``log(exp(larger) - exp(smaller))``, exact zero kept.

    Parameters
    ----------
    larger, smaller : torch.Tensor
        Log masses.

    Returns
    -------
    torch.Tensor
        The log of their positive difference, or negative infinity.
    """
    positive = smaller < larger
    safe_larger = torch.where(positive, larger, torch.zeros_like(larger))
    safe_smaller = torch.where(positive, smaller, -torch.ones_like(smaller))
    gap = safe_smaller - safe_larger
    result = safe_larger + torch.where(
        gap > -0.6931471805599453,
        torch.log(-torch.expm1(gap)),
        torch.log1p(-torch.exp(gap)),
    )
    return torch.where(positive, result, torch.full_like(result, -torch.inf))


_POINTWISE_REAL = frozenset(
    {"add_real", "sub_real", "mul_real", "div_real", "neg_real", "log"}
)
"""Real primitives that keep the axis of each position independent."""


def _pointwise_real(value: Value) -> bool:
    """Check whether a scalar real expression can broadcast every operation.

    Parameters
    ----------
    value : Value
        A checked value in the density member.

    Returns
    -------
    bool
        Whether the value preserves scalar real arithmetic at every point.
    """
    if isinstance(value, Var):
        return value.local.type == REAL
    if isinstance(value, LiteralValue):
        return value.type == REAL
    if isinstance(value, LetValue):
        return all(_pointwise_real(binding.value) for binding in value.bindings) and (
            _pointwise_real(value.body)
        )
    return isinstance(value, PrimitiveApplication) and (
        value.name in _POINTWISE_REAL and all(map(_pointwise_real, value.arguments))
    )


type _ScalarDensity = tuple[tuple[Local, ...], Value]
"""The checked parameters and value of a density that broadcasts pointwise."""


def _scalar_density(
    module: QiecModule, family: DeclaredFamily
) -> _ScalarDensity | None:
    """Read a declared density as one pure, pointwise real value if possible.

    Parameters
    ----------
    module : QiecModule
        The checked module containing the member.
    family : DeclaredFamily
        The family declaring the density.

    Returns
    -------
    _ScalarDensity or None
        A value with the member's bindings and its parameters, when the
        member only evaluates scalar real arithmetic.
    """
    if family.value_type != REAL or any(
        type_ != REAL for type_ in family.parameter_types
    ):
        return None
    member = family.member("log_density")
    named = next((item for item in module.computations if item.id == member), None)
    if named is None or named.telescope or named.type.result != REAL:
        return None
    body = named.body
    bindings: list[LetBinding] = []
    while isinstance(body, Bind) and isinstance(body.first, Return):
        if not _pointwise_real(body.first.value):
            return None
        bindings.append(LetBinding(binder=body.binder, value=body.first.value))
        body = body.then
    if not isinstance(body, Return) or not _pointwise_real(body.value):
        return None
    value = (
        LetValue(bindings=tuple(bindings), body=body.value, result_type=REAL)
        if bindings
        else body.value
    )
    return named.parameters, value


class DeclaredTorchDistribution(Distribution):
    """A law of a declared family, scored and sampled through its members.

    Parameters
    ----------
    module : QiecModule
        The checked module declaring the family.
    family : DeclaredFamily
        The declaration.
    arguments : Mapping[str, torch.Tensor or RuntimeRecord]
        The parameters by name, each with leading batch axes.
    event_shape : tuple[int, ...]
        The extents of one value.
    density : _ScalarDensity or None
        The density member when it can be evaluated by broadcasting.
    static_arguments : tuple[IndexLiteral, ...]
        The sizes written for the static binders, or none when the shapes
        fix them.
    """

    has_rsample = False

    def __init__(
        self,
        module: QiecModule,
        family: DeclaredFamily,
        arguments: Mapping[str, torch.Tensor | RuntimeRecord],
        event_shape: tuple[int, ...],
        density: _ScalarDensity | None = None,
        static_arguments: tuple[IndexLiteral, ...] = (),
    ) -> None:
        self.module = module
        self.family = family
        self._density = density
        self.arguments = dict(arguments)
        ranks = tuple(type_rank(type_) for type_ in family.parameter_types)
        names = tuple(parameter.name for parameter in family.contract.parameters)
        batches = [
            value.shape[: value.ndim - rank]
            for name, rank in zip(names, ranks, strict=True)
            if isinstance(value := self.arguments[name], torch.Tensor)
        ]
        batch_shape = torch.broadcast_shapes(*batches) if batches else torch.Size()
        self._support = declared_support(family)
        floating = next(
            (
                value
                for value in self.arguments.values()
                if isinstance(value, torch.Tensor) and value.is_floating_point()
            ),
            None,
        )
        self._numbers = (
            NumberDomain() if floating is None else NumberDomain.of(floating)
        )
        self._backend = DeclaredFamilyBackend(
            module, family, self._evaluate, TensorBackend(), static_arguments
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
            runtime=computation_runtime(self.module, name),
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
                name: value
                if isinstance(value, RuntimeRecord)
                else value.expand(
                    torch.Size((*batch_shape, *value.shape[value.ndim - ranks[name] :]))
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
        if self._density is not None and not event and not evaluating():
            density = self._pointwise_score(value)
            if density is not None:
                return density
        law = self._law(torch.Size(outer))
        return self._backend.log_prob(
            law, _carried(self.family, value), keep_batch=True
        ).reshape(outer)

    def _pointwise_score(self, value: torch.Tensor) -> torch.Tensor | None:
        """Score a broadcast plate through the checked real primitives.

        Parameters
        ----------
        value : torch.Tensor
            The scalar points, shaped by the plate.

        Returns
        -------
        torch.Tensor or None
            One density per point, or ``None`` to use the mapped member
            and its usual diagnostics.
        """
        assert self._density is not None
        arguments = tuple(
            self.arguments[parameter.name]
            for parameter in self.family.contract.parameters
        )
        if any(isinstance(item, RuntimeRecord) for item in arguments):
            return None
        operands = (*arguments, value)
        if not value.numel() or any(
            type(tensor) is not torch.Tensor
            or tensor.dtype != self._numbers.real_dtype
            or tensor.device != self._numbers.torch_device
            or tensor.layout != torch.strided
            or is_functorch_wrapped_tensor(tensor)
            for tensor in operands
        ):
            return None
        parameters, expression = self._density
        try:
            if (
                torch.broadcast_shapes(*(tensor.shape for tensor in operands))
                != value.shape
            ):
                return None
            machine = Evaluator(RuntimeAttachments(numbers=self._numbers))
            score = machine.evaluate_value(
                expression, dict(zip(parameters, operands, strict=True))
            )
        except RuntimeError, ValueError:
            # The mapped member reports which check failed on the plate.
            return None
        assert isinstance(score, torch.Tensor)
        # The mapped scalar law reduces a final one-entry channel. Adding
        # positive zero preserves its zero sign and gives a fresh result.
        return score.expand(value.shape) + 0.0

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

    def log_interval_mass(
        self,
        low: torch.Tensor | float | None,
        high: torch.Tensor | float | None,
        *,
        lower_closed: bool | torch.Tensor = True,
        upper_closed: bool | torch.Tensor = True,
    ) -> torch.Tensor:
        """The log mass of an interval, per batch position.

        A declaration that gives ``log_cdf`` and ``log_ccdf`` is measured by
        them: each endpoint gives the log probability below and above it,
        moved for a discrete family to the integer cutoff its closedness
        names, and the mass is the difference of whichever pair is larger.
        Otherwise a continuous family's density is integrated by
        Gauss-Legendre quadrature and a discrete family's mass summed.

        Parameters
        ----------
        low, high : torch.Tensor or float or None
            The endpoints, broadcast over the batch; ``None`` is unbounded.
        lower_closed, upper_closed : bool or torch.Tensor
            Whether each endpoint belongs to the interval.

        Returns
        -------
        torch.Tensor
            The log mass, shaped like the batch.

        Raises
        ------
        NotImplementedError
            If the family's values are not scalars.
        """
        if self.event_shape:
            raise NotImplementedError(
                f"distribution {self.family.name!r} has vector values, whose "
                "intervals need a joint rectangle probability"
            )
        reference = next(
            (
                value
                for value in self.arguments.values()
                if isinstance(value, torch.Tensor) and value.is_floating_point()
            ),
            torch.zeros((), dtype=torch.float64),
        )
        shape = torch.broadcast_shapes(
            self.batch_shape,
            *(
                torch.as_tensor(end).shape
                for end in (low, high, lower_closed, upper_closed)
                if end is not None
            ),
        )
        lower = _endpoint(low, -torch.inf, shape, reference)
        upper = _endpoint(high, torch.inf, shape, reference)
        lower_open = ~torch.as_tensor(lower_closed, device=reference.device).expand(
            shape
        )
        upper_in = torch.as_tensor(upper_closed, device=reference.device).expand(shape)
        if self.has_member("log_cdf") and self.has_member("log_ccdf"):
            low_cdf, low_sf = self._tails(lower, lower_open)
            high_cdf, high_sf = self._tails(upper, upper_in)
            return torch.where(
                high_cdf < low_sf,
                _log_difference(high_cdf, low_cdf),
                _log_difference(low_sf, high_sf),
            )
        if self._support.is_discrete:
            return self._summed(lower, upper, lower_open, upper_in)
        return self._integrated(lower, upper)

    def _tails(
        self, value: torch.Tensor, closed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Log probabilities at or below an endpoint's cutoff, and above it.

        Parameters
        ----------
        value : torch.Tensor
            The endpoints over the batch.
        closed : torch.Tensor
            Whether the lower half-line includes each endpoint.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            ``log P(X <= c)`` and ``log P(X > c)``.
        """
        cutoff = value
        if self._support.is_discrete:
            cutoff = torch.where(closed, value.floor(), value.ceil() - 1)
        finite = torch.isfinite(cutoff)
        safe = torch.where(finite, cutoff, torch.zeros_like(cutoff))
        log_cdf = self.log_cdf(safe)
        log_ccdf = self.log_ccdf(safe)
        below = cutoff == -torch.inf
        above = cutoff == torch.inf
        zero = torch.zeros_like(log_cdf)
        return (
            torch.where(below, -torch.inf, torch.where(above, zero, log_cdf)),
            torch.where(above, -torch.inf, torch.where(below, zero, log_ccdf)),
        )

    def _integrated(self, lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
        """The log integral of the density over each position's interval.

        Each finite end is kept and each infinite end is reached by the map
        ``x = a + u / (1 - u)`` (or its reflection), so every rule runs on
        ``(0, 1)``.

        Parameters
        ----------
        lower, upper : torch.Tensor
            The endpoints over the batch.

        Returns
        -------
        torch.Tensor
            The log mass over the batch.
        """

        t, w = _special.gauss_legendre(
            INTERVAL_NODES, dtype=torch.float64, device=lower.device
        )
        u = (0.5 * (t + 1.0)).to(dtype=lower.dtype)
        weights = (0.5 * w).to(dtype=lower.dtype)
        shape = (INTERVAL_NODES, *([1] * lower.ndim))
        u = u.reshape(shape)
        weights = weights.reshape(shape)
        both = torch.isfinite(lower) & torch.isfinite(upper)
        left = ~torch.isfinite(lower) & torch.isfinite(upper)
        right = torch.isfinite(lower) & ~torch.isfinite(upper)
        anchor = torch.where(
            torch.isfinite(lower), lower, torch.where(torch.isfinite(upper), upper, 0.0)
        )
        width = torch.where(both, upper - lower, torch.ones_like(lower))
        stretch = u / (1.0 - u)
        jacobian_open = 1.0 / (1.0 - u) ** 2
        points = torch.where(
            both,
            lower + width * u,
            torch.where(
                left,
                anchor - stretch,
                torch.where(
                    right,
                    anchor + stretch,
                    (2.0 * u - 1.0) / (1.0 - (2.0 * u - 1.0) ** 2),
                ),
            ),
        )
        line = 2.0 * u - 1.0
        jacobian = torch.where(
            both,
            width.expand_as(points),
            torch.where(
                left | right,
                jacobian_open.expand_as(points),
                2.0 * (1.0 + line * line) / (1.0 - line * line) ** 2,
            ),
        )
        density = self.log_prob(points).exp()
        return torch.log((density * jacobian * weights).sum(0))

    def _summed(
        self,
        lower: torch.Tensor,
        upper: torch.Tensor,
        lower_open: torch.Tensor,
        upper_in: torch.Tensor,
    ) -> torch.Tensor:
        """The log mass of each position's integers in its interval.

        The integers run from the least the interval holds, or from the
        support's floor when it is unbounded below, upward until the
        interval ends or the terms left are negligible.

        Parameters
        ----------
        lower, upper : torch.Tensor
            The endpoints over the batch.
        lower_open : torch.Tensor
            Whether each lower endpoint is excluded.
        upper_in : torch.Tensor
            Whether each upper endpoint is included.

        Returns
        -------
        torch.Tensor
            The log mass over the batch.

        Raises
        ------
        NotImplementedError
            If an interval is unbounded below on a support that is too.
        """
        start = torch.where(lower_open, lower.floor() + 1, lower.ceil())
        stop = torch.where(upper_in, upper.floor(), upper.ceil() - 1)
        floor = (
            0.0
            if self.family.contract.support in {"nonnegative_integer", "boolean"}
            else None
        )
        if floor is None and bool((start == -torch.inf).any()):
            raise NotImplementedError(
                f"distribution {self.family.name!r} is integer-valued without a "
                "lower bound; an interval unbounded below needs its log_cdf and "
                "log_ccdf members"
            )
        start = torch.where(start == -torch.inf, torch.full_like(start, 0.0), start)
        total = torch.full_like(start, -torch.inf)
        count = start.clone()
        for _ in range(100000):
            active = count <= stop
            if not bool(active.any()):
                return total
            term = self.log_prob(torch.where(active, count, start))
            term = torch.where(active, term, -torch.inf)
            total = torch.logaddexp(total, term)
            if bool(
                (~torch.isfinite(stop) & (term < total - 40)).all()
                & (count - start > 50).all()
            ):
                return total
            count = count + 1
        raise ValueError(
            f"the interval mass of distribution {self.family.name!r} exhausted "
            "its summation budget"
        )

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
        self._density = _scalar_density(module, family)

    @property
    def broadcasts_density(self) -> bool:
        """Whether the member scores scalar real arguments by broadcasting."""
        return self._density is not None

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
        self,
        arguments: Mapping[str, torch.Tensor | RuntimeRecord],
        event_shape: tuple[int, ...],
        static_arguments: tuple[int, ...] = (),
    ) -> DeclaredTorchDistribution:
        """Build the law at named parameters and a value shape.

        Parameters
        ----------
        arguments : Mapping[str, torch.Tensor or RuntimeRecord]
            The parameters by name.
        event_shape : tuple[int, ...]
            The extents of one value, as the checked program gives them.
        static_arguments : tuple[int, ...]
            One size per static binder, in the order of the telescope, or
            none when the shapes fix them.

        Returns
        -------
        DeclaredTorchDistribution
            The law.

        Raises
        ------
        ValueError
            If the shapes and the static arguments fix the declaration's
            binders inconsistently, or neither fixes one.
        """
        ranks = tuple(type_rank(type_) for type_ in self.family.parameter_types)
        names = tuple(parameter.name for parameter in self.family.contract.parameters)
        written = tuple(IndexLiteral(value=size, sort=NAT) for size in static_arguments)
        solve_binders(
            self.family.telescope,
            (*self.family.parameter_types, self.family.value_type),
            (
                *(
                    tuple(value.shape[value.ndim - rank :])
                    if isinstance(value := arguments[name], torch.Tensor)
                    else None
                    for name, rank in zip(names, ranks, strict=True)
                ),
                tuple(event_shape),
            ),
            written,
        )
        return DeclaredTorchDistribution(
            self.module,
            self.family,
            arguments,
            tuple(event_shape),
            self._density,
            written,
        )


__all__ = [
    "DeclaredLawFactory",
    "DeclaredTorchDistribution",
    "declared_support",
    "support_constraint",
]
