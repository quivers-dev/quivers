"""Bijections as the reference machine holds and applies them.

The reference machine evaluates a
[`BijectorValue`][quivers.qiec.terms.BijectorValue] to a
[`HostBijector`][quivers.qiec.host_bijectors.HostBijector]: the
registered bijector's name with its evaluated arguments. A plated
pushforward reads the bijector at one plate position, as it reads every
other argument, by selecting the leading axes of each argument beyond its
parameter's rank. Applying the bijector builds the registered
implementation at that position and runs it in double precision on the
point, so a bijector's meaning is its implementation's, on every machine.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE
from quivers.qiec.bijectors import BijectorEntry, BijectorImplementation
from quivers.qiec._models import QiecModel

type HostPoint = float | int | tuple[HostPoint, ...]
"""A point or argument in host numbers: a number or nested tuples of them."""

type HeldArgument = HostPoint | torch.Tensor
"""An argument as the machine holds it, before or after host conversion."""


def _tensor(value: HeldArgument) -> torch.Tensor:
    """An argument or point as a double-precision tensor.

    Parameters
    ----------
    value : HeldArgument
        Host numbers or a tensor.

    Returns
    -------
    torch.Tensor
        The value in ``float64``.
    """
    return torch.as_tensor(value, dtype=torch.float64)


def _host(value: torch.Tensor) -> HostPoint:
    """A tensor as host numbers.

    Parameters
    ----------
    value : torch.Tensor
        The tensor.

    Returns
    -------
    HostPoint
        A float for a scalar, nested tuples of floats otherwise.
    """
    if value.ndim == 0:
        return float(value)
    return tuple(_host(item) for item in value)


def _rank(value: HeldArgument) -> int:
    """The tensor rank of an argument.

    Parameters
    ----------
    value : HeldArgument
        Host numbers or a tensor.

    Returns
    -------
    int
        Its number of axes.
    """
    if isinstance(value, torch.Tensor):
        return value.ndim
    rank = 0
    while isinstance(value, tuple) and value:
        rank += 1
        value = value[0]
    return rank


def _select(
    value: HeldArgument, position: Sequence[int], rank: int, plate: int
) -> HeldArgument:
    """An argument at one plate position, broadcasting shorter ranks.

    Parameters
    ----------
    value : HeldArgument
        The argument.
    position : Sequence[int]
        The plate position, outermost axis first.
    rank : int
        The parameter's own rank.
    plate : int
        The rank of the whole plate the position is a prefix of.

    Returns
    -------
    HeldArgument
        The argument when it has no plate axis, else its entry there.

    Raises
    ------
    ValueError
        If the argument has some of the plate's axes and not the others.
    """
    leading = _rank(value) - rank
    if leading <= 0:
        return value
    if leading != plate:
        raise ValueError(
            f"a bijector's argument has {leading} of the {plate} axes of its draw, "
            "and is not laid out over them"
        )
    for index in position:
        value = value[index]  # type: ignore[index]
    return value


class HostBijector(QiecModel):
    """A bijector with evaluated arguments.

    Parameters
    ----------
    name
        The bijector's name.
    entry
        The bijector: a registered one, or one the module declares.
    arguments
        Each parameter's value, as a tensor or host numbers, which may
        carry leading plate axes beyond the parameter's rank.
    ranks
        Each parameter's own rank, from the contract.
    inverted
        Whether the bijection is the bijector's inverse.
    """

    name: str
    entry: BijectorEntry = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    arguments: Mapping[str, HeldArgument] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    ranks: Mapping[str, int] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    inverted: bool = False

    def at(self, position: Sequence[int], plate: int) -> HostBijector:
        """The bijector at one plate position.

        Parameters
        ----------
        position : Sequence[int]
            The position, outermost axis first.
        plate : int
            The rank of the whole plate.

        Returns
        -------
        HostBijector
            The bijector with each argument's plate axes selected.
        """
        return HostBijector(
            name=self.name,
            entry=self.entry,
            arguments={
                name: _select(value, position, self.ranks.get(name, 0), plate)
                for name, value in self.arguments.items()
            },
            ranks=self.ranks,
            inverted=self.inverted,
        )

    def hosted(self) -> HostBijector:
        """The bijector with its arguments in host numbers.

        Returns
        -------
        HostBijector
            The same bijector; tensor arguments become nested floats.
        """
        return HostBijector(
            name=self.name,
            entry=self.entry,
            arguments={
                name: _host(value) if isinstance(value, torch.Tensor) else value
                for name, value in self.arguments.items()
            },
            ranks=self.ranks,
            inverted=self.inverted,
        )

    def implementation(self) -> BijectorImplementation:
        """The bijector's implementation built at these arguments.

        Returns
        -------
        BijectorImplementation
            The bijector, with integer parameters as integers and every
            other parameter as a double-precision tensor.
        """
        entry = self.entry
        arguments: dict[str, int | torch.Tensor] = {}
        for parameter in entry.contract.parameters:
            value = self.arguments[parameter.name]
            arguments[parameter.name] = (
                int(value)
                if "integer" in parameter.constraint and isinstance(value, int | float)
                else _tensor(value)
            )
        return entry.factory(**arguments)

    def event_rank(self) -> int:
        """How many trailing axes the bijection maps jointly.

        Returns
        -------
        int
            The contract's event rank.
        """
        return self.entry.contract.event_rank

    def forward(self, point: HostPoint) -> HostPoint:
        """The bijection at a point.

        Parameters
        ----------
        point : HostPoint
            A point of the domain.

        Returns
        -------
        HostPoint
            Its image.
        """
        bijector = self.implementation()
        value = _tensor(point)
        return _host(
            bijector.inverse(value) if self.inverted else bijector.forward(value)
        )

    def inverse(self, point: HostPoint) -> HostPoint:
        """The inverse of the bijection at a point.

        Parameters
        ----------
        point : HostPoint
            A point of the codomain.

        Returns
        -------
        HostPoint
            Its preimage.

        Raises
        ------
        ValueError
            If the inverse requires a point in the open simplex.
        """
        from quivers._simplex import open_simplex

        bijector = self.implementation()
        value = _tensor(point)
        contract = self.entry.contract
        image = contract.domain if self.inverted else contract.codomain
        if image == "simplex" and not bool(open_simplex(value).all()):
            raise ValueError("the inverse requires a point in the open simplex")
        return _host(
            bijector.forward(value) if self.inverted else bijector.inverse(value)
        )

    def inverse_log_det_jacobian(self, point: HostPoint) -> float:
        """The log absolute Jacobian determinant of the inverse at a point.

        Entrywise bijections sum their log derivatives over the point's
        entries; a bijection on trailing axes gives one value per point.

        Parameters
        ----------
        point : HostPoint
            A point of the codomain.

        Returns
        -------
        float
            The log absolute determinant, ``-inf`` where it vanishes.
        """
        bijector = self.implementation()
        value = _tensor(point)
        log_det = (
            bijector.forward_log_det_jacobian(value)
            if self.inverted
            else bijector.inverse_log_det_jacobian(value)
        )
        total = float(log_det.sum())
        return total if not math.isnan(total) else -math.inf

    def interval_preimage(self, low: float, high: float) -> tuple[float, float]:
        """The interval the bijection sends onto ``[low, high]``.

        Parameters
        ----------
        low, high : float
            Bounds in the codomain, possibly infinite.

        Returns
        -------
        tuple[float, float]
            Bounds in the domain.

        Raises
        ------
        NotImplementedError
            If the bijection is not a known increasing scalar map.
        """
        bijector = self.implementation()
        bounds = (_tensor(low), _tensor(high))
        before, after = (
            bijector.interval_image(*bounds)
            if self.inverted
            else bijector.interval_preimage(*bounds)
        )
        return float(before), float(after)


__all__ = ["HeldArgument", "HostBijector", "HostPoint"]
