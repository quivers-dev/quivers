"""Laws the reference backend computes with through their own backend.

The reference backend reads a nested law as a host law and computes with it
by the family tables. A law whose backend is not the tables', such as a law
of a family the module declares, is hosted by that backend instead: a
[`HostingBackend`][quivers.qiec.hosted_laws.HostingBackend] gives the host
form, which offers what the reference families ask of a nested law. A host
law that also gives its tails is a
[`TailedLaw`][quivers.qiec.hosted_laws.TailedLaw], and an interval of it is
measured by those tails rather than by integrating its density.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Literal, Protocol, overload, runtime_checkable

from quivers._lazy import lazy_module
from quivers._values import HeldValue

if TYPE_CHECKING:
    from quivers.qiec import distributions
else:
    distributions = lazy_module("quivers.qiec.distributions")


@runtime_checkable
class HostedLaw(Protocol):
    """A nested law the reference backend computes with by its own backend."""

    @property
    def family(self) -> str:
        """The family's name.

        Returns
        -------
        str
            The name.
        """
        ...

    @property
    def discrete(self) -> bool:
        """Whether the law has a mass function.

        Returns
        -------
        bool
            True for a discrete law.
        """
        ...

    @property
    def plated(self) -> bool:
        """Whether the law has batch or event axes.

        Returns
        -------
        bool
            True over a plate.
        """
        ...

    @property
    def batch(self) -> tuple[int, ...]:
        """The batch extents.

        Returns
        -------
        tuple[int, ...]
            The extents, outermost first.
        """
        ...

    @property
    def event(self) -> tuple[int, ...]:
        """The plate's event extents.

        Returns
        -------
        tuple[int, ...]
            The extents, outermost first.
        """
        ...

    def at(self, position: tuple[int, ...]) -> HostedLaw:
        """The law at a plate position.

        Parameters
        ----------
        position : tuple[int, ...]
            Leading plate indices.

        Returns
        -------
        HostedLaw
            The law with those plate axes dropped.
        """
        ...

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
        """The log density at a host point.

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
        ...

    def sample(self, rng: random.Random | None = None) -> HeldValue:
        """One draw as host numbers.

        Parameters
        ----------
        rng : random.Random or None
            The reference generator.

        Returns
        -------
        HeldValue
            The draw.
        """
        ...

    def log_mass(self) -> float:
        """The log total mass.

        Returns
        -------
        float
            Zero for a probability law.
        """
        ...


@runtime_checkable
class TailedLaw(HostedLaw, Protocol):
    """A hosted scalar law that gives its log distribution and survival functions."""

    def log_cdf(self, value: float) -> float:
        """``log P(X <= value)``.

        Parameters
        ----------
        value : float
            The point.

        Returns
        -------
        float
            The log probability.
        """
        ...

    def log_ccdf(self, value: float) -> float:
        """``log P(X > value)``.

        Parameters
        ----------
        value : float
            The point.

        Returns
        -------
        float
            The log probability.
        """
        ...


@runtime_checkable
class HostingBackend(Protocol):
    """A backend that gives the reference backend a host form of its laws."""

    def hosted(self, distribution: distributions.RuntimeDistribution) -> HostedLaw:
        """The host form of a law of this backend.

        Parameters
        ----------
        distribution : RuntimeDistribution
            The law.

        Returns
        -------
        HostedLaw
            Its host form.
        """
        ...


__all__ = ["HostedLaw", "HostingBackend", "TailedLaw"]
