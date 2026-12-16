"""Host sampleables: a torch morphism applied to an input, as a distribution.

A `MonadicProgram` step draws from a `ContinuousMorphism` at an input
tensor. The kernel's ``Random.sample`` request takes a sampleable value,
so the pair is wrapped as one: `TorchSampleable` offers the sampling
and scoring interface the prelude handlers use and keeps the morphism
and input a strategy or a trace may want to read.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_IDENTITY, ValueModel
from quivers.continuous.morphisms import ContinuousMorphism, MarginalizedFactor
from quivers.continuous.spaces import ContinuousSpace
from quivers.continuous.parameter_parts import ParameterParts, PartsDensity


def draw_rank(morphism: ContinuousMorphism) -> int:
    """The rank of one draw from a morphism: its batch rows, then its codomain.

    Parameters
    ----------
    morphism : ContinuousMorphism
        The morphism drawn from.

    Returns
    -------
    int
        Two for a continuous codomain, one draw of ``dim`` entries per
        row; one for a finite one, an index per row.
    """
    return 2 if isinstance(morphism.codomain, ContinuousSpace) else 1


class TorchSampleable(ValueModel):
    """A morphism applied to an input, offered to the kernel as a sampleable.

    Parameters
    ----------
    morphism
        The morphism the site draws from, under whatever parameters the
        run's ``Param`` handlers answered.
    input
        The input tensor the morphism is conditioned on, carrying the
        batch axis.
    declared
        The morphism as the program declares it, which a trace records
        and a strategy reads the family of; the drawing morphism itself
        when no parameter store rebinds it.
    raw_morphism
        The parameterized response distribution before likelihood weighting
        or observation subsampling, used for raw likelihood extraction.
    parts
        The family's parameters the input packs, when the step passes
        them as parts; a morphism that scores parts scores a value at
        them rather than at the packed input.
    """

    morphism: ContinuousMorphism = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    input: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    declared: ContinuousMorphism = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    raw_morphism: ContinuousMorphism = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    parts: ParameterParts | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def __init__(
        self,
        *,
        morphism: ContinuousMorphism,
        input: torch.Tensor,
        declared: ContinuousMorphism | None = None,
        raw_morphism: ContinuousMorphism | None = None,
        parts: ParameterParts | None = None,
    ) -> None:
        """Construct a sampleable holding live runtime references by identity.

        Parameters
        ----------
        morphism : ContinuousMorphism
            The morphism used for sampling and scoring.
        input : torch.Tensor
            The tensor conditioning the morphism.
        declared : ContinuousMorphism or None
            The declared site morphism, defaulting to the sampling morphism.
        raw_morphism : ContinuousMorphism or None
            The unweighted response morphism, defaulting to the sampling morphism.
        parts : ParameterParts or None
            The parameters the input packs, when passed as parts.

        Raises
        ------
        didactic.ValidationError
            If the runtime fields have incompatible types.
        """
        initialize = cast("Callable[..., None]", super().__init__)
        initialize(
            morphism=morphism,
            input=input,
            declared=morphism if declared is None else declared,
            raw_morphism=morphism if raw_morphism is None else raw_morphism,
            parts=parts,
        )

    @dx.model_validator()
    def _check_runtime_fields(self) -> None:
        """Validate live morphisms and the conditioning tensor.

        Raises
        ------
        TypeError
            If either morphism or the input has an incompatible type.
        """
        if not isinstance(self.morphism, ContinuousMorphism) or not isinstance(
            self.declared, ContinuousMorphism
        ):
            raise TypeError("sampleable morphisms must be ContinuousMorphism values")
        if not isinstance(self.input, torch.Tensor):
            raise TypeError("sampleable input must be a torch.Tensor")
        if not isinstance(self.raw_morphism, ContinuousMorphism):
            raise TypeError("the raw sampleable morphism must be a ContinuousMorphism")

    @property
    def draw_rank(self) -> int:
        """The rank of one draw: its batch rows, then the codomain's axis.

        Returns
        -------
        int
            Two for a continuous codomain, one draw of ``dim`` entries per
            row; one for a finite one, an index per row.
        """
        return draw_rank(self.morphism)

    @property
    def rows(self) -> int:
        """How many leading axes of a draw are its rows.

        Returns
        -------
        int
            One: a draw's leading axis holds one value per batch row, and
            a stacked site's value keeps it before its occurrence axes.
        """
        return 1

    def rsample(self) -> torch.Tensor:
        """Draw a reparameterised sample.

        Returns
        -------
        torch.Tensor
            One draw per batch row.
        """
        return self.morphism.rsample(self.input)

    def sample(self) -> torch.Tensor:
        """Draw a sample.

        Returns
        -------
        torch.Tensor
            One draw per batch row.
        """
        return self.morphism.rsample(self.input)

    def log_prob(self, value: torch.Tensor) -> torch.Tensor:
        """Score a value under the morphism at the input.

        Parameters
        ----------
        value : torch.Tensor
            The value, one per batch row.

        Returns
        -------
        torch.Tensor
            The log density per batch row.
        """
        if self.parts is not None and isinstance(self.morphism, PartsDensity):
            return self.morphism.log_prob_parts(self.parts, value)
        return self.morphism.log_prob(self.input, value)

    def parameters(self) -> dict[str, torch.Tensor]:
        """The distribution parameters the morphism computes at the input.

        Returns
        -------
        dict[str, torch.Tensor]
            The named parameters of the torch distribution the morphism
            builds, or ``loc`` and ``scale`` for a morphism that exposes
            only a location-scale pair.

        Raises
        ------
        TypeError
            If the morphism exposes neither a distribution builder nor a
            location-scale pair.
        """
        get_dist = getattr(self.morphism, "_get_dist", None)
        if callable(get_dist):
            distribution = get_dist(self.input)
            return {
                name: getattr(distribution, name)
                for name in distribution.arg_constraints
                if hasattr(distribution, name)
            }
        get_params = getattr(self.morphism, "_get_params", None)
        if callable(get_params):
            loc, scale = get_params(self.input)
            return {"loc": loc, "scale": scale}
        raise TypeError(
            f"{type(self.morphism).__name__} exposes no distribution parameters"
        )

    def raw_log_prob_pointwise(self, value: torch.Tensor) -> torch.Tensor:
        """Read the response density before likelihood weighting or subsampling.

        Parameters
        ----------
        value : torch.Tensor
            The observed response values.

        Returns
        -------
        torch.Tensor
            Raw log densities, one per observation row when the family has
            a plate, with event dimensions reduced.

        Raises
        ------
        TypeError
            If the site is the response of a marginalized block, whose
            density the units of the block's score hold.
        """
        if isinstance(self.declared, MarginalizedFactor):
            raise TypeError(
                "this observation has no density of its own: the score of the "
                "block that sums its latent out holds it, by unit"
            )
        pointwise = getattr(self.raw_morphism, "log_prob_pointwise", None)
        if callable(pointwise):
            result = pointwise(self.input, value)
            assert isinstance(result, torch.Tensor)
            return result
        return self.raw_morphism.log_prob(self.input, value)


__all__ = ["TorchSampleable", "draw_rank"]
