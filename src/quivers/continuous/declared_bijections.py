"""The compiled runtime's bijector for a bijection a module declares.

A declared bijector has no torch implementation of its own: its map, its
inverse, and its log absolute Jacobian determinant are computations of the
checked module. [`DeclaredTorchBijector`][quivers.continuous.declared_bijections.DeclaredTorchBijector]
is a [`Bijector`][quivers.continuous.bijectors.Bijector] whose primitives
run those members through the reference evaluator over torch numbers, so a
pushforward through it keeps its gradient in the parameters and the points.
[`declared_bijector_catalog_entry`][quivers.continuous.declared_bijections.declared_bijector_catalog_entry]
is the entry a [`FamilyCatalog`][quivers.family_catalog.FamilyCatalog]
holds for it.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor

from quivers.continuous._batch_selection import select_parameter
from quivers.continuous.bijectors import Bijector
from quivers.qiec.bijectors import BijectorEntry
from quivers.qiec.declared_bijectors import DeclaredBijection, declared_bijector_entry
from quivers.qiec.declared_families import DeclaredBijector, type_rank
from quivers.qiec.module import QiecModule


class DeclaredTorchBijector(Bijector):
    """A declared bijection at given parameters, as a compiled bijector.

    Parameters
    ----------
    module : QiecModule
        The checked module declaring it.
    bijector : DeclaredBijector
        The declaration.
    parameters : Mapping[str, Tensor | int]
        Its parameters by name, each with its own axes trailing any batch
        axes.
    """

    _batch_parameter_names = ()

    def __init__(
        self,
        module: QiecModule,
        bijector: DeclaredBijector,
        parameters: Mapping[str, Tensor | int],
    ) -> None:
        self.module = module
        self.bijector = bijector
        self.parameters = dict(parameters)
        self._bijection = DeclaredBijection(module, bijector, parameters)
        self.jacobian_event_dim = self._bijection.domain_rank

    def forward(self, x: Tensor) -> Tensor:
        """The declared map at points of the domain.

        Parameters
        ----------
        x : Tensor
            Points, with leading axes.

        Returns
        -------
        Tensor
            Their images.
        """
        return self._bijection.forward(x)

    def inverse(self, y: Tensor) -> Tensor:
        """The declared inverse at points of the codomain.

        Parameters
        ----------
        y : Tensor
            Points, with leading axes.

        Returns
        -------
        Tensor
            Their preimages.
        """
        return self._bijection.inverse(y)

    def forward_log_det_jacobian(self, x: Tensor) -> Tensor:
        """The declared log absolute Jacobian determinant at ``x``.

        Parameters
        ----------
        x : Tensor
            Points of the domain, with leading axes.

        Returns
        -------
        Tensor
            One value per point.
        """
        return self._bijection.forward_log_det_jacobian(x)

    def inverse_log_det_jacobian(self, y: Tensor) -> Tensor:
        """The log absolute Jacobian determinant of the inverse at ``y``.

        Parameters
        ----------
        y : Tensor
            Points of the codomain, with leading axes.

        Returns
        -------
        Tensor
            One value per point.
        """
        return self._bijection.inverse_log_det_jacobian(y)

    def forward_shape(self, shape: torch.Size) -> torch.Size:
        """The shape of the images of points of a shape.

        Parameters
        ----------
        shape : torch.Size
            Leading axes, then one point of the domain.

        Returns
        -------
        torch.Size
            The same leading axes, then one point of the codomain.
        """
        rank = self._bijection.domain_rank
        leading, own = (
            tuple(shape[: len(shape) - rank]),
            tuple(shape[len(shape) - rank :]),
        )
        return torch.Size((*leading, *self._bijection.image_shape(own)))

    def inverse_shape(self, shape: torch.Size) -> torch.Size:
        """The shape of the preimages of points of a shape.

        Parameters
        ----------
        shape : torch.Size
            Leading axes, then one point of the codomain.

        Returns
        -------
        torch.Size
            The same leading axes, then one point of the domain.
        """
        rank = self._bijection.codomain_rank
        leading, own = (
            tuple(shape[: len(shape) - rank]),
            tuple(shape[len(shape) - rank :]),
        )
        return torch.Size((*leading, *self._bijection.image_shape(own, inverse=True)))

    def select_batch(
        self,
        batch_shape: torch.Size,
        active: Tensor,
        *,
        event_shape: tuple[int, ...] = (),
        output_shape: torch.Size | None = None,
    ) -> DeclaredTorchBijector:
        """Select the parameters' batch positions a mask keeps.

        Parameters
        ----------
        batch_shape : torch.Size
            The batch of the law pushed.
        active : Tensor
            Boolean selection over that batch.
        event_shape : tuple[int, ...]
            The extents of one point, which the parameters' own axes do not
            follow.
        output_shape : torch.Size or None
            The layout of the selected batch positions; one axis when
            ``None``.

        Returns
        -------
        DeclaredTorchBijector
            The bijector at the selected positions.
        """
        del event_shape
        selected: dict[str, Tensor | int] = {}
        for parameter, type_ in zip(
            self.bijector.contract.parameters,
            self.bijector.parameter_types,
            strict=True,
        ):
            value = self.parameters[parameter.name]
            if not isinstance(value, Tensor):
                selected[parameter.name] = value
                continue
            rank = type_rank(type_)
            own = tuple(value.shape[value.ndim - rank :])
            selected[parameter.name] = select_parameter(
                value.expand((*batch_shape, *own)),
                batch_shape,
                rank,
                active,
                output_shape=output_shape,
            )
        return DeclaredTorchBijector(self.module, self.bijector, selected)


def declared_bijector_catalog_entry(
    module: QiecModule, bijector: DeclaredBijector
) -> BijectorEntry:
    """A declared bijector as the compiled runtime's catalog holds it.

    Parameters
    ----------
    module : QiecModule
        The checked module declaring it.
    bijector : DeclaredBijector
        The declaration.

    Returns
    -------
    BijectorEntry
        Its contract and shape rule, with a factory building a
        [`DeclaredTorchBijector`][quivers.continuous.declared_bijections.DeclaredTorchBijector].
    """
    reference = declared_bijector_entry(module, bijector)

    def factory(**parameters: Tensor | int) -> DeclaredTorchBijector:
        return DeclaredTorchBijector(module, bijector, parameters)

    return reference.with_(factory=factory)


__all__ = ["DeclaredTorchBijector", "declared_bijector_catalog_entry"]
