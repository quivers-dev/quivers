"""Bijections a module declares, as registered bijectors are known.

A ``bijector`` declaration gives a bijection by three member computations:
``forward``, ``inverse``, and ``log_abs_det_jacobian`` (of the forward map,
at a point of the domain). [`declared_bijector_entry`][quivers.qiec.declared_bijectors.declared_bijector_entry]
gives it the shape of a registered bijector, a
[`BijectorEntry`][quivers.qiec.bijectors.BijectorEntry]: its contract, a
shape rule read off the declared domain and codomain types, and a factory
building a [`DeclaredBijection`][quivers.qiec.declared_bijectors.DeclaredBijection]
that runs the members of the checked module. The checker, the reference
machine, and the compiled runtime resolve a module's declared bijectors
through these entries before the registry, so a declared bijector is used
wherever a registered one is.

A point with leading axes beyond the bijection's own is mapped at every
position at once through `quivers._positions.map_position_values`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from quivers._lazy import lazy_module
from quivers._positions import map_position_values
from quivers._values import HeldValue
from quivers.qiec.bijectors import BijectorEntry, BijectorImplementation
from quivers.qiec.declared_families import (
    DeclaredBijector,
    _extents,
    solve_binders,
    type_rank,
)
from quivers.qiec.family_shapes import FamilyShapeSignature, match_family_shapes
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.kinds import NAT
from quivers.qiec.types import IndexBinder, IndexLiteral, IndexTerm

if TYPE_CHECKING:
    from quivers.qiec import execution, program_runtime
    from quivers.qiec import module as qiec_module
else:
    # execution imports the evaluator, which resolves declared bijectors
    # through this module; they are read only when a member runs
    execution = lazy_module("quivers.qiec.execution")
    program_runtime = lazy_module("quivers.qiec.program_runtime")
    qiec_module = lazy_module("quivers.qiec.module")

_DOMAIN = "__domain__"
"""The pseudo-parameter under which a shape rule matches the domain."""


def _shape_signature(
    bijector: DeclaredBijector, *, inverse: bool = False
) -> FamilyShapeSignature:
    """The declared shapes as one dependent signature.

    The source of the map enters as one more parameter and its target as
    the event, so matching the parameters' and the source's shapes
    instantiates the target's.

    Parameters
    ----------
    bijector : DeclaredBijector
        The declaration.
    inverse : bool
        Whether the map is the inverse, from the codomain to the domain.

    Returns
    -------
    FamilyShapeSignature
        The signature.
    """
    source, target = (
        (bijector.codomain_type, bijector.domain_type)
        if inverse
        else (bijector.domain_type, bijector.codomain_type)
    )
    return FamilyShapeSignature(
        telescope=tuple(
            binder for binder in bijector.telescope if isinstance(binder, IndexBinder)
        ),
        parameter_shapes=(
            *(
                (parameter.name, _extents(type_))
                for parameter, type_ in zip(
                    bijector.contract.parameters,
                    bijector.parameter_types,
                    strict=True,
                )
            ),
            (_DOMAIN, _extents(source)),
        ),
        event_shape=_extents(target),
    )


class DeclaredBijection:
    """A declared bijection at given parameters.

    Parameters
    ----------
    module : QiecModule
        The checked module declaring it.
    bijector : DeclaredBijector
        The declaration.
    parameters : Mapping[str, torch.Tensor | int]
        Its parameters by name.
    """

    def __init__(
        self,
        module: qiec_module.QiecModule,
        bijector: DeclaredBijector,
        parameters: Mapping[str, torch.Tensor | int],
    ) -> None:
        self.module = module
        self.bijector = bijector
        self.parameters = tuple(
            parameters[parameter.name] for parameter in bijector.contract.parameters
        )
        self._ranks = tuple(type_rank(type_) for type_ in bijector.parameter_types)
        self._domain_rank = type_rank(bijector.domain_type)
        self._codomain_rank = type_rank(bijector.codomain_type)

    @property
    def domain_rank(self) -> int:
        """The rank of one point of the domain.

        Returns
        -------
        int
            Its number of axes.
        """
        return self._domain_rank

    @property
    def codomain_rank(self) -> int:
        """The rank of one point of the codomain.

        Returns
        -------
        int
            Its number of axes.
        """
        return self._codomain_rank

    def image_shape(
        self, shape: tuple[int, ...], *, inverse: bool = False
    ) -> tuple[int, ...]:
        """The extents of a point's image, from the extents of the point.

        Parameters
        ----------
        shape : tuple[int, ...]
            The extents of one point of the domain, or of the codomain for
            the inverse.
        inverse : bool
            Whether the map is the inverse.

        Returns
        -------
        tuple[int, ...]
            The extents of its image.

        Raises
        ------
        ValueError
            If the shapes do not fit the declaration.
        """

        def literal(extents: tuple[int, ...]) -> tuple[IndexTerm, ...]:
            """Represent concrete tensor extents as static dimensions.

            Parameters
            ----------
            extents : tuple[int, ...]
                The tensor dimensions in axis order.

            Returns
            -------
            tuple[IndexTerm, ...]
                One natural index literal per extent.
            """
            return tuple(IndexLiteral(value=size, sort=NAT) for size in extents)

        actual = {
            parameter.name: literal(own)
            for parameter, own in zip(
                self.bijector.contract.parameters, self._own_shapes(), strict=True
            )
            if own is not None
        }
        image = match_family_shapes(
            _shape_signature(self.bijector, inverse=inverse),
            {**actual, _DOMAIN: literal(shape)},
        )
        extents: list[int] = []
        for term in image:
            if not isinstance(term, IndexLiteral):
                raise ValueError(
                    f"bijector {self.bijector.name!r} does not fix the extents of "
                    f"the image of a point of shape {shape}"
                )
            extents.append(int(term.value))
        return tuple(extents)

    def _own_shapes(self) -> tuple[tuple[int, ...] | None, ...]:
        """Each parameter's own shape, its leading axes dropped.

        Returns
        -------
        tuple[tuple[int, ...] | None, ...]
            One shape per parameter.
        """
        return tuple(
            tuple(value.shape[value.ndim - rank :])
            if isinstance(value, torch.Tensor)
            else ()
            for value, rank in zip(self.parameters, self._ranks, strict=True)
        )

    def _run(
        self, role: str, point: torch.Tensor, point_rank: int, from_codomain: bool
    ) -> torch.Tensor:
        """Run a member at a point, mapped over the point's leading axes.

        Parameters
        ----------
        role : str
            ``forward``, ``inverse`` or ``log_abs_det_jacobian``.
        point : torch.Tensor
            The point, with leading axes.
        point_rank : int
            The rank of one point.
        from_codomain : bool
            Whether the point lies in the codomain, which then fixes the
            static binders in place of the domain.

        Returns
        -------
        torch.Tensor
            The member's result, with the point's leading axes.

        Raises
        ------
        ValueError
            If a mapped point is refused by the member.
        """
        own = tuple(point.shape[point.ndim - point_rank :])
        types = (
            *self.bijector.parameter_types,
            self.bijector.codomain_type if from_codomain else self.bijector.domain_type,
        )
        statics = solve_binders(
            self.bijector.telescope, types, (*self._own_shapes(), own)
        )
        name = f"{self.bijector.name}.{role}"
        numbers = NumberDomain.of(point)

        def at(arguments: tuple[HeldValue, ...]) -> torch.Tensor:
            """Evaluate a member at the checked static arguments.

            Parameters
            ----------
            arguments : tuple[HeldValue, ...]
                The parameters followed by the point.

            Returns
            -------
            torch.Tensor
                The unboxed member result as a tensor.
            """
            return torch.as_tensor(
                execution.run_named(
                    self.module,
                    name,
                    arguments,
                    static_arguments=statics,
                    runtime=program_runtime.computation_runtime(self.module, name),
                    record_trace=False,
                    numbers=numbers,
                ).value
            )

        leading = tuple(point.shape[: point.ndim - point_rank])
        mapped = tuple(
            isinstance(value, torch.Tensor) and value.ndim > rank
            for value, rank in zip(self.parameters, self._ranks, strict=True)
        )
        batch = torch.broadcast_shapes(
            leading,
            *(
                value.shape[: value.ndim - rank]
                for value, rank, flag in zip(
                    self.parameters, self._ranks, mapped, strict=True
                )
                if flag and isinstance(value, torch.Tensor)
            ),
        )
        if not batch:
            return at((*self.parameters, point))
        total = int(torch.Size(batch).numel())
        flat_point = point.expand((*batch, *own)).reshape((total, *own))
        flat = tuple(
            value.expand((*batch, *value.shape[value.ndim - rank :])).reshape(
                (total, *value.shape[value.ndim - rank :])
            )
            if flag and isinstance(value, torch.Tensor)
            else value
            for value, rank, flag in zip(
                self.parameters, self._ranks, mapped, strict=True
            )
        )

        def one(position: tuple[torch.Tensor, ...]) -> torch.Tensor:
            """Restore fixed arguments and evaluate one mapped position.

            Parameters
            ----------
            position : tuple[torch.Tensor, ...]
                The varying parameters followed by the point.

            Returns
            -------
            torch.Tensor
                The member result for that position.
            """
            supplied = iter(position)
            arguments = tuple(
                next(supplied) if flag else value
                for value, flag in zip(flat, mapped, strict=True)
            )
            return at((*arguments, next(supplied)))

        varying = (
            *(
                value
                for value, flag in zip(flat, mapped, strict=True)
                if flag and isinstance(value, torch.Tensor)
            ),
            flat_point,
        )
        if total == 1:
            single = one(tuple(value[0] for value in varying))
            return single.reshape((*batch, *single.shape))
        results, accepted = map_position_values(one, varying)
        if not bool(accepted.all()):
            raise ValueError(
                f"a member of bijector {self.bijector.name!r} refused a point"
            )
        assert isinstance(results, torch.Tensor)
        return results.reshape((*batch, *results.shape[1:]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The declared map at points of the domain.

        Parameters
        ----------
        x : torch.Tensor
            Points, with leading axes.

        Returns
        -------
        torch.Tensor
            Their images.
        """
        return self._run("forward", x, self._domain_rank, from_codomain=False)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """The declared inverse at points of the codomain.

        Parameters
        ----------
        y : torch.Tensor
            Points, with leading axes.

        Returns
        -------
        torch.Tensor
            Their preimages.
        """
        return self._run("inverse", y, self._codomain_rank, from_codomain=True)

    def forward_log_det_jacobian(self, x: torch.Tensor) -> torch.Tensor:
        """The declared log absolute Jacobian determinant at ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Points of the domain, with leading axes.

        Returns
        -------
        torch.Tensor
            One value per point.
        """
        return self._run(
            "log_abs_det_jacobian", x, self._domain_rank, from_codomain=False
        )

    def inverse_log_det_jacobian(self, y: torch.Tensor) -> torch.Tensor:
        """The log absolute Jacobian determinant of the inverse at ``y``.

        Parameters
        ----------
        y : torch.Tensor
            Points of the codomain, with leading axes.

        Returns
        -------
        torch.Tensor
            ``-log|det J_f(f^{-1}(y))|`` per point.
        """
        return -self.forward_log_det_jacobian(self.inverse(y))

    def interval_image(
        self, low: torch.Tensor, high: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refuse: a declaration does not state that its map is monotone.

        Parameters
        ----------
        low, high : torch.Tensor
            The interval.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Never returns.

        Raises
        ------
        NotImplementedError
            Always, naming the bijector.
        """
        raise NotImplementedError(
            f"bijector {self.bijector.name!r} is declared without a monotone "
            "direction, so an interval's image is not its endpoints' images"
        )

    def interval_preimage(
        self, low: torch.Tensor, high: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refuse: a declaration does not state that its map is monotone.

        Parameters
        ----------
        low, high : torch.Tensor
            The interval.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Never returns.

        Raises
        ------
        NotImplementedError
            Always, naming the bijector.
        """
        raise NotImplementedError(
            f"bijector {self.bijector.name!r} is declared without a monotone "
            "direction, so an interval's preimage is not its endpoints' preimages"
        )


def declared_bijector_entry(
    module: qiec_module.QiecModule | None, bijector: DeclaredBijector
) -> BijectorEntry:
    """A declared bijector as a registry entry.

    Parameters
    ----------
    module : QiecModule or None
        The checked module declaring it, or ``None`` while the module is
        still being elaborated, when the entry is read only for its contract
        and shape rule.
    bijector : DeclaredBijector
        The declaration.

    Returns
    -------
    BijectorEntry
        Its contract, its shape rule, and a factory running its members.
    """
    signature = _shape_signature(bijector)

    def shape(
        domain: tuple[IndexTerm, ...],
        parameters: Mapping[str, tuple[IndexTerm, ...]],
        integers: Mapping[str, int],
    ) -> tuple[IndexTerm, ...]:
        """Infer the codomain extents from the checked member signature.

        Parameters
        ----------
        domain : tuple[IndexTerm, ...]
            The domain dimensions.
        parameters : Mapping[str, tuple[IndexTerm, ...]]
            Dimensions of the bijector parameters by name.
        integers : Mapping[str, int]
            Literal integer parameters. The signature already encodes their
            shape constraints.

        Returns
        -------
        tuple[IndexTerm, ...]
            The codomain extents.
        """
        del integers
        return match_family_shapes(signature, {**parameters, _DOMAIN: domain})

    def factory(**parameters: torch.Tensor | int) -> BijectorImplementation:
        """Bind the declared bijector to its checked module.

        Parameters
        ----------
        **parameters : torch.Tensor | int
            The declared tensor and literal integer arguments by name.

        Returns
        -------
        BijectorImplementation
            The runtime implementation with its given parameters.

        Raises
        ------
        ValueError
            If the declaration is used outside its checked module.
        """
        if module is None:
            raise ValueError(
                f"bijector {bijector.name!r} runs only in its checked module"
            )
        return DeclaredBijection(module, bijector, parameters)

    return BijectorEntry(contract=bijector.contract, factory=factory, shape=shape)


def declared_bijector_table(
    module: qiec_module.QiecModule,
) -> Mapping[str, BijectorEntry]:
    """The bijectors a module declares, by name, as registry entries.

    Parameters
    ----------
    module : QiecModule
        The checked module.

    Returns
    -------
    Mapping[str, BijectorEntry]
        One entry per declaration.
    """
    return {
        bijector.name: declared_bijector_entry(module, bijector)
        for bijector in module.declared_bijectors
    }


__all__ = [
    "DeclaredBijection",
    "declared_bijector_entry",
    "declared_bijector_table",
]
