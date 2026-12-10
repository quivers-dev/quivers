"""Coordinate-safe views of pinned Layers records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

import didactic.api as dx

from quivers.qiec.content_hash import tagged_digest
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.identifiers import ConstructorId, FamilyId
from quivers.qiec.kinds import NAT
from quivers.qiec.serialization import JsonValue
from quivers.qiec.types import AxisExtent, TypeApplication

if TYPE_CHECKING:
    from lairs.records._generated.alignment import Alignment as _Alignment
    from lairs.records._generated.segmentation import (
        Token as _Token,
        Tokenization as _Tokenization,
    )
else:
    _Alignment = _Token = _Tokenization = dx.Model


class LayersSnapshotError(ValueError):
    """A Layers snapshot, its provenance, or a selected view failed validation."""


@dataclass(frozen=True)
class UnresolvedLayersReference:
    """A reference that cannot be resolved within the snapshot."""

    record: str | None
    object_id: str | None = None
    knowledge_base: tuple[str, str] | None = None


@dataclass(frozen=True)
class TokenSpace:
    """The identity of a tokenization in a pinned snapshot."""

    snapshot: str
    record: str
    tokenization: str


@dataclass(frozen=True)
class TokenCoordinate:
    """A position in one Layers tokenization."""

    space: TokenSpace
    index: int


@dataclass(frozen=True)
class TokenizationView:
    """A Layers tokenization with checked positions and its source expression."""

    space: TokenSpace
    expression: str
    source: _Tokenization

    def __post_init__(self) -> None:
        if self.space.tokenization != self.source.uuid.value:
            raise LayersSnapshotError(
                "tokenization UUID disagrees with its coordinate space"
            )
        for position, token in enumerate(self.source.tokens):
            if token.tokenIndex != position:
                raise LayersSnapshotError(
                    f"{self.space.record}#{self.space.tokenization}: token at position "
                    f"{position} declares index {token.tokenIndex}"
                )

    def coordinate(self, index: int) -> TokenCoordinate:
        """Select one token by its position in this tokenization."""
        if type(index) is not int or not 0 <= index < len(self.source.tokens):
            raise LayersSnapshotError(
                f"no token at index {index!r} in {self.space.record}#{self.space.tokenization}"
            )
        return TokenCoordinate(self.space, index)

    def token(self, coordinate: TokenCoordinate) -> _Token:
        """Resolve a coordinate belonging to this tokenization."""
        if coordinate.space != self.space:
            raise LayersSnapshotError("coordinate belongs to a different tokenization")
        return self.source.tokens[self.coordinate(coordinate.index).index]

    def qiec_axis(self) -> TokenAxis:
        """Build a finite QIEC family whose elements are the token positions."""
        identity = tagged_digest(
            "layers-tokenization",
            [self.space.snapshot, self.space.record, self.space.tokenization],
        )
        family_id = FamilyId.derive("layers-token-axis", identity)
        name = f"LayersToken_{identity}"
        constructors = tuple(
            ConstructorDecl(
                id=ConstructorId.derive(family_id, str(position)),
                family=family_id,
                name=f"{name}_{position}",
                telescope=(),
                fields=(),
                result_indices=(),
            )
            for position in range(len(self.source.tokens))
        )
        family = FamilyDecl(
            id=family_id,
            name=name,
            parameters=(),
            indices=(),
            constructors=tuple(constructor.id for constructor in constructors),
        )
        return TokenAxis(self, family, constructors)


@dataclass(frozen=True)
class TokenAxis:
    """A tokenization packaged as a closed QIEC coordinate family."""

    tokenization: TokenizationView
    family: FamilyDecl
    constructors: tuple[ConstructorDecl, ...]

    @property
    def coordinate_type(self) -> TypeApplication:
        """The QIEC type of a coordinate in this tokenization."""
        return TypeApplication(constructor=self.family.type_constructor, arguments=())

    @property
    def extent(self) -> AxisExtent:
        """The named dimension for tensors indexed by this tokenization."""
        return AxisExtent(
            value=len(self.constructors), sort=NAT, axis=self.coordinate_type
        )

    def coordinate_value(self, coordinate: TokenCoordinate) -> RuntimeConstructor:
        """Lower a coordinate to the corresponding QIEC family value."""
        self.tokenization.token(coordinate)
        return RuntimeConstructor(
            constructor=self.constructors[coordinate.index].id,
            static_arguments=(),
            fields=(),
            result_type=self.coordinate_type,
        )

    def labeled_data(self, values: Sequence[bool | int | float | str]) -> JsonValue:
        """Label one scalar per token with the coordinate names of this axis."""
        if len(values) != len(self.constructors):
            raise LayersSnapshotError(
                f"data for {self.family.name} needs one value per token"
            )
        axis = self.family.name
        return {
            "dims": [axis],
            "coords": {axis: [constructor.name for constructor in self.constructors]},
            "data": list(values),
        }


def _alignment_index(
    links: Sequence[tuple[tuple[TokenCoordinate, ...], tuple[TokenCoordinate, ...]]],
) -> Mapping[int, tuple[TokenCoordinate, ...]]:
    index: dict[int, dict[TokenCoordinate, None]] = {}
    for origins, destinations in links:
        for origin in origins:
            index.setdefault(origin.index, {}).update(dict.fromkeys(destinations))
    return MappingProxyType({i: tuple(matches) for i, matches in index.items()})


@dataclass(frozen=True, init=False)
class TokenAlignment:
    """A Layers alignment with its source and target tokenizations resolved."""

    source: TokenizationView
    target: TokenizationView
    record: _Alignment
    _forward: Mapping[int, tuple[TokenCoordinate, ...]]
    _backward: Mapping[int, tuple[TokenCoordinate, ...]]

    def __init__(
        self,
        source: TokenizationView,
        target: TokenizationView,
        record: _Alignment,
    ) -> None:
        if source.space.snapshot != target.space.snapshot:
            raise LayersSnapshotError(
                "alignment endpoints belong to different snapshots"
            )
        for endpoint, view in ((record.source, source), (record.target, target)):
            if endpoint is None or endpoint.knowledgeRef is not None:
                raise LayersSnapshotError(
                    "alignment endpoint does not name a tokenization"
                )
            space = view.space
            if endpoint.recordRef is None:
                matches = (
                    endpoint.objectId is None
                    and endpoint.localId is not None
                    and endpoint.localId.value == space.tokenization
                )
            else:
                matches = (
                    endpoint.localId is None
                    and endpoint.objectId is not None
                    and endpoint.objectId.value == space.tokenization
                    and endpoint.recordRef == space.record
                )
            if not matches:
                raise LayersSnapshotError(
                    "alignment endpoint disagrees with its tokenization"
                )
        links = tuple(
            (
                tuple(source.coordinate(i) for i in link.sourceIndices or ()),
                tuple(target.coordinate(i) for i in link.targetIndices or ()),
            )
            for link in record.links
        )
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "target", target)
        object.__setattr__(self, "record", record)
        object.__setattr__(self, "_forward", _alignment_index(links))
        object.__setattr__(
            self, "_backward", _alignment_index(tuple((b, a) for a, b in links))
        )

    def forward(self, coordinate: TokenCoordinate) -> tuple[TokenCoordinate, ...]:
        """Return the distinct target coordinates linked to a source token."""
        self.source.token(coordinate)
        return self._forward.get(coordinate.index, ())

    def backward(self, coordinate: TokenCoordinate) -> tuple[TokenCoordinate, ...]:
        """Return the distinct source coordinates linked to a target token."""
        self.target.token(coordinate)
        return self._backward.get(coordinate.index, ())
