"""Typed data reader contracts resolved against checked QIEC declarations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from quivers.experiments._layers_data import decode_layers, layers_schema, layers_type
from quivers.layers import SNAPSHOT_SUFFIX
from quivers.qiec.content_hash import tagged_digest
from quivers.qiec.entries import HostValue
from quivers.qiec.module import QiecModule
from quivers.qiec.types import TypeExpr


@dataclass(frozen=True)
class CheckedDataReader:
    """A versioned reader that binds one closed type in a checked module."""

    version: str
    type: Callable[[QiecModule], TypeExpr]
    schema: Callable[[], str]
    decode: Callable[[bytes, str, QiecModule], HostValue]

    def identity(self) -> str:
        """The version and external schema interpreted by the reader."""
        return (
            f"{self.version}/{tagged_digest('experiment-data-schema', self.schema())}"
        )


CHECKED_READERS = {
    SNAPSHOT_SUFFIX: CheckedDataReader(
        version="layers-snapshot/v2",
        type=layers_type,
        schema=layers_schema,
        decode=decode_layers,
    ),
}
