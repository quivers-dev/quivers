"""Interpret the validated portable Layers format as `std.layers` values."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
import json
from math import isfinite
from typing import TYPE_CHECKING, cast

from quivers.experiments._layers_views import (
    LayersSnapshotError,
    TokenCoordinate,
    TokenizationView,
    UnresolvedLayersReference,
)
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.module import QiecModule
from quivers.qiec.names import module_qualified
from quivers.qiec.numbers import NumberDomain, machine_value
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    TypeApplication,
)

if TYPE_CHECKING:
    from quivers.experiments.layers import LayersSnapshot


_LAYERS = "std.layers"
_DATA = "std.data"
_ALIGNMENT_ATTACHMENT = "$quivers.checked-alignments"
_NUMBERS = NumberDomain()


def _family(module: QiecModule, library: str, name: str) -> TypeApplication:
    qualified = module_qualified(library, name)
    family = next((item for item in module.families if item.name == qualified), None)
    if family is None:
        raise ValueError(f"import {library} to bind a .layers.json file")
    return TypeApplication(constructor=family.type_constructor)


def layers_type(module: QiecModule) -> TypeApplication:
    """The standard library's nominal snapshot type, as imported in this module."""
    return _family(module, _LAYERS, "Snapshot")


def layers_schema() -> str:
    """The installed Layers lexicon tree advertised by the portable reader."""
    from quivers.experiments.layers import _schema_digest

    return _schema_digest()


class _SnapshotValues:
    """Construct values using the same nominal identities as checked QVR."""

    def __init__(self, module: QiecModule) -> None:
        self.snapshot = layers_type(module)
        self.value = _family(module, _LAYERS, "Value")
        self.array = _family(module, _LAYERS, "Elements")
        self.fields = _family(module, _LAYERS, "FieldsByName")
        self.option = _family(module, _DATA, "Option").with_(arguments=(STRING,))
        self.constructors = {item.name: item.id for item in module.constructors}

    def build(
        self, library: str, name: str, type_: TypeApplication, *fields: object
    ) -> RuntimeConstructor:
        qualified = module_qualified(library, name)
        return RuntimeConstructor(
            constructor=self.constructors[qualified],
            static_arguments=type_.arguments,
            fields=fields,
            result_type=type_,
        )

    def elements(self, items: list[_WireValue]) -> RuntimeConstructor:
        def build(start: int, end: int) -> RuntimeConstructor:
            size = end - start
            if size == 0:
                return self.build(_LAYERS, "ElementsEmpty", self.array)
            if size == 1:
                return self.build(
                    _LAYERS, "ElementsOne", self.array, self.convert(items[start])
                )
            middle = start + size // 2
            return self.build(
                _LAYERS,
                "ElementsSplit",
                self.array,
                machine_value(INT, middle - start, _NUMBERS),
                build(start, middle),
                build(middle, end),
            )

        return build(0, len(items))

    def entries(self, fields: dict[str, _WireValue]) -> RuntimeConstructor:
        entries = sorted(fields.items())

        def build(start: int, end: int) -> RuntimeConstructor:
            if start == end:
                return self.build(_LAYERS, "FieldsEmpty", self.fields)
            middle = (start + end) // 2
            name, value = entries[middle]
            return self.build(
                _LAYERS,
                "FieldEntry",
                self.fields,
                name,
                self.convert(value),
                build(start, middle),
                build(middle + 1, end),
            )

        return build(0, len(entries))

    def convert(self, value: _WireValue) -> RuntimeConstructor:
        if value is None:
            return self.build(_LAYERS, "Null", self.value)
        if isinstance(value, bool):
            return self.build(
                _LAYERS, "Boolean", self.value, machine_value(BOOL, value, _NUMBERS)
            )
        if isinstance(value, int):
            if -(2**63) <= value < 2**63:
                return self.build(
                    _LAYERS, "Integer", self.value, machine_value(INT, value, _NUMBERS)
                )
            return self.build(_LAYERS, "LargeInteger", self.value, str(value))
        if isinstance(value, _Decimal):
            approximate = float(Decimal(value.text))
            if isfinite(approximate):
                return self.build(
                    _LAYERS,
                    "Decimal",
                    self.value,
                    machine_value(REAL, approximate, _NUMBERS),
                    value.text,
                )
            return self.build(_LAYERS, "LargeDecimal", self.value, value.text)
        if isinstance(value, str):
            return self.build(_LAYERS, "Text", self.value, value)
        if isinstance(value, list):
            return self.build(
                _LAYERS,
                "Array",
                self.value,
                self.elements(value),
            )
        return self.build(_LAYERS, "Fields", self.value, self.entries(value))


class _Decimal:
    def __init__(self, text: str) -> None:
        self.text = text


type _WireValue = (
    None | bool | int | _Decimal | str | list[_WireValue] | dict[str, _WireValue]
)


def _space_value(view: TokenizationView) -> list[_WireValue]:
    space = view.space
    return [space.record, space.tokenization, view.expression, len(view.source.tokens)]


def _match_values(
    relation: Mapping[int, tuple[TokenCoordinate, ...]],
) -> dict[str, _WireValue]:
    return {
        str(position): [match.index for match in matches]
        for position, matches in relation.items()
        if matches
    }


def _alignment_values(snapshot: LayersSnapshot) -> dict[str, _WireValue]:
    from lairs.records import alignment

    index: dict[str, _WireValue] = {}
    for uri, record in snapshot.records.items():
        if not isinstance(record, alignment.Alignment):
            continue
        try:
            link = snapshot.token_alignment(uri)
        except LayersSnapshotError as error:
            index[uri] = str(error)
            continue
        if link is None:
            index[uri] = None
        elif isinstance(link, UnresolvedLayersReference):
            index[uri] = [
                link.record,
                link.object_id,
                list(link.knowledge_base) if link.knowledge_base else None,
            ]
        else:
            index[uri] = {
                "source": _space_value(link.source),
                "target": _space_value(link.target),
                "forward": _match_values(link._forward),
                "backward": _match_values(link._backward),
            }
    return index


def decode_layers(data: bytes, digest: str, module: QiecModule) -> RuntimeConstructor:
    """Validate the pinned bytes with Lairs before exposing the original records."""
    from quivers.experiments.layers import LayersSnapshot

    return checked_snapshot_value(
        LayersSnapshot.from_bytes(data, digest=digest), module
    )


def checked_snapshot_value(
    snapshot: LayersSnapshot, module: QiecModule
) -> RuntimeConstructor:
    """Give a validated snapshot the nominal type of an imported `std.layers`."""
    values = _SnapshotValues(module)
    body = json.loads(snapshot.to_bytes(), parse_float=_Decimal)
    records = cast(dict[str, _WireValue], body["records"])
    revision = (
        values.build(_DATA, "None", values.option)
        if snapshot.revision is None
        else values.build(_DATA, "Some", values.option, snapshot.revision)
    )
    fields = values.entries(records)
    # A precompiled module can still contain the released raw-only accessor.
    # For current modules, the validated AT-URI keys leave this root reserved.
    family_name = module_qualified(_LAYERS, "TokenAlignment")
    if any(family.name == family_name for family in module.families):
        fields = values.build(
            _LAYERS,
            "FieldEntry",
            values.fields,
            _ALIGNMENT_ATTACHMENT,
            values.convert(_alignment_values(snapshot)),
            values.build(_LAYERS, "FieldsEmpty", values.fields),
            fields,
        )
    return values.build(
        _LAYERS,
        "BoundSnapshot",
        values.snapshot,
        snapshot.digest,
        snapshot.schema,
        revision,
        fields,
    )
