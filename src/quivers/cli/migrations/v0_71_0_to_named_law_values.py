"""Insert parameter names at resolved predecessor law argument spans."""

from __future__ import annotations

import json
from pathlib import Path
from typing import override

import panproto

from quivers.cli.migrations._common import (
    MigrationError,
    SchemaView,
    parse_validated_source,
)
from quivers.dsl import ast_nodes as surface
from quivers.dsl.latent_weights import LatentWeightsError, expand_latent_weights
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.core import _walk_source_module
from quivers.dsl.qiec_lowering import (
    LATENT_WEIGHT_HEADS,
    QiecDiagnosticError,
    QvrQiecSource,
    _Elaborator,
    qiec_projection,
)
from quivers.qiec.families import DistributionFamily, FamilyParameter


SOURCE_REVISION = "v0.71.0"
SOURCE_RULE_COVERAGE = frozenset({"let_call"})


class _PredecessorLawResolution(_Elaborator):
    """Let the historical parameter table bind family calls after resolution.

    The shared checker decides whether a particular call denotes a family.
    Only that path receives the predecessor's binding rules. In particular,
    a computation, lexical callable or learned morphism never reaches this
    method just because it has a spelling also used by a family.
    """

    def __init__(self, source: QvrQiecSource) -> None:
        super().__init__(source)
        self.applications: dict[tuple[int, int], tuple[str, tuple[str, ...]]] = {}
        self.parameters = json.loads(
            Path(__file__).with_name("v0_71_0_law_parameters.json").read_text()
        )

    @override
    def _family_application_parameters(
        self, authored: surface.LetExprCall, record: DistributionFamily
    ) -> tuple[FamilyParameter, ...]:
        if authored.arg_names:
            return super()._family_application_parameters(authored, record)
        family = self.parameters.get(record.name)
        if family is None:
            self._fail(
                authored,
                f"cannot resolve predecessor family {record.name!r} without its catalog",
                code="qiec-distribution",
            )
        schema = family["positional"].get(str(len(authored.args)))
        if schema is None:
            self._fail(
                authored,
                f"{record.name!r} has no predecessor schema for {len(authored.args)} arguments",
                code="qiec-distribution",
            )
        try:
            parameters = tuple(record.parameter(name) for name in schema["semantic"])
        except KeyError as error:
            self._fail(authored, str(error), code="qiec-distribution")
        if authored.line == 0:
            return parameters
        key = (authored.line, authored.col)
        occurrence = (authored.func, tuple(schema["surface"]))
        if self.applications.setdefault(key, occurrence) != occurrence:
            self._fail(
                authored,
                f"the predecessor call {authored.func!r} resolves to multiple schemas",
                code="qiec-distribution",
            )
        return parameters


def _rewrite_source(schema: panproto.Schema, source: bytes) -> bytes:
    """Bind each legacy call and insert its labels in place, retaining trivia."""
    calls = [vertex.id for vertex in schema.vertices if vertex.kind == "let_call"]
    if not calls:
        return source
    tree = _Tree(schema, source)
    view = SchemaView(schema, source)
    try:
        module = _walk_source_module(tree, "<source>")
        syntax = qiec_projection(expand_latent_weights(module, LATENT_WEIGHT_HEADS))
        elaborator = _PredecessorLawResolution(
            QvrQiecSource(syntax=syntax, module_name="migrate")
        )
        elaborator.elaborate()
    except (ParseError, QiecDiagnosticError) as error:
        raise MigrationError(str(error)) from error
    except LatentWeightsError as error:
        raise MigrationError(f"{error.line}:{error.col}: {error}") from error

    pending = elaborator.applications.copy()
    labels = []
    for call in calls:
        occurrence = pending.pop(tree.line_col(call), None)
        if occurrence is None:
            continue
        expected_callee, names = occurrence
        callee = view.field(call, "func")
        arguments = view.fields(call, "args")
        if (
            callee is None
            or view.text(callee) != expected_callee
            or len(arguments) != len(names)
        ):
            line, column = tree.line_col(call)
            raise MigrationError(
                f"{line}:{column}: resolved predecessor call disagrees with its syntax"
            )
        labels.extend(
            (view.span(argument)[0], name.encode() + b"=")
            for argument, name in zip(arguments, names, strict=True)
        )
    if pending:
        line, column = next(iter(pending))
        raise MigrationError(
            f"{line}:{column}: resolved family call has no source span"
        )

    result = bytearray(source)
    for offset, label in sorted(labels, reverse=True):
        result[offset:offset] = label
    return bytes(result)


def migrate(source: bytes) -> bytes:
    """Migrate positional family values and validate the resulting grammar."""
    try:
        schema = parse_validated_source(SOURCE_REVISION, source)
    except MigrationError as predecessor_error:
        try:
            schema = parse_validated_source("HEAD", source)
        except MigrationError:
            raise predecessor_error from None
        if not any(vertex.kind == "let_named_argument" for vertex in schema.vertices):
            raise predecessor_error
    target = _rewrite_source(schema, source)
    parse_validated_source("HEAD", target, role="named law value target")
    return target


__all__ = []
