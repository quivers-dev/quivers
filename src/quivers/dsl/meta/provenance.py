"""Provenance of generated declarations and the digest of their meta inputs.

A declaration the meta phase generates is a function of the meta code that
ran and the data it ran on. Its digest covers both, together with the
declaration itself: the meta-phase library's source, the canonical source
of every module meta declaration the generator reached, the rendered inputs
(a splice's arguments, or a family description and a class's static
arguments), and the generated declaration's canonical source. Positions and
comments enter none of these, so moving or reformatting code leaves the
digest unchanged, while changing any meta input changes it.
"""

from __future__ import annotations

from collections.abc import Sequence

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.ast_nodes import Statement
from quivers.dsl.ast_nodes.testing import TestDecl
from quivers.qiec.content_hash import tagged_digest


class MetaProvenance(dx.Model):
    """Where a generated declaration came from and what it depends on.

    Parameters
    ----------
    generator
        The meta computation that produced it: a splice's generator or a
        deriving handler.
    generator_line
        The generator's declaration line.
    generator_col
        The generator's declaration column.
    site_line
        The line of the splice or deriving class that requested it.
    site_col
        The column of that site.
    digest
        The content-hash-domain digest of the meta inputs and the
        declaration.
    """

    generator: str
    generator_line: int
    generator_col: int
    site_line: int
    site_col: int
    digest: str


def provenance_digest(
    *,
    library: str,
    closure: Sequence[str],
    inputs: Sequence[str],
    declaration: str,
) -> str:
    """Digest a generated declaration together with its meta inputs.

    Parameters
    ----------
    library : str
        The digest of the meta-phase library's source.
    closure : Sequence[str]
        The canonical source of each module meta declaration the generator
        reached, in name order.
    inputs : Sequence[str]
        The rendered inputs the generator ran on, in order.
    declaration : str
        The generated declaration's canonical source.

    Returns
    -------
    str
        The content-hash-domain digest, of kind ``meta-provenance``, of the
        parts as one canonical JSON form.
    """
    return tagged_digest(
        "meta-provenance",
        {
            "library": library,
            "closure": list(closure),
            "inputs": list(inputs),
            "declaration": declaration,
        },
    )


type SyntaxValue = dx.Model | tuple[SyntaxValue, ...] | str | int | float | bool | None
"""A syntax node, a tuple of them, or a leaf of a syntax tree."""

_POSITION_FIELDS = frozenset({"line", "col", "docs"})
"""Syntax fields that record where and how code was written, not what it says."""


def canonical_syntax(node: SyntaxValue) -> str:
    """Render source syntax canonically, without positions or doc comments.

    Parameters
    ----------
    node : SyntaxValue
        A syntax node, a tuple of them, or a leaf.

    Returns
    -------
    str
        A rendering in which every node shows its class and its fields by
        name, so two syntax trees render alike exactly when they say the
        same thing, wherever they were written.
    """
    if isinstance(node, tuple):
        return "(" + ", ".join(canonical_syntax(item) for item in node) + ")"
    if isinstance(node, dx.Model):
        fields = ", ".join(
            f"{name}={canonical_syntax(getattr(node, name))}"
            for name in type(node).__field_specs__
            if name not in _POSITION_FIELDS
        )
        return f"{type(node).__name__}({fields})"
    return repr(node)


class GeneratedDeclaration(ValueModel):
    """One declaration the meta phase generated and spliced.

    Parameters
    ----------
    name
        The declaration's name.
    statement
        The declaration, as source syntax, or a generated property, which
        the run-time module keeps among its tests.
    provenance
        Where it came from and the digest of everything it depends on.
    """

    name: str
    statement: Statement | TestDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    provenance: MetaProvenance


__all__ = [
    "GeneratedDeclaration",
    "MetaProvenance",
    "SyntaxValue",
    "canonical_syntax",
    "provenance_digest",
]
