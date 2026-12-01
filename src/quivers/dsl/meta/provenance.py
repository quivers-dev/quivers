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

import hashlib
from collections.abc import Sequence

import didactic.api as dx

from quivers._values import HeldValue

_DOMAIN = b"quivers.meta.provenance/1"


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
        The SHA-256 digest of the meta inputs and the declaration.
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
        The hexadecimal SHA-256 digest. Each part is length-prefixed, so no
        two different sequences of parts digest alike.
    """
    digest = hashlib.sha256(_DOMAIN)
    for group in ((library,), tuple(closure), tuple(inputs), (declaration,)):
        digest.update(len(group).to_bytes(8, "big"))
        for part in group:
            encoded = part.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return digest.hexdigest()


_POSITION_FIELDS = frozenset({"line", "col", "docs"})
"""Syntax fields that record where and how code was written, not what it says."""


def canonical_syntax(node: HeldValue) -> str:
    """Render source syntax canonically, without positions or doc comments.

    Parameters
    ----------
    node : HeldValue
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


__all__ = ["MetaProvenance", "canonical_syntax", "provenance_digest"]
