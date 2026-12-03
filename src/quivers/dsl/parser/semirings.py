"""Walk ``semiring`` declarations and a deduction's semiring parameter."""

from __future__ import annotations

from quivers.dsl.ast_nodes import DeductionSemiring, SemiringDecl, ViewAssumptionDecl
from quivers.dsl.parser._helpers import _field_text
from quivers.dsl.parser._registry import _Tree


def walk_semiring_decl(
    t: _Tree, vid: str, *, docs: tuple[str, ...] = ()
) -> SemiringDecl:
    """Read a ``semiring`` declaration.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``semiring_decl`` vertex.
    docs : tuple of str
        Its doc comment lines.

    Returns
    -------
    SemiringDecl
        The declaration.
    """
    line, col = t.line_col(vid)
    assumptions: list[ViewAssumptionDecl] = []
    for assumption in t.fields(vid, "assumptions"):
        for equation in t.fields(assumption, "equations"):
            a_line, a_col = t.line_col(equation)
            assumptions.append(
                ViewAssumptionDecl(equation=t.text(equation), line=a_line, col=a_col)
            )
    return SemiringDecl(
        name=_field_text(t, vid, "name"),
        theory=_field_text(t, vid, "theory"),
        algebra=_field_text(t, vid, "algebra"),
        carrier=_field_text(t, vid, "carrier"),
        assumptions=tuple(assumptions),
        docs=docs,
        line=line,
        col=col,
    )


def walk_deduction_semiring(t: _Tree, vid: str | None) -> DeductionSemiring | None:
    """Read the semiring parameter of a deduction header, if it has one.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str or None
        The ``deduction_semiring`` vertex, or ``None`` for a header
        without one.

    Returns
    -------
    DeductionSemiring or None
        The parameter.
    """
    if vid is None:
        return None
    line, col = t.line_col(vid)
    instance = t.field(vid, "instance")
    theory = t.field(vid, "theory")
    return DeductionSemiring(
        name=_field_text(t, vid, "name"),
        instance=None if instance is None else t.text(instance),
        theory=None if theory is None else t.text(theory),
        line=line,
        col=col,
    )


__all__ = ["walk_deduction_semiring", "walk_semiring_decl"]
