"""Tree walkers for the meta-phase statements."""

from __future__ import annotations

from quivers.dsl.ast_nodes._shared import Statement
from quivers.dsl.ast_nodes.meta import (
    DerivingDecl,
    MetaDecl,
    SpliceDecl,
    StaticAssertDecl,
)
from quivers.dsl.ast_nodes.qiec import (
    QiecComputationDecl,
    QiecFamilyDecl,
    QiecIndexDecl,
)
from quivers.dsl.parser._helpers import _field_text, _required_field
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.imports import walk_import
from quivers.dsl.parser.qiec import (
    _docs,
    _walk_qiec_statement,
    _walk_static_arguments,
    _walk_value,
    walk_deriving_clause,
)


META_STATEMENT_KINDS = frozenset(
    {"meta_decl", "static_assert_decl", "splice_decl", "deriving_decl"}
)
"""The vertex kinds of the meta-phase statements."""


def walk_meta_statement(t: _Tree, vid: str) -> Statement:
    """Walk one meta-phase statement.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A vertex whose kind is in `META_STATEMENT_KINDS`.

    Returns
    -------
    Statement
        The `MetaDecl`, `StaticAssertDecl`, `SpliceDecl`, or `DerivingDecl`.

    Raises
    ------
    ParseError
        If the vertex is not a meta-phase statement, or a ``meta`` prefix
        stands before a declaration the meta phase does not hold. A
        ``meta import`` walks to a `MetaDecl` holding the import.
    """
    kind = t.kind(vid)
    line, col = t.line_col(vid)
    if kind == "meta_decl":
        declaration = _required_field(t, vid, "declaration")
        if t.kind(declaration) == "import_decl":
            imported = walk_import(t, declaration, reexport=False)
            return MetaDecl(declaration=imported, line=line, col=col)
        inner = _walk_qiec_statement(t, declaration)
        if not isinstance(inner, QiecComputationDecl | QiecFamilyDecl | QiecIndexDecl):
            raise ParseError(
                f"line {line}, col {col}: `meta` applies to a computation, "
                "family, or index declaration"
            )
        # The declaration's doc comment precedes ``meta`` (or ``export``);
        # the tree reads it as the wrapped declaration's own docs.
        return MetaDecl(declaration=inner, line=line, col=col)
    if kind == "static_assert_decl":
        condition = _required_field(t, vid, "condition")
        return StaticAssertDecl(
            condition=_walk_value(t, condition),
            source=t.text(condition),
            docs=_docs(t, vid),
            line=line,
            col=col,
        )
    if kind == "splice_decl":
        return SpliceDecl(
            generator=_field_text(t, vid, "generator"),
            static_arguments=_walk_static_arguments(t, vid, "static_arguments"),
            arguments=tuple(
                _walk_value(t, argument) for argument in t.fields(vid, "arguments")
            ),
            line=line,
            col=col,
        )
    if kind == "deriving_decl":
        return DerivingDecl(
            classes=walk_deriving_clause(t, _required_field(t, vid, "clause")),
            family=_field_text(t, vid, "family"),
            docs=_docs(t, vid),
            line=line,
            col=col,
        )
    raise ParseError(f"unexpected meta-phase statement kind: {kind}")


__all__: list[str] = []
