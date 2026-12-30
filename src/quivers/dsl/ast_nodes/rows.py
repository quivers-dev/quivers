"""Source nodes for rows, records, variants, and function values.

Record and variant types share one row syntax, a row predicate relates the
row binders of a static telescope, and records, injections, and ``case``
functions are pure expressions of the shared expression tree.
"""

from __future__ import annotations

from typing import Literal


from quivers._values import SettledModel
from quivers.dsl.ast_nodes._shared import Statement
from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.dsl.ast_nodes.qiec import (
    QiecBinder,
    QiecKindExpr,
    QiecTypeExpr,
)


class QiecRowKind(QiecKindExpr):
    """The kind ``Row`` of a row binder.

    Parameters
    ----------
    kind
        The discriminator; always ``"qiec_row_kind"``.
    """

    kind: Literal["qiec_row_kind"] = "qiec_row_kind"


class QiecRowField(SettledModel):
    """One entry ``label : T`` of a row; a bare label carries ``Unit``.

    Parameters
    ----------
    label
        The entry's label.
    type
        Its type, or None for a bare label.
    default
        The value a record of a declared record type takes for the field
        when it omits it, written ``label : T = EXPR``; None when the field
        has no default. Only a field of a ``record`` declaration has one.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    label: str
    type: QiecTypeExpr | None = None
    default: LetExprNode | None = None
    line: int = 0
    col: int = 0


class QiecRecordType(QiecTypeExpr):
    """A record type ``{l : T, ... | r}``.

    Parameters
    ----------
    fields
        The explicit entries, in source order.
    tail
        The row variable standing for further entries, or None.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_record_type"``.
    """

    fields: tuple[QiecRowField, ...] = ()
    tail: str | None = None
    line: int = 0
    col: int = 0
    kind: Literal["qiec_record_type"] = "qiec_record_type"


class QiecVariantType(QiecTypeExpr):
    """A variant type ``<l : T, m, ... | r>``.

    Parameters
    ----------
    fields
        The explicit alternatives, in source order.
    tail
        The row variable standing for further alternatives, or None.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_variant_type"``.
    """

    fields: tuple[QiecRowField, ...] = ()
    tail: str | None = None
    line: int = 0
    col: int = 0
    kind: Literal["qiec_variant_type"] = "qiec_variant_type"


class QiecRowPredicate(QiecBinder):
    """A row predicate in a static telescope.

    Parameters
    ----------
    left
        The first operand; a bare row variable ``r`` is the row ``{| r}``.
    right
        The second part of a combination ``left ++ right ~ result``, or
        None for a containment.
    result
        The combined row of a combination, or None for a containment.
    larger
        The containing row of a containment ``left <= larger``, or None
        for a combination.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"qiec_row_predicate"``.
    """

    left: QiecRecordType
    right: QiecRecordType | None = None
    result: QiecRecordType | None = None
    larger: QiecRecordType | None = None
    line: int = 0
    col: int = 0
    kind: Literal["qiec_row_predicate"] = "qiec_row_predicate"


class QiecRecordDecl(Statement):
    """``record NAME[binders] {row}``, a name for a record type.

    Parameters
    ----------
    name
        The record type's name.
    binders
        The static telescope the type is over.
    type
        The record type it names.
    docs
        The doc comment lines attached to the declaration.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"record_decl"``.
    """

    name: str
    binders: tuple[QiecBinder, ...] = ()
    type: QiecRecordType
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["record_decl"] = "record_decl"


class LetExprRecordField(SettledModel):
    """One field ``label = value`` of a record expression.

    Parameters
    ----------
    label
        The field's label.
    value
        Its value.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    label: str
    value: LetExprNode
    line: int = 0
    col: int = 0


class LetExprRecord(LetExprNode):
    """A record ``{l = v, ...}``, or an extension ``{x with l = v, ...}``.

    Parameters
    ----------
    fields
        The fields written, in source order.
    base
        The extended record, or None for a record built from its fields
        alone.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"let_expr_record"``.
    """

    fields: tuple[LetExprRecordField, ...] = ()
    base: LetExprNode | None = None
    line: int = 0
    col: int = 0
    kind: Literal["let_expr_record"] = "let_expr_record"


class LetExprProjection(LetExprNode):
    """The field ``label`` of a record expression.

    A field of a local is written ``x.label`` and parses as one dotted
    name; this node is the same projection on an arbitrary expression,
    which substituting an expression for ``x`` produces.

    Parameters
    ----------
    record
        The record expression.
    label
        The field read.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"let_expr_projection"``.
    """

    record: LetExprNode
    label: str
    line: int = 0
    col: int = 0
    kind: Literal["let_expr_projection"] = "let_expr_projection"


class LetExprInjection(LetExprNode):
    """An injection ``<l = v>`` into one alternative of a variant.

    Parameters
    ----------
    label
        The alternative.
    payload
        The value it carries, or None for ``<l>``, which carries ``unit``.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"let_expr_injection"``.
    """

    label: str
    payload: LetExprNode | None = None
    line: int = 0
    col: int = 0
    kind: Literal["let_expr_injection"] = "let_expr_injection"


class LetExprCaseBranch(SettledModel):
    """One branch ``l(x) => body`` of a ``case`` function.

    A branch ``inj[k](x) => body`` of a function on a positional sum names
    its summand by position instead.

    Parameters
    ----------
    label
        The alternative the branch handles, or the injection ``inj`` of a
        branch on a sum.
    positions
        The static positions written in brackets after the label, as in
        ``inj[1]``; empty for a branch on a variant.
    binder
        The name its payload is bound to, or None when the branch ignores
        it.
    body
        The branch's result.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    label: str
    positions: tuple[int, ...] = ()
    binder: str | None = None
    body: LetExprNode
    line: int = 0
    col: int = 0


class LetExprCaseValue(LetExprNode):
    """A first-class case ``case { l(x) => e, ... }``: a function on a variant.

    Parameters
    ----------
    branches
        One branch per alternative, in source order.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"let_expr_case_value"``.
    """

    branches: tuple[LetExprCaseBranch, ...]
    line: int = 0
    col: int = 0
    kind: Literal["let_expr_case_value"] = "let_expr_case_value"


__all__ = [
    "LetExprCaseBranch",
    "LetExprCaseValue",
    "LetExprInjection",
    "LetExprProjection",
    "LetExprRecord",
    "LetExprRecordField",
    "QiecRecordDecl",
    "QiecRecordType",
    "QiecRowField",
    "QiecRowKind",
    "QiecRowPredicate",
    "QiecVariantType",
]
