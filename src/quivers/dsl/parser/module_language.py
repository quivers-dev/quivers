"""Walkers for the module language: signatures, modules, and specifications.

A signature's items and a module's body are ordinary statements, walked by
the statement walker the dispatcher passes in, so every declaration form a
file may hold is also an item of a module body or, where it specifies an
item, of a signature.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, cast

from quivers.dsl.ast_nodes import ExportDecl, ExprIdent, Statement
from quivers.dsl.parser._test_kinds import TEST_KINDS
from quivers.dsl.parser.testing import walk_test_decl
from quivers.dsl.ast_nodes.module_language import (
    AlphabetSpec,
    DeductionSpec,
    ImplicitDecl,
    LawDecl,
    ModuleApplication,
    ModuleDecl,
    ModuleExpr,
    ModuleParameter,
    ModulePath,
    ModuleSeal,
    ModuleSpec,
    QiecComputationSpec,
    QiecFamilySpec,
    RelationSpec,
    AlphabetSharing,
    SharingConstraint,
    SignatureConstraint,
    SignatureDecl,
    SignatureExpr,
    SignatureInclude,
)
from quivers.dsl.ast_nodes.qiec import QiecTypeName
from quivers.dsl.ast_nodes.rows import QiecRecordType
from quivers.dsl.parser._helpers import _field_text, _required_field
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.expressions import _walk_let_arith
from quivers.dsl.parser.expressions import _walk_type as _walk_object_type
from quivers.dsl.parser.semirings import walk_deduction_semiring
from quivers.dsl.parser.qiec import (
    _docs,
    _walk_effect_row,
    _walk_index_telescope_field,
    _walk_kind,
    _walk_relation_tape,
    _walk_telescope_field,
    _walk_type,
    _walk_value_parameter,
)

MODULE_LANGUAGE_KINDS = frozenset(
    {
        "signature_decl",
        "module_decl",
        "implicit_decl",
        "alphabet_spec",
        "relation_spec",
        "family_spec",
        "computation_spec",
        "deduction_spec",
        "module_spec",
        "signature_include",
    }
)
"""The statement kinds this module walks (``program_spec`` shares the
program header walker of `quivers.dsl.parser.statements`)."""

type StatementWalker = Callable[[_Tree, str], Statement | list[Statement]]
"""Walks one statement vertex, as the statement dispatcher does."""

_MODULE_PARAMETER_KINDS = frozenset(
    {"qiec_module_parameter", "qiec_implicit_module_parameter"}
)


def _walk_sharing_constraint(t: _Tree, vid: str) -> SignatureConstraint:
    """Walk one sharing constraint of a signature expression.

    Parameters
    ----------
    t : _Tree
        The tree.
    vid : str
        A ``sharing_constraint`` vertex.

    Returns
    -------
    SignatureConstraint
        A ``with alphabet`` constraint when the vertex has an ``alphabet``
        field, else a ``with family`` constraint.

    Raises
    ------
    ParseError
        If a ``with family`` constraint lacks its type.
    """
    line, col = t.line_col(vid)
    alphabet = t.field(vid, "alphabet")
    if alphabet is not None:
        return AlphabetSharing(
            name=_field_text(t, vid, "name"),
            alphabet=t.text(alphabet),
            line=line,
            col=col,
        )
    return SharingConstraint(
        name=_field_text(t, vid, "name"),
        type_expr=_walk_type(t, _required_field(t, vid, "type")),
        line=line,
        col=col,
    )


def walk_signature_expr(t: _Tree, vid: str) -> SignatureExpr:
    """Walk a signature reference and its sharing constraints, or a deduction bound.

    Parameters
    ----------
    t : _Tree
        The tree.
    vid : str
        A ``signature_expr`` vertex.

    Returns
    -------
    SignatureExpr
        The reference, read through the tree's name view.
    """
    line, col = t.line_col(vid)
    core = t.field(vid, "core")
    if core is not None:
        return SignatureExpr(
            core=t.text(core),
            semiring=walk_deduction_semiring(t, t.field(vid, "semiring")),
            line=line,
            col=col,
        )
    return SignatureExpr(
        base=_field_text(t, vid, "base"),
        constraints=tuple(
            _walk_sharing_constraint(t, item) for item in t.fields(vid, "constraints")
        ),
        line=line,
        col=col,
    )


def walk_module_expr(t: _Tree, vid: str) -> ModuleExpr:
    """Walk a module expression.

    Parameters
    ----------
    t : _Tree
        The tree.
    vid : str
        A module-expression vertex.

    Returns
    -------
    ModuleExpr
        The expression.

    Raises
    ------
    ParseError
        If the vertex is not a module expression.
    """
    kind = t.kind(vid)
    line, col = t.line_col(vid)
    if kind == "module_path":
        return ModulePath(name=_field_text(t, vid, "name"), line=line, col=col)
    if kind == "module_application":
        return ModuleApplication(
            functor=_field_text(t, vid, "functor"),
            arguments=tuple(
                walk_module_expr(t, item) for item in t.fields(vid, "arguments")
            ),
            line=line,
            col=col,
        )
    if kind == "module_seal":
        return ModuleSeal(
            module=walk_module_expr(t, _required_field(t, vid, "module")),
            signature=walk_signature_expr(t, _required_field(t, vid, "signature")),
            line=line,
            col=col,
        )
    if kind == "module_paren":
        return walk_module_expr(t, _required_field(t, vid, "module"))
    raise ParseError(f"line {line}, col {col}: {kind!r} is not a module expression")


def _walk_body(
    t: _Tree, statements: list[str], walk_statement: StatementWalker
) -> tuple[Statement, ...]:
    """Walk a body's statements, expanding ``export`` as a file does."""
    out: list[Statement] = []
    for vid in statements:
        if t.kind(vid) in ("line_comment", "block_comment"):
            continue
        if t.kind(vid) == "exported_decl":
            inner = _required_field(t, vid, "declaration")
            line, col = t.line_col(vid)
            walked = walk_statement(t, inner)
            out.extend(walked if isinstance(walked, list) else [walked])
            name = t.field(inner, "name")
            if name is None and t.kind(inner) == "implicit_decl":
                name = t.field(_required_field(t, inner, "declaration"), "name")
            if name is not None:
                out.append(
                    ExportDecl(
                        expr=ExprIdent(name=t.text(name), line=line, col=col),
                        line=line,
                        col=col,
                    )
                )
            continue
        walked = walk_statement(t, vid)
        out.extend(walked if isinstance(walked, list) else [walked])
    return tuple(out)


def _walk_module_decl(
    t: _Tree, vid: str, walk_statement: StatementWalker
) -> ModuleDecl:
    line, col = t.line_col(vid)
    signature = t.field(vid, "signature")
    sealed = t.field(vid, "sealed")
    definition = t.field(vid, "definition")
    ascribed = signature if signature is not None else sealed
    body = tuple(t.fields(vid, "body"))
    return ModuleDecl(
        name=_field_text(t, vid, "name"),
        parameters=tuple(
            ModuleParameter(
                name=_field_text(t, item, "name"),
                signature=walk_signature_expr(t, _required_field(t, item, "signature")),
                line=t.line_col(item)[0],
                col=t.line_col(item)[1],
            )
            for item in t.fields(vid, "parameters")
        ),
        signature=walk_signature_expr(t, ascribed) if ascribed is not None else None,
        sealed=sealed is not None,
        definition=walk_module_expr(t, definition) if definition is not None else None,
        body=_walk_body(
            t,
            tuple(child for child in body if t.kind(child) not in TEST_KINDS),
            walk_statement,
        ),
        tests=tuple(
            walk_test_decl(t, child) for child in body if t.kind(child) in TEST_KINDS
        ),
        docs=_docs(t, vid),
        line=line,
        col=col,
    )


def walk_signature_law(t: _Tree, vid: str) -> LawDecl:
    """Read one law of a signature's ``equations`` block.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``law_decl`` vertex.

    Returns
    -------
    LawDecl
        The law.
    """
    line, col = t.line_col(vid)
    guard = t.field(vid, "guard")
    tolerance = t.field(vid, "tolerance")
    return LawDecl(
        name=_field_text(t, vid, "name"),
        left=_walk_let_arith(t, _required_field(t, vid, "left")),
        right=_walk_let_arith(t, _required_field(t, vid, "right")),
        guard=None if guard is None else _walk_let_arith(t, guard),
        tolerance=None if tolerance is None else _walk_let_arith(t, tolerance),
        line=line,
        col=col,
    )


def walk_module_language_statement(
    t: _Tree, vid: str, walk_statement: StatementWalker
) -> Statement:
    """Walk one module-language statement.

    Parameters
    ----------
    t : _Tree
        The tree.
    vid : str
        A vertex whose kind is in `MODULE_LANGUAGE_KINDS`.
    walk_statement : StatementWalker
        Walks the statements of a body or a signature.

    Returns
    -------
    Statement
        The walked statement.

    Raises
    ------
    ParseError
        If the vertex is not a module-language statement.
    """
    kind = t.kind(vid)
    line, col = t.line_col(vid)
    if kind == "signature_decl":
        definition = t.field(vid, "definition")
        return SignatureDecl(
            name=_field_text(t, vid, "name"),
            items=_walk_body(t, t.fields(vid, "items"), walk_statement),
            definition=(
                walk_signature_expr(t, definition) if definition is not None else None
            ),
            equations=tuple(
                walk_signature_law(t, law)
                for block in t.fields(vid, "laws")
                for law in t.fields(block, "laws")
            ),
            docs=_docs(t, vid),
            line=line,
            col=col,
        )
    if kind == "module_decl":
        return _walk_module_decl(t, vid, walk_statement)
    if kind == "implicit_decl":
        return ImplicitDecl(
            declaration=_walk_module_decl(
                t, _required_field(t, vid, "declaration"), walk_statement
            ),
            line=line,
            col=col,
        )
    if kind == "relation_spec":
        weights = t.field(vid, "weights")
        return RelationSpec(
            name=_field_text(t, vid, "name"),
            algebra=cast(Literal["markov", "logprob"], _field_text(t, vid, "algebra")),
            tapes=tuple(
                _walk_relation_tape(t, tape) for tape in t.fields(vid, "tapes")
            ),
            weights=QiecRecordType()
            if weights is None
            else cast(QiecRecordType | QiecTypeName, _walk_type(t, weights)),
            docs=_docs(t, vid),
            line=line,
            col=col,
        )
    if kind == "alphabet_spec":
        return AlphabetSpec(
            name=_field_text(t, vid, "name"),
            uniquely_decodable=t.field(vid, "decoding") is not None,
            docs=_docs(t, vid),
            line=line,
            col=col,
        )
    if kind == "family_spec":
        definition = t.field(vid, "definition")
        return QiecFamilySpec(
            name=_field_text(t, vid, "name"),
            parameters=_walk_telescope_field(t, vid, "parameters"),
            indices=_walk_index_telescope_field(t, vid, "indices"),
            result_kind=_walk_kind(t, _required_field(t, vid, "kind")),
            definition=_walk_type(t, definition) if definition is not None else None,
            docs=_docs(t, vid),
            line=line,
            col=col,
        )
    if kind == "computation_spec":
        for item in t.fields(vid, "parameters"):
            if t.kind(item) in _MODULE_PARAMETER_KINDS:
                item_line, item_col = t.line_col(item)
                raise ParseError(
                    f"line {item_line}, col {item_col}: a computation specified in "
                    "a signature takes no module parameter; specify the module "
                    "as an item of the signature instead"
                )
        return QiecComputationSpec(
            name=_field_text(t, vid, "name"),
            binders=_walk_telescope_field(t, vid, "binders"),
            parameters=tuple(
                _walk_value_parameter(t, item) for item in t.fields(vid, "parameters")
            ),
            result_type=_walk_type(t, _required_field(t, vid, "result")),
            effects=_walk_effect_row(t, _required_field(t, vid, "row")),
            docs=_docs(t, vid),
            line=line,
            col=col,
        )
    if kind == "module_spec":
        return ModuleSpec(
            name=_field_text(t, vid, "name"),
            signature=walk_signature_expr(t, _required_field(t, vid, "signature")),
            docs=_docs(t, vid),
            line=line,
            col=col,
        )
    if kind == "signature_include":
        return SignatureInclude(
            signature=walk_signature_expr(t, _required_field(t, vid, "signature")),
            line=line,
            col=col,
        )
    if kind == "deduction_spec":
        return DeductionSpec(
            name=_field_text(t, vid, "name"),
            domain=_walk_object_type(t, _required_field(t, vid, "domain")),
            codomain=_walk_object_type(t, _required_field(t, vid, "codomain")),
            docs=_docs(t, vid),
            line=line,
            col=col,
        )
    raise ParseError(f"line {line}, col {col}: {kind!r} is not a module-language form")


__all__ = [
    "MODULE_LANGUAGE_KINDS",
    "StatementWalker",
    "walk_module_expr",
    "walk_module_language_statement",
    "walk_signature_expr",
]
