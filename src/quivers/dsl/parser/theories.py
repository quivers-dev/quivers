"""Walk ``theory``, ``view``, and ``model`` declarations."""

from __future__ import annotations

from collections.abc import Callable

from quivers.dsl.ast_nodes import (
    ModelDecl,
    ModelInterpretationDecl,
    TheoryArgument,
    TheoryBinderDecl,
    TheoryDecl,
    TheoryExpr,
    TheoryHiding,
    TheoryIncludeDecl,
    TheoryInputDecl,
    TheoryInstantiation,
    TheoryOperationDecl,
    TheoryParameterDecl,
    TheoryRef,
    TheoryRename,
    TheoryRenaming,
    TheorySortDecl,
    TheorySum,
    ViewAssumptionDecl,
    ViewDecl,
    ViewMappingDecl,
)
from quivers.dsl.ast_nodes.structural import EquationDecl
from quivers.dsl.ast_nodes._shared import OptionEntry
from quivers.dsl.parser._helpers import _field_text, opened_names
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.object_terms import walk_object_term, walk_syntax_equations
from quivers.dsl.parser.options import _walk_option_block

_THEORY_EXPRESSION_KINDS = frozenset(
    {
        "identifier",
        "theory_sum",
        "theory_instantiation",
        "theory_renaming",
        "theory_hiding",
    }
)


def _expression_vertices(t: _Tree, vid: str, field: str) -> list[str]:
    """The theory-expression vertices held by a field.

    A parenthesized expression is a hidden rule, so its parentheses ride
    the same field; only the expression itself is kept.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The parent vertex.
    field : str
        The field.

    Returns
    -------
    list of str
        The expression vertices, in source order.
    """
    return [v for v in t.fields(vid, field) if t.kind(v) in _THEORY_EXPRESSION_KINDS]


def _one_expression(t: _Tree, vid: str, field: str) -> str:
    """The single theory expression held by a field.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The parent vertex.
    field : str
        The field.

    Returns
    -------
    str
        The expression vertex.

    Raises
    ------
    ParseError
        If the field does not hold exactly one expression.
    """
    found = _expression_vertices(t, vid, field)
    if len(found) != 1:
        line, col = t.line_col(vid)
        raise ParseError(f"line {line}, col {col}: expected one theory expression")
    return found[0]


def walk_theory_expression(t: _Tree, vid: str) -> TheoryExpr:
    """Read a theory expression.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A theory-expression vertex.

    Returns
    -------
    TheoryExpr
        The expression.

    Raises
    ------
    ParseError
        If the vertex is not a theory expression.
    """
    kind = t.kind(vid)
    line, col = t.line_col(vid)
    if kind == "identifier":
        return TheoryRef(name=t.text(vid), line=line, col=col)
    if kind == "theory_sum":
        return TheorySum(
            summands=tuple(
                walk_theory_expression(t, s)
                for s in _expression_vertices(t, vid, "summands")
            ),
            shared=tuple(t.text(s) for s in t.fields(vid, "shared")),
            line=line,
            col=col,
        )
    if kind == "theory_instantiation":
        arguments: list[TheoryArgument] = []
        for argument in t.fields(vid, "arguments"):
            a_line, a_col = t.line_col(argument)
            view = t.field(argument, "view")
            arguments.append(
                TheoryArgument(
                    parameter=_field_text(t, argument, "parameter"),
                    theory=_field_text(t, argument, "theory"),
                    view=None if view is None else t.text(view),
                    line=a_line,
                    col=a_col,
                )
            )
        return TheoryInstantiation(
            theory=_field_text(t, vid, "theory"),
            arguments=tuple(arguments),
            line=line,
            col=col,
        )
    if kind == "theory_renaming":
        renames: list[TheoryRename] = []
        for rename in t.fields(vid, "renames"):
            r_line, r_col = t.line_col(rename)
            renames.append(
                TheoryRename(
                    source=_field_text(t, rename, "source"),
                    target=_field_text(t, rename, "target"),
                    line=r_line,
                    col=r_col,
                )
            )
        return TheoryRenaming(
            theory=walk_theory_expression(t, _one_expression(t, vid, "theory")),
            renames=tuple(renames),
            line=line,
            col=col,
        )
    if kind == "theory_hiding":
        return TheoryHiding(
            theory=walk_theory_expression(t, _one_expression(t, vid, "theory")),
            names=tuple(t.text(n) for n in t.fields(vid, "names")),
            line=line,
            col=col,
        )
    raise ParseError(f"line {line}, col {col}: {kind} is not a theory expression")


def _walk_binder(t: _Tree, vid: str) -> TheoryBinderDecl:
    """Read ``a b : Ob``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A ``theory_binder`` vertex.

    Returns
    -------
    TheoryBinderDecl
        The binder.

    Raises
    ------
    ParseError
        If it has no sort.
    """
    line, col = t.line_col(vid)
    sort = t.field(vid, "sort")
    if sort is None:
        raise ParseError(f"line {line}, col {col}: a binder needs a sort")
    return TheoryBinderDecl(
        names=tuple(t.text(n) for n in t.fields(vid, "names")),
        sort=walk_object_term(t, sort),
        line=line,
        col=col,
    )


def _walk_input(t: _Tree, vid: str) -> TheoryInputDecl:
    """Read one input of an operation.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        A sort, a ``theory_explicit_input``, or a ``theory_implicit_input``.

    Returns
    -------
    TheoryInputDecl
        The input.

    Raises
    ------
    ParseError
        If a named input has no binder.
    """
    kind = t.kind(vid)
    line, col = t.line_col(vid)
    if kind in ("theory_explicit_input", "theory_implicit_input"):
        binder = t.field(vid, "binder")
        if binder is None:
            raise ParseError(f"line {line}, col {col}: an input needs a binder")
        walked = _walk_binder(t, binder)
        return TheoryInputDecl(
            names=walked.names,
            sort=walked.sort,
            implicit=kind == "theory_implicit_input",
            line=line,
            col=col,
        )
    return TheoryInputDecl(sort=walk_object_term(t, vid), line=line, col=col)


def walk_theory_decl(t: _Tree, vid: str, *, docs: tuple[str, ...] = ()) -> TheoryDecl:
    """Read a ``theory`` declaration.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``theory_decl`` vertex.
    docs : tuple of str
        Its doc comment lines.

    Returns
    -------
    TheoryDecl
        The declaration.

    Raises
    ------
    ParseError
        If the body declares two ``equations`` blocks.
    """
    line, col = t.line_col(vid)
    parameters: list[TheoryParameterDecl] = []
    for parameter in t.fields(vid, "parameters"):
        p_line, p_col = t.line_col(parameter)
        parameters.append(
            TheoryParameterDecl(
                name=_field_text(t, parameter, "name"),
                theory=_field_text(t, parameter, "theory"),
                line=p_line,
                col=p_col,
            )
        )
    values = _expression_vertices(t, vid, "value")
    value = walk_theory_expression(t, values[0]) if values else None
    includes: list[TheoryIncludeDecl] = []
    for include in t.fields(vid, "includes"):
        i_line, i_col = t.line_col(include)
        options_vid = t.field(include, "options")
        includes.append(
            TheoryIncludeDecl(
                theory=walk_theory_expression(t, _one_expression(t, include, "theory")),
                options=_walk_option_block(t, options_vid) if options_vid else (),
                line=i_line,
                col=i_col,
            )
        )
    sorts: list[TheorySortDecl] = []
    for block in t.fields(vid, "sorts"):
        for sort in t.fields(block, "sorts"):
            s_line, s_col = t.line_col(sort)
            sorts.append(
                TheorySortDecl(
                    name=_field_text(t, sort, "name"),
                    parameters=tuple(
                        _walk_binder(t, b) for b in t.fields(sort, "parameters")
                    ),
                    line=s_line,
                    col=s_col,
                )
            )
    operations: list[TheoryOperationDecl] = []
    for block in t.fields(vid, "operations"):
        for operation in t.fields(block, "operations"):
            o_line, o_col = t.line_col(operation)
            output = t.field(operation, "output")
            if output is None:
                raise ParseError(
                    f"line {o_line}, col {o_col}: an operation needs a sort"
                )
            operations.append(
                TheoryOperationDecl(
                    name=_field_text(t, operation, "name"),
                    inputs=tuple(
                        _walk_input(t, i) for i in t.fields(operation, "inputs")
                    ),
                    output=walk_object_term(t, output),
                    line=o_line,
                    col=o_col,
                )
            )
    blocks = t.fields(vid, "equations")
    if len(blocks) > 1:
        b_line, b_col = t.line_col(blocks[1])
        raise ParseError(
            f"line {b_line}, col {b_col}: a theory has one `equations` block"
        )
    equations: tuple[EquationDecl, ...] = ()
    equation_options: tuple[OptionEntry, ...] = ()
    assumed = False
    if blocks:
        equations, equation_options, assumed = walk_syntax_equations(t, blocks[0])
    return TheoryDecl(
        name=_field_text(t, vid, "name"),
        parameters=tuple(parameters),
        value=value,
        includes=tuple(includes),
        sorts=tuple(sorts),
        operations=tuple(operations),
        equations=equations,
        equation_options=equation_options,
        assume_terminating=assumed,
        docs=docs,
        line=line,
        col=col,
    )


def walk_view_decl(t: _Tree, vid: str, *, docs: tuple[str, ...] = ()) -> ViewDecl:
    """Read a ``view`` declaration.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``view_decl`` vertex.
    docs : tuple of str
        Its doc comment lines.

    Returns
    -------
    ViewDecl
        The declaration.

    Raises
    ------
    ParseError
        If a mapping lacks a side.
    """
    line, col = t.line_col(vid)
    mappings: list[ViewMappingDecl] = []
    for mapping in t.fields(vid, "mappings"):
        m_line, m_col = t.line_col(mapping)
        source = t.field(mapping, "source")
        target = t.field(mapping, "target")
        if source is None or target is None:
            raise ParseError(f"line {m_line}, col {m_col}: a mapping needs two sides")
        mappings.append(
            ViewMappingDecl(
                source=walk_object_term(t, source),
                target=walk_object_term(t, target),
                line=m_line,
                col=m_col,
            )
        )
    assumptions: list[ViewAssumptionDecl] = []
    for assumption in t.fields(vid, "assumptions"):
        for equation in t.fields(assumption, "equations"):
            a_line, a_col = t.line_col(equation)
            assumptions.append(
                ViewAssumptionDecl(equation=t.text(equation), line=a_line, col=a_col)
            )
    name = _field_text(t, vid, "name")
    return ViewDecl(
        name=name,
        domain=_field_text(t, vid, "domain"),
        codomain=_field_text(t, vid, "codomain"),
        mappings=tuple(mappings),
        assumptions=tuple(assumptions),
        docs=docs,
        line=line,
        col=col,
        opened=opened_names(t, vid, name),
    )


def walk_model_decl(t: _Tree, vid: str, *, docs: tuple[str, ...] = ()) -> ModelDecl:
    """Read a ``model`` declaration.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``model_decl`` vertex.
    docs : tuple of str
        Its doc comment lines.

    Returns
    -------
    ModelDecl
        The declaration.

    Raises
    ------
    ParseError
        If the construction is neither ``reduct`` nor ``free``.
    """
    line, col = t.line_col(vid)
    name = _field_text(t, vid, "name")
    construction = t.field(vid, "construction")
    if construction is not None:
        word = t.text(construction)
        if word not in ("reduct", "free"):
            raise ParseError(
                f"line {line}, col {col}: a model is constructed by `reduct` or `free`"
            )
        return ModelDecl(
            name=name,
            construction="reduct" if word == "reduct" else "free",
            source=_field_text(t, vid, "source"),
            view=_field_text(t, vid, "view"),
            docs=docs,
            line=line,
            col=col,
        )
    interpretations: list[ModelInterpretationDecl] = []
    for interpretation in t.fields(vid, "interpretations"):
        i_line, i_col = t.line_col(interpretation)
        interpretations.append(
            ModelInterpretationDecl(
                symbol=_field_text(t, interpretation, "symbol"),
                value=_field_text(t, interpretation, "value"),
                line=i_line,
                col=i_col,
            )
        )
    return ModelDecl(
        name=name,
        theory=_field_text(t, vid, "theory"),
        interpretations=tuple(interpretations),
        docs=docs,
        line=line,
        col=col,
    )


THEORY_WALKERS: dict[str, Callable[..., TheoryDecl | ViewDecl | ModelDecl]] = {
    "theory_decl": walk_theory_decl,
    "view_decl": walk_view_decl,
    "model_decl": walk_model_decl,
}
"""The walker of each theory-layer declaration kind."""


__all__ = [
    "THEORY_WALKERS",
    "walk_model_decl",
    "walk_theory_decl",
    "walk_theory_expression",
    "walk_view_decl",
]
