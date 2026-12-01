"""Walk second-order terms, signature equations, and judgment declarations."""

from __future__ import annotations

import ast
from collections.abc import Callable

from quivers.dsl.ast_nodes import (
    EquationDecl,
    JudgmentArgumentDecl,
    JudgmentDecl,
    JudgmentRuleDecl,
    OptionEntry,
)
from quivers.dsl.parser._helpers import _field_text
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.options import _walk_option_block
from quivers.structural.patterns import PatternSyntax


def walk_object_term(t: _Tree, vid: str) -> PatternSyntax:
    """Read a written second-order term.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        An ``_object_term`` or ``_object_term_argument`` vertex.

    Returns
    -------
    PatternSyntax
        The term as written, names unresolved.

    Raises
    ------
    ParseError
        If the vertex is not a term, or a binder's dot follows a name with
        no space so that the name and the body read as one dotted name.
    """
    kind = t.kind(vid)
    line, col = t.line_col(vid)
    if kind == "identifier":
        return PatternSyntax(kind="name", name=t.text(vid), line=line, col=col)
    if kind == "string":
        return PatternSyntax(
            kind="leaf", leaf=ast.literal_eval(t.text(vid)), line=line, col=col
        )
    if kind == "integer":
        return PatternSyntax(kind="leaf", leaf=int(t.text(vid)), line=line, col=col)
    if kind == "object_term_application":
        return PatternSyntax(
            kind="apply",
            name=_field_text(t, vid, "head"),
            args=tuple(walk_object_term(t, a) for a in t.fields(vid, "arguments")),
            line=line,
            col=col,
        )
    if kind == "object_term_instantiation":
        head = _field_text(t, vid, "head")
        return PatternSyntax(
            kind="instance",
            name=head,
            args=tuple(walk_object_term(t, a) for a in t.fields(vid, "arguments")),
            line=line,
            col=col,
        )
    if kind == "object_term_abstraction":
        body = t.field(vid, "body")
        if body is None:
            raise ParseError(f"line {line}, col {col}: an abstraction needs a body")
        return PatternSyntax(
            kind="abstract",
            names=tuple(t.text(n) for n in t.fields(vid, "names")),
            args=(walk_object_term(t, body),),
            line=line,
            col=col,
        )
    if kind == "context_extension":
        context = t.field(vid, "context")
        if context is None or t.kind(context) != "identifier":
            raise ParseError(
                f"line {line}, col {col}: a context extension starts with a context "
                "name, as in `(ctx, x : A)`"
            )
        entries = t.fields(vid, "entries")
        types = []
        for entry in entries:
            type_vid = t.field(entry, "type")
            if type_vid is None:
                raise ParseError(
                    f"line {line}, col {col}: a context entry needs a type"
                )
            types.append(walk_object_term(t, type_vid))
        return PatternSyntax(
            kind="extend",
            name=t.text(context),
            names=tuple(_field_text(t, entry, "name") for entry in entries),
            args=tuple(types),
            line=line,
            col=col,
        )
    raise ParseError(f"line {line}, col {col}: {kind} is not a term")


def walk_signature_equations(
    t: _Tree, vid: str
) -> tuple[tuple[EquationDecl, ...], tuple[OptionEntry, ...], bool]:
    """Read a signature's ``equations`` block.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``signature_equations`` vertex.

    Returns
    -------
    tuple
        The equations, the block's options, and whether termination is
        assumed.
    """
    options_vid = t.field(vid, "options")
    options = _walk_option_block(t, options_vid) if options_vid else ()
    equations: list[EquationDecl] = []
    for equation in t.fields(vid, "equations"):
        line, col = t.line_col(equation)
        left = t.field(equation, "left")
        right = t.field(equation, "right")
        if left is None or right is None:
            raise ParseError(f"line {line}, col {col}: an equation needs two sides")
        oriented = any("~>" in text for text in _tokens(t, equation))
        equations.append(
            EquationDecl(
                name=_field_text(t, equation, "name"),
                left=walk_object_term(t, left),
                right=walk_object_term(t, right),
                oriented=oriented,
                line=line,
                col=col,
            )
        )
    assumed = bool(t.fields(vid, "assumptions"))
    return tuple(equations), options, assumed


def _tokens(t: _Tree, vid: str) -> list[str]:
    """The anonymous token texts recorded on a vertex.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The vertex.

    Returns
    -------
    list of str
        The interstitial texts, in order.
    """
    consts = t.consts(vid)
    found: list[str] = []
    index = 0
    while f"interstitial-{index}" in consts:
        found.append(consts[f"interstitial-{index}"])
        index += 1
    return found


def walk_judgment_decl(
    t: _Tree,
    vid: str,
    line: int,
    col: int,
    *,
    docs: tuple[str, ...],
    pragma: Callable[[_Tree, str], tuple[OptionEntry, ...]],
) -> JudgmentDecl:
    """Read a ``judgment`` declaration.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``judgment_decl`` vertex.
    line, col : int
        Its position.
    docs : tuple of str
        Its doc comment lines, read by the statement walker.
    pragma : Callable
        The walker of a rule's trailing pragma.

    Returns
    -------
    JudgmentDecl
        The declaration.

    Raises
    ------
    ParseError
        If an argument has no mode or a rule no conclusion.
    """
    arguments: list[JudgmentArgumentDecl] = []
    for argument in t.fields(vid, "arguments"):
        sort = t.field(argument, "sort")
        words = " ".join(_tokens(t, argument)).split()
        mode = "out" if "out" in words else "in" if "in" in words else None
        if sort is None or mode is None:
            raise ParseError(
                f"line {line}, col {col}: a judgment argument needs a mode"
            )
        entry = t.field(sort, "argument")
        arguments.append(
            JudgmentArgumentDecl(
                name=_field_text(t, argument, "name"),
                sort=_field_text(t, sort, "name"),
                argument=t.text(entry) if entry is not None else None,
                mode=mode,
            )
        )
    rules: list[JudgmentRuleDecl] = []
    for rule in t.fields(vid, "rules"):
        rule_line, rule_col = t.line_col(rule)
        conclusion = t.field(rule, "conclusion")
        if conclusion is None:
            raise ParseError(
                f"line {rule_line}, col {rule_col}: a rule needs a conclusion"
            )
        written = t.field(rule, "pragma")
        rules.append(
            JudgmentRuleDecl(
                name=_field_text(t, rule, "name"),
                schematic=tuple(t.text(s) for s in t.fields(rule, "schematic")),
                premises=tuple(
                    walk_object_term(t, p) for p in t.fields(rule, "premises")
                ),
                conclusion=walk_object_term(t, conclusion),
                options=pragma(t, written) if written else (),
                line=rule_line,
                col=rule_col,
            )
        )
    options_vid = t.field(vid, "options")
    return JudgmentDecl(
        name=_field_text(t, vid, "name"),
        arguments=tuple(arguments),
        rules=tuple(rules),
        options=_walk_option_block(t, options_vid) if options_vid else (),
        docs=docs,
        line=line,
        col=col,
    )


__all__ = ["walk_judgment_decl", "walk_object_term", "walk_signature_equations"]
