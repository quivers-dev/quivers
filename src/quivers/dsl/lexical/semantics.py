"""Semantic types of categories, and the typing check of lexical meanings.

``semantics Ty`` and its clauses ``S => T``, ``Fwd(A, B) => Arr(B, A)``
give each category a semantic type by structural recursion: the first
clause whose category pattern matches gives the type, with each pattern
variable standing for the type of the category it matched. The types are
terms of the syntax the judgment ``Ty(ctx, term, type)`` types; every
meaning a deduction's lexicon assigns, written or synthesized, must have a
derivation of ``Ty`` in the empty context at the semantic type of its
category.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from quivers.dsl import ast_nodes as surface
from quivers.dsl._object_languages import compile_judgments, logical_form
from quivers.dsl.ast_nodes.lexical import SemanticsDecl
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.compiler.structural import _signature_from_declaration
from quivers.dsl.lexical.errors import LexicalError
from quivers.dsl.lexical.terms import (
    Node,
    Term,
    Variable,
    from_object,
    match,
    render,
    substitute,
)
from quivers.structural.theories.judgments import (
    ContextValue,
    JudgmentError,
    JudgmentFailure,
    JudgmentSystem,
)
from quivers.structural.patterns import from_term
from quivers.structural.signature import Signature
from quivers.structural.signature import Term as SyntaxTerm


def judgment_systems(statements: Sequence[object]) -> dict[str, JudgmentSystem]:
    """Build the judgment systems a module declares.

    Parameters
    ----------
    statements : Sequence[object]
        The module's statements.

    Returns
    -------
    dict[str, JudgmentSystem]
        Each judgment's system, by name.

    Raises
    ------
    LexicalError
        If a syntax or a judgment does not compile.
    """
    signatures: dict[str, Signature] = {}
    judgments: list[surface.JudgmentDecl] = []
    for statement in statements:
        if isinstance(statement, surface.SyntaxDecl):
            try:
                signatures[statement.name] = _signature_from_declaration(statement)
            except CompileError as error:
                raise LexicalError(str(error), error.line, error.col) from error
        elif isinstance(statement, surface.JudgmentDecl):
            judgments.append(statement)
    try:
        return compile_judgments(judgments, signatures)
    except CompileError as error:
        raise LexicalError(str(error), error.line, error.col) from error


class SemanticTypes:
    """The semantic types of one deduction's categories.

    Parameters
    ----------
    declaration : SemanticsDecl
        The ``semantics`` block.
    is_atom : Callable[[str], bool]
        Whether a name is one of the deduction's atoms.
    judgments : Mapping[str, JudgmentSystem]
        The module's judgments.
    owner : str
        The deduction, for diagnostics.

    Raises
    ------
    LexicalError
        If the judgment is undeclared, is not ``Ty(ctx, term, type)``, or
        neither descends nor states a budget.
    """

    def __init__(
        self,
        declaration: SemanticsDecl,
        is_atom: Callable[[str], bool],
        judgments: Mapping[str, JudgmentSystem],
        owner: str,
    ) -> None:
        self.declaration = declaration
        self.owner = owner
        system = judgments.get(declaration.judgment)
        if system is None:
            raise LexicalError(
                f"{owner}: semantics names {declaration.judgment!r}, which is not a "
                "declared judgment",
                declaration.line,
                declaration.col,
            )
        form = system.forms[declaration.judgment]
        contexts = [a for a in form.arguments if a.context]
        if len(form.arguments) != 3 or len(contexts) != 1:
            raise LexicalError(
                f"{owner}: semantics checks meanings with "
                f"{declaration.judgment!r} as Ty(ctx, term, type)",
                declaration.line,
                declaration.col,
            )
        try:
            system.require_bounded(declaration.judgment)
        except JudgmentError as error:
            raise LexicalError(
                f"{owner}: {error}", declaration.line, declaration.col
            ) from error
        self.system = system
        self.clauses: list[tuple[Term, Term, surface.ObjectExpr]] = []
        for clause in declaration.clauses:
            pattern = from_object(
                clause.category,
                is_atom,
                owner=f"{owner}: semantic clause",
            )
            variables = _pattern_variables(pattern)
            type_term = from_object(
                clause.type_expr,
                lambda name, bound=variables: name not in bound,
                owner=f"{owner}: semantic clause",
            )
            self.clauses.append((pattern, type_term, clause.category))

    def type_of(self, category: Term, line: int, col: int) -> Term:
        """The semantic type of a ground category.

        Parameters
        ----------
        category : Term
            The category.
        line : int
            Where it is used.
        col : int
            Where it is used.

        Returns
        -------
        Term
            Its type, a ground term of the judgment's syntax.

        Raises
        ------
        LexicalError
            If no clause matches the category or one of its parts.
        """
        for pattern, type_term, _ in self.clauses:
            bindings = match(pattern, category)
            if bindings is None:
                continue
            types = {
                name: self.type_of(value, line, col) for name, value in bindings.items()
            }
            return substitute(type_term, types)
        raise LexicalError(
            f"{self.owner}: no semantics clause gives the type of category "
            f"{render(category)}",
            line,
            col,
        )

    def check(
        self, meaning: surface.LetExprNode, category: Term, *, owner: str
    ) -> None:
        """Refuse a meaning without a typing at its category's type.

        Parameters
        ----------
        meaning : LetExprNode
            The meaning.
        category : Term
            Its category.
        owner : str
            The entry, for diagnostics.

        Raises
        ------
        LexicalError
            If the meaning is not a term of the judgment's syntax, or has no
            derivation of the judgment at the category's type; the message
            names the type and the constraint that failed.
        """
        line = getattr(meaning, "line", 0)
        col = getattr(meaning, "col", 0)
        expected = self.type_of(category, line, col)
        signature = self.system.signature
        judgment = self.declaration.judgment
        try:
            term = logical_form(meaning, signature)
            if not isinstance(term, SyntaxTerm):
                raise JudgmentFailure("a meaning is a closed term")
            goal = self.system.goal(
                judgment,
                ContextValue(entries=()),
                term,
                from_term(to_syntax(expected, signature)),
            )
            self.system.derivations(goal, limit=1)
        except JudgmentFailure as error:
            raise LexicalError(
                f"{owner}: its meaning has no derivation of {judgment} at "
                f"{render(expected)}, the type of {render(category)}: {error}",
                line,
                col,
            ) from error


def to_syntax(term: Term, signature: Signature) -> SyntaxTerm:
    """A ground term as a term of a syntax.

    Parameters
    ----------
    term : Term
        The term, over the syntax's constructors.
    signature : Signature
        The syntax.

    Returns
    -------
    SyntaxTerm
        The term.

    Raises
    ------
    LexicalError
        If the term has a variable or a head the syntax does not declare.
    """
    if isinstance(term, Variable):
        raise LexicalError(f"semantic type {term.name!r} is not ground")
    assert isinstance(term, Node)
    if term.head not in signature.constructors:
        raise LexicalError(
            f"semantic type {render(term)} uses {term.head!r}, which is not a "
            f"constructor of syntax {signature.name!r}"
        )
    return SyntaxTerm(
        op=term.head, args=tuple(to_syntax(a, signature) for a in term.args)
    )


def _pattern_variables(term: Term) -> frozenset[str]:
    """The variables of a clause pattern.

    Parameters
    ----------
    term : Term
        The pattern.

    Returns
    -------
    frozenset[str]
        The names.
    """
    if isinstance(term, Variable):
        return frozenset({term.name})
    assert isinstance(term, Node)
    return frozenset(name for a in term.args for name in _pattern_variables(a))


__all__ = ["SemanticTypes", "judgment_systems", "to_syntax"]
