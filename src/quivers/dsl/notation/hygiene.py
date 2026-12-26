"""Hygienic expansion: a reading becomes a de Bruijn term by sets of scopes.

Expansion follows Flatt's binding as sets of scopes. Every name carries a
set of scopes. The names a quotation's author writes carry the quotation's
use-site scope; the names a production's template introduces carry its
notation's definition scope and a fresh introduction scope for that one
use. An abstraction adds a fresh scope to its binders and to everything in
its body. A reference resolves to the binding of its name whose scope set
is the largest subset of its own, so a binder a template introduces never
captures a name the author wrote, and a binder the author writes never
captures a name the template introduced.

The resolved term is nameless: a reference becomes the de Bruijn index of
its binder, and an antiquotation, a term of the context its author sees,
is weakened past every binder between it and that context that its author
cannot see.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from typing import Literal

import didactic.api as dx

from quivers.dsl.ast_nodes.notation import NotationAntiquote
from quivers.dsl.notation.enforest import (
    ArgumentAbstraction,
    ArgumentLiteral,
    ArgumentTerm,
    FillBinder,
    FillData,
    FillOperand,
    FillToken,
    ParseAntiquote,
    ParseConstructor,
    ParseFill,
    ParseName,
    ParseNode,
    ParseUse,
    production_of,
)
from quivers.dsl.notation.table import (
    NotationTable,
    Production,
    SyntaxInfo,
    TemplateAbstraction,
    TemplateApply,
    TemplateHole,
    TemplateLeaf,
    TemplateNode,
    TemplateVariable,
    fail,
    written_member,
)
from quivers.dsl.notation.tokens import TokenLiteral, TokenName
from quivers.qiec.names import split_module
from quivers.structural.signature import Term, bound_var

_SCOPES = itertools.count(1)
"""Fresh scope identities, shared by every expansion of the process."""

_DEFINITION_SCOPES: dict[str, int] = {}
"""The definition scope of each notation, by flat name."""


def fresh_scope() -> int:
    """A scope no name carries yet.

    Returns
    -------
    int
        The scope.
    """
    return next(_SCOPES)


def definition_scope(notation: str) -> int:
    """The scope every name a notation's templates introduce carries.

    Parameters
    ----------
    notation : str
        The notation's flat name.

    Returns
    -------
    int
        Its definition scope.
    """
    scope = _DEFINITION_SCOPES.get(notation)
    if scope is None:
        scope = fresh_scope()
        _DEFINITION_SCOPES[notation] = scope
    return scope


# ---------------------------------------------------------------------------
# syntax with scopes


class Syntax(dx.TaggedUnion, discriminator="kind"):
    """Expanded syntax whose names carry sets of scopes."""


class SyntaxName(Syntax):
    """A name and its scopes.

    Parameters
    ----------
    text : str
        The name.
    scopes : tuple[int, ...]
        Its scopes, sorted.
    line, col : int
        Where it is written (for a template name, where the production is
        used).
    """

    text: str
    scopes: tuple[int, ...]
    line: int = 0
    col: int = 0
    kind: Literal["syntax_name"] = "syntax_name"


class SyntaxAbstraction(Syntax):
    """Names bound over a body: a binding argument.

    Parameters
    ----------
    names : tuple[SyntaxName, ...]
        The binders, outermost first.
    body : Syntax
        The body.
    """

    names: tuple[SyntaxName, ...]
    body: Syntax
    kind: Literal["syntax_abstraction"] = "syntax_abstraction"


class SyntaxApply(Syntax):
    """A constructor applied to arguments.

    Parameters
    ----------
    op : str
        The constructor's flat name.
    args : tuple[Syntax, ...]
        Its arguments.
    line, col : int
        Where it is written.
    """

    op: str
    args: tuple[Syntax, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["syntax_apply"] = "syntax_apply"


class SyntaxLeaf(Syntax):
    """A data literal.

    Parameters
    ----------
    text : str
        Its value, for a string.
    number : int
        Its value, for an integer.
    is_text : bool
        Whether it is a string.
    line, col : int
        Where it is written.
    """

    text: str = ""
    number: int = 0
    is_text: bool = True
    line: int = 0
    col: int = 0
    kind: Literal["syntax_leaf"] = "syntax_leaf"


class SyntaxAntiquote(Syntax):
    """An antiquotation and the scopes of where its author wrote it.

    Parameters
    ----------
    antiquote : NotationAntiquote
        The antiquotation.
    scopes : tuple[int, ...]
        Its scopes.
    """

    antiquote: NotationAntiquote
    scopes: tuple[int, ...]
    kind: Literal["syntax_antiquote"] = "syntax_antiquote"


# ---------------------------------------------------------------------------
# nameless terms


class CoreNode(dx.TaggedUnion, discriminator="kind"):
    """A quotation's meaning: a de Bruijn term that may splice host values."""


class CoreShift(dx.Model):
    """Weakening a spliced term past binders of one sort its author cannot see.

    Parameters
    ----------
    sort : str
        The sort whose variables move.
    cutoff : int
        Its variables below the cutoff keep their index.
    amount : int
        What the others gain.
    """

    sort: str
    cutoff: int
    amount: int = 1


class CoreApply(CoreNode):
    """A constructor applied to its arguments.

    Parameters
    ----------
    op : str
        The constructor's flat name.
    path : str
        Its flat name as a member of its sort's family, ``Sig.S.C``.
    syntax : str
        Its signature's flat name.
    args : tuple[CoreNode, ...]
        Its arguments; a binding argument is a `CoreBinding`.
    """

    op: str
    path: str
    syntax: str
    args: tuple[CoreNode, ...] = ()
    kind: Literal["core_apply"] = "core_apply"


class CoreBinding(CoreNode):
    """A binding argument: its body in the scope of its variables.

    Parameters
    ----------
    names : tuple[str, ...]
        The names the quotation gave the bound variables, for display.
    sorts : tuple[str, ...]
        The variables' sorts.
    body : CoreNode
        The body.
    """

    names: tuple[str, ...]
    sorts: tuple[str, ...]
    body: CoreNode
    kind: Literal["core_binding"] = "core_binding"


class CoreVariable(CoreNode):
    """A variable by de Bruijn index.

    Parameters
    ----------
    index : int
        The number of binders of its sort inside its own.
    syntax : str
        The signature's flat name.
    sort : str
        The variable's sort.
    """

    index: int
    syntax: str
    sort: str
    kind: Literal["core_variable"] = "core_variable"


class CoreLeaf(CoreNode):
    """A data literal.

    Parameters
    ----------
    text : str
        Its value, for a string.
    number : int
        Its value, for an integer.
    is_text : bool
        Whether it is a string.
    """

    text: str = ""
    number: int = 0
    is_text: bool = True
    kind: Literal["core_leaf"] = "core_leaf"


class CoreAntiquote(CoreNode):
    """A spliced host value, weakened past the binders its author cannot see.

    Parameters
    ----------
    antiquote : NotationAntiquote
        The antiquotation.
    syntax : str
        The signature of the expected sort.
    sort : str
        The expected sort.
    shifts : tuple[CoreShift, ...]
        The weakenings, innermost binder first.
    depth : int
        How many binders of the quotation enclose it.
    """

    antiquote: NotationAntiquote
    syntax: str
    sort: str
    shifts: tuple[CoreShift, ...] = ()
    depth: int = 0
    kind: Literal["core_antiquote"] = "core_antiquote"


class _Binding(dx.Model):
    """One binder in scope during resolution."""

    name: str
    scopes: tuple[int, ...]
    syntax: str
    sort: str

    @property
    def scope_set(self) -> frozenset[int]:
        """The binder's scopes as a set.

        Returns
        -------
        frozenset[int]
            Its scopes.
        """
        return frozenset(self.scopes)


# ---------------------------------------------------------------------------
# expansion


class _Expander:
    """Expand one reading into syntax with scopes."""

    def __init__(self, table: NotationTable, use_scope: int) -> None:
        self.table = table
        self.use = (use_scope,)

    def expand(self, node: ParseNode) -> Syntax:
        if isinstance(node, ParseName):
            token = node.token
            return SyntaxName(
                text=token.text, scopes=self.use, line=token.line, col=token.col
            )
        if isinstance(node, ParseAntiquote):
            return SyntaxAntiquote(antiquote=node.token.antiquote, scopes=self.use)
        if isinstance(node, ParseConstructor):
            args: list[Syntax] = []
            for argument in node.args:
                if isinstance(argument, ArgumentAbstraction):
                    args.append(
                        SyntaxAbstraction(
                            names=tuple(self.user_name(n) for n in argument.names),
                            body=self.expand(argument.body),
                        )
                    )
                elif isinstance(argument, ArgumentLiteral):
                    args.append(self.leaf(argument.literal))
                else:
                    assert isinstance(argument, ArgumentTerm)
                    args.append(self.expand(argument.node))
            return SyntaxApply(
                op=node.op, args=tuple(args), line=node.token.line, col=node.token.col
            )
        assert isinstance(node, ParseUse)
        production = production_of(node, self.table)
        holes = [item for item in production.elements if item.role != "token"]
        own = [fill for fill in node.fills if not isinstance(fill, FillToken)]
        fills = dict(zip((hole.text for hole in holes), own, strict=True))
        introduced = (definition_scope(production.notation), fresh_scope())
        expanded: dict[str, Syntax] = {}
        return self.instantiate(
            production.template, production, fills, expanded, introduced, node
        )

    def user_name(self, token: TokenName) -> SyntaxName:
        return SyntaxName(
            text=token.text, scopes=self.use, line=token.line, col=token.col
        )

    @staticmethod
    def leaf(literal: TokenLiteral) -> SyntaxLeaf:
        return SyntaxLeaf(
            text=literal.string,
            number=literal.number,
            is_text=literal.is_text,
            line=literal.line,
            col=literal.col,
        )

    def instantiate(
        self,
        template: TemplateNode,
        production: Production,
        fills: dict[str, ParseFill],
        expanded: dict[str, Syntax],
        introduced: tuple[int, int],
        use: ParseUse,
    ) -> Syntax:
        if isinstance(template, TemplateApply):
            return SyntaxApply(
                op=template.op,
                args=tuple(
                    self.instantiate(a, production, fills, expanded, introduced, use)
                    for a in template.args
                ),
                line=use.line,
                col=use.col,
            )
        if isinstance(template, TemplateAbstraction):
            names = tuple(
                self.binder_name(name, production, fills, introduced, use)
                for name in template.names
            )
            return SyntaxAbstraction(
                names=names,
                body=self.instantiate(
                    template.body, production, fills, expanded, introduced, use
                ),
            )
        if isinstance(template, TemplateVariable):
            return self.binder_name(template.name, production, fills, introduced, use)
        if isinstance(template, TemplateHole):
            fill = fills[template.name]
            if isinstance(fill, FillData):
                return self.leaf(fill.literal)
            assert isinstance(fill, FillOperand)
            found = expanded.get(template.name)
            if found is None:
                found = self.expand(fill.node)
                expanded[template.name] = found
            return found
        assert isinstance(template, TemplateLeaf)
        return SyntaxLeaf(
            text=template.text,
            number=template.number,
            is_text=template.is_text,
            line=use.line,
            col=use.col,
        )

    def binder_name(
        self,
        name: str,
        production: Production,
        fills: dict[str, ParseFill],
        introduced: tuple[int, int],
        use: ParseUse,
    ) -> SyntaxName:
        if name in production.binder_holes:
            fill = fills[name]
            assert isinstance(fill, FillBinder)
            return self.user_name(fill.name)
        return SyntaxName(
            text=name, scopes=tuple(sorted(introduced)), line=use.line, col=use.col
        )


# ---------------------------------------------------------------------------
# resolution


class _Resolver:
    """Resolve syntax with scopes to a nameless term."""

    def __init__(
        self,
        table: NotationTable,
        context: Sequence[TokenName],
        use_scope: int,
        *,
        file: str,
    ) -> None:
        self.table = table
        self.context = tuple(name.text for name in context)
        self.use_scope = use_scope
        self.file = file
        # The sort each name of the context is used at, found as they are
        # met, and whether every use has been.
        self.complete = False
        self.context_sorts: dict[str, str] = {}

    def outside(self, name: SyntaxName, info: SyntaxInfo, sort: str) -> int:
        """How many later names of the context are variables of a sort.

        Parameters
        ----------
        name : SyntaxName
            A name of the context, used at the sort.
        info : SyntaxInfo
            The signature.
        sort : str
            The sort.

        Returns
        -------
        int
            The name's index outside the quotation's own binders.

        Raises
        ------
        QiecDiagnosticError
            If the name is also used at another sort, or a later name is
            used nowhere in a syntax with several variable sorts, so that
            its sort is unknown.
        """
        known = self.context_sorts.setdefault(name.text, sort)
        if known != sort:
            raise fail(
                f"`{name.text}` is a variable of sort {known}, used where {sort} is "
                "expected",
                file=self.file,
                line=name.line,
                col=name.col,
            )
        sorts = variable_sorts(info)
        later = self.context[self.context.index(name.text) + 1 :]
        unknown = [other for other in later if other not in self.context_sorts]
        if unknown and len(sorts) > 1 and self.complete:
            raise fail(
                f"`{unknown[0]}` is named in the quotation's context and used "
                f"nowhere, and {split_module(info.name)[1]} has variables of "
                f"{', '.join(sorted(sorts))}, so the number of `{name.text}` "
                "depends on its sort; leave it out of the context",
                file=self.file,
                line=name.line,
                col=name.col,
            )
        return sum(self.context_sorts.get(other, sort) == sort for other in later)

    def resolve(
        self,
        syntax: Syntax,
        info: SyntaxInfo,
        sort: str,
        env: tuple[_Binding, ...],
        added: frozenset[int],
    ) -> CoreNode:
        if isinstance(syntax, SyntaxName):
            return self.reference(syntax, info, sort, env, added)
        if isinstance(syntax, SyntaxAntiquote):
            effective = frozenset(syntax.scopes) | added
            owner = info.signature.owner(sort)
            movable = variable_sorts(self.table.syntax(owner))
            hidden: dict[str, list[CoreShift]] = {}
            inside: Counter[str] = Counter()
            for binding in reversed(env):
                met = inside[binding.sort]
                inside[binding.sort] += 1
                if binding.scope_set <= effective or binding.sort not in movable:
                    continue
                steps = hidden.setdefault(binding.sort, [])
                if steps and steps[-1].cutoff + steps[-1].amount == met:
                    steps[-1] = steps[-1].with_(amount=steps[-1].amount + 1)
                else:
                    steps.append(CoreShift(sort=binding.sort, cutoff=met))
            return CoreAntiquote(
                antiquote=syntax.antiquote,
                syntax=owner,
                sort=sort,
                shifts=tuple(step for steps in hidden.values() for step in steps),
                depth=len(env),
            )
        if isinstance(syntax, SyntaxLeaf):
            raise fail(
                f"a literal stands where a term of sort {sort} is expected",
                file=self.file,
                line=syntax.line,
                col=syntax.col,
            )
        if isinstance(syntax, SyntaxAbstraction):
            raise fail(
                "an abstraction is an argument of a constructor that binds",
                file=self.file,
                line=syntax.names[0].line if syntax.names else 0,
                col=syntax.names[0].col if syntax.names else 0,
            )
        assert isinstance(syntax, SyntaxApply)
        constructor = info.signature.constructors.get(syntax.op)
        if constructor is None:
            raise fail(
                f"`{split_module(syntax.op)[1]}` is not a constructor of "
                f"{split_module(info.name)[1]}",
                file=self.file,
                line=syntax.line,
                col=syntax.col,
            )
        if constructor.codomain != sort:
            raise fail(
                f"`{split_module(syntax.op)[1]}` builds a {constructor.codomain}, "
                f"where {sort} is expected",
                file=self.file,
                line=syntax.line,
                col=syntax.col,
            )
        args: list[CoreNode] = []
        for position, argument in enumerate(syntax.args):
            argument_sort = constructor.domain[position]
            bound = constructor.bound_at(position)
            if bound:
                assert isinstance(argument, SyntaxAbstraction)
                scope = fresh_scope()
                inner = added | {scope}
                extended = env
                for name, variable in zip(argument.names, bound, strict=True):
                    extended = (
                        *extended,
                        _Binding(
                            name=name.text,
                            scopes=tuple(sorted(frozenset(name.scopes) | inner)),
                            syntax=info.name,
                            sort=variable.sort,
                        ),
                    )
                args.append(
                    CoreBinding(
                        names=tuple(name.text for name in argument.names),
                        sorts=tuple(variable.sort for variable in bound),
                        body=self.resolve(
                            argument.body, info, argument_sort, extended, inner
                        ),
                    )
                )
                continue
            if (
                isinstance(argument, SyntaxName)
                and info.signature.sorts[argument_sort].kind == "index"
            ):
                named = self.reference(argument, info, argument_sort, env, added)
                if not isinstance(named, CoreVariable):
                    raise fail(
                        f"`{argument.text}` is no variable of sort {argument_sort}",
                        file=self.file,
                        line=argument.line,
                        col=argument.col,
                    )
                args.append(CoreLeaf(number=named.index, is_text=False))
                continue
            if not info.is_object(argument_sort):
                if not isinstance(argument, SyntaxLeaf):
                    raise fail(
                        f"argument {position + 1} of `{split_module(syntax.op)[1]}` is "
                        f"data of sort {argument_sort}; write a literal",
                        file=self.file,
                        line=syntax.line,
                        col=syntax.col,
                    )
                args.append(self.leaf(argument, info, argument_sort))
                continue
            args.append(self.resolve(argument, info, argument_sort, env, added))
        return CoreApply(
            op=syntax.op,
            path=info.path(constructor),
            syntax=info.name,
            args=tuple(args),
        )

    def leaf(self, leaf: SyntaxLeaf, info: SyntaxInfo, sort: str) -> CoreLeaf:
        declared = info.signature.sorts[sort]
        value: str | int = leaf.text if leaf.is_text else leaf.number
        if not declared.admits(value):
            raise fail(
                f"{value!r} is not in the vocabulary of sort {sort}",
                file=self.file,
                line=leaf.line,
                col=leaf.col,
            )
        if declared.kind == "index" and leaf.is_text:
            raise fail(
                f"sort {sort} holds indices; write an integer",
                file=self.file,
                line=leaf.line,
                col=leaf.col,
            )
        return CoreLeaf(text=leaf.text, number=leaf.number, is_text=leaf.is_text)

    def reference(
        self,
        name: SyntaxName,
        info: SyntaxInfo,
        sort: str,
        env: tuple[_Binding, ...],
        added: frozenset[int],
    ) -> CoreNode:
        effective = frozenset(name.scopes) | added
        best: tuple[int, _Binding] | None = None
        tie = False
        for position, binding in enumerate(env):
            if binding.name != name.text or not binding.scope_set <= effective:
                continue
            if best is None or len(binding.scopes) > len(best[1].scopes):
                best = (position, binding)
                tie = False
            elif len(binding.scopes) == len(best[1].scopes):
                tie = True
        if best is not None:
            if tie:
                raise fail(
                    f"`{name.text}` refers to two binders at once",
                    file=self.file,
                    line=name.line,
                    col=name.col,
                )
            position, binding = best
            if binding.sort != sort:
                raise fail(
                    f"`{name.text}` is a variable of sort {binding.sort}, used where "
                    f"{sort} is expected",
                    file=self.file,
                    line=name.line,
                    col=name.col,
                )
            return CoreVariable(
                index=sum(inner.sort == sort for inner in env[position + 1 :]),
                syntax=info.signature.owner(sort),
                sort=sort,
            )
        if name.text in self.context and self.use_scope in effective:
            if sort not in variable_sorts(info):
                raise fail(
                    f"`{name.text}` stands where a {sort} is expected, but no "
                    f"constructor binds a variable of sort {sort}",
                    file=self.file,
                    line=name.line,
                    col=name.col,
                )
            return CoreVariable(
                index=sum(binding.sort == sort for binding in env)
                + self.outside(name, info, sort),
                syntax=info.signature.owner(sort),
                sort=sort,
            )
        named = [
            constructor
            for constructor in info.signature.constructors_t
            if written_member(constructor) == name.text and not constructor.arity
        ]
        for constructor in named:
            if constructor.codomain == sort:
                return CoreApply(
                    op=constructor.name,
                    path=info.path(constructor),
                    syntax=info.name,
                )
        if named:
            built = " or a ".join(constructor.codomain for constructor in named)
            raise fail(
                f"`{name.text}` builds a {built}, where {sort} is expected",
                file=self.file,
                line=name.line,
                col=name.col,
            )
        raise fail(
            f"`{name.text}` is not bound in the quotation; bind it, name it in the "
            f"quotation's context (`{name.text} ⊢ ...`), or splice a value with "
            f"`${name.text}`",
            file=self.file,
            line=name.line,
            col=name.col,
        )


def variable_sorts(info: SyntaxInfo) -> frozenset[str]:
    """The sorts of the variables a term of a signature can mention.

    Parameters
    ----------
    info : SyntaxInfo
        The signature.

    Returns
    -------
    frozenset[str]
        The sorts that have variables.
    """
    return frozenset(info.signature.variable_sorts)


def expand_reading(
    node: ParseNode,
    table: NotationTable,
    info: SyntaxInfo,
    sort: str,
    context: Sequence[TokenName],
    *,
    file: str,
) -> tuple[CoreNode, tuple[str, ...]]:
    """The nameless term a reading means.

    Parameters
    ----------
    node : ParseNode
        The reading.
    table : NotationTable
        The active notations.
    info : SyntaxInfo
        The signature of the quoted sort.
    sort : str
        The quoted sort.
    context : Sequence[TokenName]
        The quotation's context names, outermost first.
    file : str
        The file, for diagnostics.

    Returns
    -------
    tuple[CoreNode, tuple[str, ...]]
        The de Bruijn term, and the sort of each context name, empty for
        one the term does not use.

    Raises
    ------
    QiecDiagnosticError
        If a name is unbound, a variable has the wrong sort, or a literal
        or an abstraction stands where a term is expected.
    """
    use_scope = fresh_scope()
    syntax = _Expander(table, use_scope).expand(node)
    resolver = _Resolver(table, context, use_scope, file=file)
    found = resolver.resolve(syntax, info, sort, (), frozenset())
    if not resolver.context_sorts:
        return found, ("",) * len(context)
    # The number of a context name depends on the sorts of the names after
    # it, which the first reading has now found.
    resolver.complete = True
    return (
        resolver.resolve(syntax, info, sort, (), frozenset()),
        tuple(resolver.context_sorts.get(name.text, "") for name in context),
    )


def core_term(node: CoreNode) -> Term:
    """The host term of a nameless term that splices nothing.

    Parameters
    ----------
    node : CoreNode
        The term.

    Returns
    -------
    Term
        The structural term, ``BoundVar(S, i)`` for a variable of sort ``S``.

    Raises
    ------
    ValueError
        If the term splices an antiquotation, whose value is not known.
    """
    if isinstance(node, CoreVariable):
        return bound_var(node.sort, node.index)
    if isinstance(node, CoreApply):
        args: list[Term | str | int] = []
        for argument in node.args:
            if isinstance(argument, CoreBinding):
                args.append(core_term(argument.body))
            elif isinstance(argument, CoreLeaf):
                args.append(argument.text if argument.is_text else argument.number)
            else:
                args.append(core_term(argument))
        return Term(op=node.op, args=tuple(args))
    if isinstance(node, CoreAntiquote):
        raise ValueError("a term that splices an antiquotation has no host value")
    raise ValueError(f"{node.kind} is not a term")


__all__ = [
    "CoreAntiquote",
    "CoreApply",
    "CoreBinding",
    "CoreLeaf",
    "CoreNode",
    "CoreShift",
    "CoreVariable",
    "Syntax",
    "SyntaxAbstraction",
    "SyntaxAntiquote",
    "SyntaxApply",
    "SyntaxLeaf",
    "SyntaxName",
    "core_term",
    "definition_scope",
    "expand_reading",
    "fresh_scope",
    "variable_sorts",
]
