"""Enforestation: reading a quotation's tokens against the active precedence DAG.

The reader follows Danielsson and Norell's grammar for mixfix operators
over a precedence graph. A level's expressions are its operators applied
to operands of strictly tighter levels, except that a prefix or
right-associative operator's last operand may again be of its own level
(a right chain) and a postfix or left-associative operator's first
operand may be (a left chain). The holes between an operator's tokens
take any expression. Closed productions, names, antiquotations,
constructor applications ``Op(a, x. b)``, and parenthesized groups are
atoms, usable anywhere.

The reader is a memoized top-down parser that keeps every reading (up to
two per span, which is all ambiguity detection needs), so it reports an
ambiguous quotation instead of choosing. When no reading exists, it reads
again treating every pair of unrelated levels as nestable; a reading
found then shows which two productions lack a precedence relation, and
the refusal names both and the notations and modules that declare them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import didactic.api as dx

from quivers.dsl.notation.table import (
    NotationTable,
    Production,
    ShapeItem,
    SyntaxInfo,
    fail,
)
from quivers.dsl.notation.tokens import (
    ReadToken,
    TokenAntiquote,
    TokenGroup,
    TokenLiteral,
    TokenName,
    TokenWord,
)
from quivers.qiec.names import split_module

type SortKey = tuple[str, str] | None
"""A signature and one of its sorts, or ``None`` when not yet known."""

type ReadingKey = tuple[str | int | ReadingKey, ...]
"""A structural key of a reading."""

type MemoKey = tuple[str | int | tuple[str, str] | None, ...]
"""A memo key of the reader: the rule, its level or position, and a sort."""


class ParseNode(dx.TaggedUnion, discriminator="kind"):
    """A reading of (part of) a quotation."""


class ParseFill(dx.TaggedUnion, discriminator="kind"):
    """What fills one hole of a production."""


class FillOperand(ParseFill):
    """An operand hole's reading.

    Parameters
    ----------
    node : ParseNode
        The operand.
    """

    node: ParseNode
    kind: Literal["fill_operand"] = "fill_operand"


class FillBinder(ParseFill):
    """A binder hole's name.

    Parameters
    ----------
    name : TokenName
        The name the quotation binds there.
    """

    name: TokenName
    kind: Literal["fill_binder"] = "fill_binder"


class FillData(ParseFill):
    """A data hole's literal.

    Parameters
    ----------
    literal : TokenLiteral
        The literal.
    """

    literal: TokenLiteral
    kind: Literal["fill_data"] = "fill_data"


class FillToken(ParseFill):
    """A token a production's shape matched, kept for tooling.

    Parameters
    ----------
    token : TokenWord
        The token.
    """

    token: TokenWord
    kind: Literal["fill_token"] = "fill_token"


class ParseUse(ParseNode):
    """A production applied to its holes' fills.

    Parameters
    ----------
    production : str
        The production's qualified name.
    fills : tuple[ParseFill, ...]
        One fill per hole and one `FillToken` per token, in shape order.
    line, col : int
        Where the use starts.
    """

    production: str
    fills: tuple[ParseFill, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["parse_use"] = "parse_use"


class ParseName(ParseNode):
    """A name: a variable or a nullary constructor.

    Parameters
    ----------
    token : TokenName
        The name.
    """

    token: TokenName
    kind: Literal["parse_name"] = "parse_name"


class ParseAntiquote(ParseNode):
    """An antiquotation.

    Parameters
    ----------
    token : TokenAntiquote
        The antiquotation.
    """

    token: TokenAntiquote
    kind: Literal["parse_antiquote"] = "parse_antiquote"


class ParseArgument(dx.TaggedUnion, discriminator="kind"):
    """One argument of a constructor application."""


class ArgumentTerm(ParseArgument):
    """An argument that binds nothing.

    Parameters
    ----------
    node : ParseNode
        The argument.
    """

    node: ParseNode
    kind: Literal["argument_term"] = "argument_term"


class ArgumentAbstraction(ParseArgument):
    """``x y. body``: an argument that binds variables.

    Parameters
    ----------
    names : tuple[TokenName, ...]
        The bound names.
    body : ParseNode
        The body.
    """

    names: tuple[TokenName, ...]
    body: ParseNode
    kind: Literal["argument_abstraction"] = "argument_abstraction"


class ArgumentLiteral(ParseArgument):
    """A data argument.

    Parameters
    ----------
    literal : TokenLiteral
        The literal.
    """

    literal: TokenLiteral
    kind: Literal["argument_literal"] = "argument_literal"


class ParseConstructor(ParseNode):
    """A constructor application ``Op(...)`` written in a quotation.

    Parameters
    ----------
    op : str
        The constructor's flat name.
    args : tuple[ParseArgument, ...]
        Its arguments.
    token : TokenName
        The constructor's name as written.
    """

    op: str
    args: tuple[ParseArgument, ...] = ()
    token: TokenName
    kind: Literal["parse_constructor"] = "parse_constructor"


class Reading(dx.Model):
    """A complete reading of a quotation.

    Parameters
    ----------
    node : ParseNode
        The reading.
    sort : str
        The sort it builds, or empty when only its context decides (a name
        or an antiquotation).
    syntax : str
        The signature of that sort, or empty.
    """

    node: ParseNode
    sort: str = ""
    syntax: str = ""


type _Item = tuple[int, ParseNode, SortKey]
"""A partial reading: where it ends, the reading, and its sort."""


def _compatible(found: SortKey, required: SortKey) -> bool:
    return required is None or found is None or found == required


def node_key(node: ParseNode) -> ReadingKey:
    """A structural key of a reading, for telling readings apart.

    Parameters
    ----------
    node : ParseNode
        The reading.

    Returns
    -------
    ReadingKey
        Equal for equal readings.
    """
    if isinstance(node, ParseUse):
        return (
            "use",
            node.production,
            tuple(_fill_key(fill) for fill in node.fills),
        )
    if isinstance(node, ParseName):
        return ("name", node.token.text, node.token.start)
    if isinstance(node, ParseAntiquote):
        return ("anti", node.token.start)
    assert isinstance(node, ParseConstructor)
    return ("ctor", node.op, tuple(_argument_key(a) for a in node.args))


def _fill_key(fill: ParseFill) -> ReadingKey:
    if isinstance(fill, FillOperand):
        return node_key(fill.node)
    if isinstance(fill, FillBinder):
        return ("binder", fill.name.text, fill.name.start)
    if isinstance(fill, FillToken):
        return ("token", fill.token.start)
    assert isinstance(fill, FillData)
    return ("data", fill.literal.start)


def _argument_key(argument: ParseArgument) -> ReadingKey:
    if isinstance(argument, ArgumentTerm):
        return node_key(argument.node)
    if isinstance(argument, ArgumentAbstraction):
        return ("abs", tuple(n.start for n in argument.names), node_key(argument.body))
    assert isinstance(argument, ArgumentLiteral)
    return ("lit", argument.literal.start)


def _keep(items: list[_Item]) -> list[_Item]:
    """Distinct readings, at most two per end position and sort.

    Parameters
    ----------
    items : list[_Item]
        Partial readings.

    Returns
    -------
    list[_Item]
        Without duplicates, two per span at most.
    """
    seen: set[tuple[int, SortKey, ReadingKey]] = set()
    counts: dict[tuple[int, SortKey], int] = {}
    kept: list[_Item] = []
    for end, node, sort in items:
        key = (end, sort, node_key(node))
        if key in seen:
            continue
        span = (end, sort)
        if counts.get(span, 0) >= 2:
            continue
        seen.add(key)
        counts[span] = counts.get(span, 0) + 1
        kept.append((end, node, sort))
    return kept


class _Reader:
    """Readings of one token sequence (a quotation or a parenthesized group)."""

    def __init__(
        self,
        tokens: Sequence[ReadToken],
        context: _Context,
    ) -> None:
        self.tokens = tuple(tokens)
        self.context = context
        self.memo: dict[MemoKey, list[_Item]] = {}
        self.furthest = 0

    # -- helpers ---------------------------------------------------------

    def token(self, position: int) -> ReadToken | None:
        if position < len(self.tokens):
            return self.tokens[position]
        return None

    def reach(self, position: int) -> None:
        self.furthest = max(self.furthest, position)

    def word(self, position: int, text: str) -> bool:
        found = self.token(position)
        if isinstance(found, TokenWord) and found.text == text:
            return True
        self.reach(position)
        return False

    # -- expressions -----------------------------------------------------

    def expression(self, position: int, sort: SortKey) -> list[_Item]:
        key = ("expr", position, sort)
        cached = self.memo.get(key)
        if cached is not None:
            return cached
        self.memo[key] = []
        found = list(self.atom(position, sort))
        for level in range(len(self.context.table.levels)):
            found.extend(self.level(level, position, sort))
        result = _keep(found)
        self.memo[key] = result
        return result

    def tighter(self, level: int, position: int, sort: SortKey) -> list[_Item]:
        key = ("up", level, position, sort)
        cached = self.memo.get(key)
        if cached is not None:
            return cached
        self.memo[key] = []
        found = list(self.atom(position, sort))
        for other in self.context.operand_levels(level):
            found.extend(self.level(other, position, sort))
        result = _keep(found)
        self.memo[key] = result
        return result

    def level(self, level: int, position: int, sort: SortKey) -> list[_Item]:
        key = ("level", level, position, sort)
        cached = self.memo.get(key)
        if cached is not None:
            return cached
        self.memo[key] = []
        found = [
            *self.right_chain(level, position, sort),
            *self.left_chain(level, position, sort),
            *self.non_associative(level, position, sort),
        ]
        result = _keep(found)
        self.memo[key] = result
        return result

    def right_chain(self, level: int, position: int, sort: SortKey) -> list[_Item]:
        key = ("right", level, position, sort)
        cached = self.memo.get(key)
        if cached is not None:
            return cached
        self.memo[key] = []
        found: list[_Item] = []
        for production in self.context.at_level(level):
            if not _compatible(self.context.sort_of(production), sort):
                continue
            fixity = production.fixity
            if fixity == "prefix" or (
                fixity == "infix" and production.assoc == "right"
            ):
                elements = production.elements
                last = elements[-1]
                last_sort = self.context.operand_sort(production, last.text)
                if fixity == "infix":
                    first = elements[0]
                    starts = [
                        (end, (FillOperand(node=node),))
                        for end, node, _ in self.tighter(
                            level,
                            position,
                            self.context.operand_sort(production, first.text),
                        )
                    ]
                    inner = elements[1:-1]
                else:
                    starts = [(position, ())]
                    inner = elements[:-1]
                for start, leading in starts:
                    for middle, fills in self.body(inner, start, production):
                        operands = [
                            *self.tighter(level, middle, last_sort),
                            *self.right_chain(level, middle, last_sort),
                        ]
                        for end, node, _ in operands:
                            found.append(
                                (
                                    end,
                                    self.use(
                                        production,
                                        (*leading, *fills, FillOperand(node=node)),
                                        position,
                                    ),
                                    self.context.sort_of(production),
                                )
                            )
        result = _keep(found)
        self.memo[key] = result
        return result

    def left_chain(self, level: int, position: int, sort: SortKey) -> list[_Item]:
        key = ("left", level, position, sort)
        cached = self.memo.get(key)
        if cached is not None:
            return cached
        self.memo[key] = []
        productions = [
            p
            for p in self.context.at_level(level)
            if p.fixity == "postfix" or (p.fixity == "infix" and p.assoc == "left")
        ]
        found: list[_Item] = []
        if productions:
            frontier = self.tighter(level, position, None)
            while frontier:
                extended: list[_Item] = []
                for start, node, node_sort in frontier:
                    for production in productions:
                        elements = production.elements
                        first_sort = self.context.operand_sort(
                            production, elements[0].text
                        )
                        if not _compatible(node_sort, first_sort):
                            continue
                        inner = (
                            elements[1:]
                            if production.fixity == "postfix"
                            else elements[1:-1]
                        )
                        for middle, fills in self.body(inner, start, production):
                            if production.fixity == "postfix":
                                extended.append(
                                    (
                                        middle,
                                        self.use(
                                            production,
                                            (FillOperand(node=node), *fills),
                                            position,
                                        ),
                                        self.context.sort_of(production),
                                    )
                                )
                                continue
                            last_sort = self.context.operand_sort(
                                production, elements[-1].text
                            )
                            for end, right, _ in self.tighter(level, middle, last_sort):
                                extended.append(
                                    (
                                        end,
                                        self.use(
                                            production,
                                            (
                                                FillOperand(node=node),
                                                *fills,
                                                FillOperand(node=right),
                                            ),
                                            position,
                                        ),
                                        self.context.sort_of(production),
                                    )
                                )
                frontier = _keep(extended)
                found.extend(frontier)
        result = _keep([item for item in found if _compatible(item[2], sort)])
        self.memo[key] = result
        return result

    def non_associative(self, level: int, position: int, sort: SortKey) -> list[_Item]:
        found: list[_Item] = []
        for production in self.context.at_level(level):
            if production.fixity != "infix" or production.assoc != "none":
                continue
            if not _compatible(self.context.sort_of(production), sort):
                continue
            elements = production.elements
            first_sort = self.context.operand_sort(production, elements[0].text)
            last_sort = self.context.operand_sort(production, elements[-1].text)
            for start, left, _ in self.tighter(level, position, first_sort):
                for middle, fills in self.body(elements[1:-1], start, production):
                    for end, right, _ in self.tighter(level, middle, last_sort):
                        found.append(
                            (
                                end,
                                self.use(
                                    production,
                                    (
                                        FillOperand(node=left),
                                        *fills,
                                        FillOperand(node=right),
                                    ),
                                    position,
                                ),
                                self.context.sort_of(production),
                            )
                        )
        return found

    def use(
        self, production: Production, fills: tuple[ParseFill, ...], position: int
    ) -> ParseUse:
        token = self.token(position)
        line = getattr(token, "line", 0)
        col = getattr(token, "col", 0)
        return ParseUse(
            production=production.qualified, fills=fills, line=line, col=col
        )

    def body(
        self, elements: Sequence[ShapeItem], position: int, production: Production
    ) -> list[tuple[int, tuple[ParseFill, ...]]]:
        """Read a production's tokens and inner holes from a position.

        Parameters
        ----------
        elements : Sequence[ShapeItem]
            The shape items between the outer operands.
        position : int
            Where to start.
        production : Production
            The production.

        Returns
        -------
        list[tuple[int, tuple[ParseFill, ...]]]
            Each way to read them: where it ends and the inner fills.
        """
        partial: list[tuple[int, tuple[ParseFill, ...]]] = [(position, ())]
        for element in elements:
            role = element.role
            text = element.text
            following: list[tuple[int, tuple[ParseFill, ...]]] = []
            for at, fills in partial:
                if role == "token":
                    found = self.token(at)
                    if isinstance(found, TokenWord) and found.text == text:
                        following.append((at + 1, (*fills, FillToken(token=found))))
                    else:
                        self.reach(at)
                    continue
                if role == "binder":
                    found = self.token(at)
                    if isinstance(found, TokenName):
                        following.append((at + 1, (*fills, FillBinder(name=found))))
                    else:
                        self.reach(at)
                    continue
                if role == "data":
                    found = self.token(at)
                    if isinstance(found, TokenLiteral):
                        following.append((at + 1, (*fills, FillData(literal=found))))
                    else:
                        self.reach(at)
                    continue
                hole_sort = self.context.operand_sort(production, text)
                for end, node, _ in self.expression(at, hole_sort):
                    following.append((end, (*fills, FillOperand(node=node))))
            partial = following
            if not partial:
                break
        return partial

    # -- atoms -----------------------------------------------------------

    def atom(self, position: int, sort: SortKey) -> list[_Item]:
        key = ("atom", position, sort)
        cached = self.memo.get(key)
        if cached is not None:
            return cached
        self.memo[key] = []
        found: list[_Item] = []
        token = self.token(position)
        if token is None:
            self.reach(position)
        elif isinstance(token, TokenName):
            following = self.token(position + 1)
            constructor = self.context.constructor(token)
            if (
                constructor is not None
                and isinstance(following, TokenGroup)
                and following.start == token.end
            ):
                info, codomain = constructor
                if _compatible((info.name, codomain), sort):
                    for args in self.constructor_arguments(info, token, following):
                        found.append(
                            (
                                position + 2,
                                ParseConstructor(
                                    op=self.context.flat_constructor(token),
                                    args=args,
                                    token=token,
                                ),
                                (info.name, codomain),
                            )
                        )
            else:
                found.append((position + 1, ParseName(token=token), None))
        elif isinstance(token, TokenAntiquote):
            found.append((position + 1, ParseAntiquote(token=token), None))
        elif isinstance(token, TokenGroup):
            inner = _Reader(token.items, self.context)
            for end, node, node_sort in inner.expression(0, sort):
                if end == len(token.items):
                    found.append((position + 1, node, node_sort))
            if not found:
                self.furthest = max(self.furthest, position)
                self.context.note_inner(inner)
        for production in self.context.closed():
            if not _compatible(self.context.sort_of(production), sort):
                continue
            for end, fills in self.body(production.elements, position, production):
                found.append(
                    (
                        end,
                        self.use(production, fills, position),
                        self.context.sort_of(production),
                    )
                )
        if not found:
            self.reach(position)
        result = _keep(found)
        self.memo[key] = result
        return result

    def constructor_arguments(
        self, info: SyntaxInfo, head: TokenName, group: TokenGroup
    ) -> list[tuple[ParseArgument, ...]]:
        """Read the arguments of ``Op(...)``.

        Parameters
        ----------
        info : SyntaxInfo
            The constructor's signature.
        head : TokenName
            The constructor as written.
        group : TokenGroup
            The parenthesized arguments.

        Returns
        -------
        list[tuple[ParseArgument, ...]]
            Each reading of the arguments.
        """
        constructor = info.signature.constructors[self.context.flat_constructor(head)]
        inner = _Reader(group.items, self.context)
        partial: list[tuple[int, tuple[ParseArgument, ...]]] = [(0, ())]
        for position in range(constructor.arity):
            following: list[tuple[int, tuple[ParseArgument, ...]]] = []
            argument_sort = constructor.domain[position]
            bound = constructor.bound_at(position)
            for at, args in partial:
                start = at
                if position:
                    if not inner.word(at, ","):
                        continue
                    start = at + 1
                if not info.is_object(argument_sort):
                    literal = inner.token(start)
                    if (
                        isinstance(literal, TokenName)
                        and info.signature.sorts[argument_sort].kind == "index"
                    ):
                        named = ArgumentTerm(node=ParseName(token=literal))
                        following.append((start + 1, (*args, named)))
                        continue
                    if isinstance(literal, TokenLiteral):
                        following.append(
                            (start + 1, (*args, ArgumentLiteral(literal=literal)))
                        )
                    else:
                        inner.reach(start)
                    continue
                if bound:
                    names: list[TokenName] = []
                    cursor = start
                    for _ in bound:
                        name = inner.token(cursor)
                        if not isinstance(name, TokenName):
                            break
                        names.append(name)
                        cursor += 1
                    if len(names) != len(bound) or not inner.word(cursor, "."):
                        inner.reach(cursor)
                        continue
                    for end, body, _ in inner.expression(
                        cursor + 1, (info.name, argument_sort)
                    ):
                        following.append(
                            (
                                end,
                                (
                                    *args,
                                    ArgumentAbstraction(names=tuple(names), body=body),
                                ),
                            )
                        )
                    continue
                for end, node, _ in inner.expression(start, (info.name, argument_sort)):
                    following.append((end, (*args, ArgumentTerm(node=node))))
            partial = following
        complete = [args for end, args in partial if end == len(group.items)]
        if not complete:
            self.context.note_inner(inner)
        return complete


class _Context:
    """The active table as the reader consults it, strict or relaxed."""

    def __init__(self, table: NotationTable, *, relaxed: bool) -> None:
        self.table = table
        self.relaxed = relaxed
        self.by_level: dict[int, list[Production]] = {}
        self.closed_productions: list[Production] = []
        for production in table.productions:
            if production.fixity == "closed":
                self.closed_productions.append(production)
                continue
            self.by_level.setdefault(table.level(production), []).append(production)
        self.inner_failure: _Reader | None = None
        self.local_constructors: dict[str, list[tuple[str, SyntaxInfo, str]]] = {}
        for info in table.syntaxes:
            for constructor in info.signature.constructors_t:
                _, local = split_module(constructor.name)
                self.local_constructors.setdefault(local, []).append(
                    (constructor.name, info, constructor.codomain)
                )

    def note_inner(self, reader: _Reader) -> None:
        current = self.inner_failure
        if current is None or reader.furthest >= current.furthest:
            self.inner_failure = reader

    def at_level(self, level: int) -> list[Production]:
        return self.by_level.get(level, [])

    def closed(self) -> list[Production]:
        return self.closed_productions

    def operand_levels(self, level: int) -> list[int]:
        tighter = self.table.tighter_sets[level]
        if not self.relaxed:
            return sorted(tighter)
        return [
            other
            for other in range(len(self.table.levels))
            if other in tighter or self.table.unrelated(level, other)
        ]

    def sort_of(self, production: Production) -> SortKey:
        return (production.syntax, production.sort)

    def operand_sort(self, production: Production, hole: str) -> SortKey:
        return (production.syntax, production.hole(hole).sort)

    def constructor(self, token: TokenName) -> tuple[SyntaxInfo, str] | None:
        found = self.local_constructors.get(token.text, [])
        if not found:
            return None
        _, info, codomain = found[0]
        return info, codomain

    def flat_constructor(self, token: TokenName) -> str:
        return self.local_constructors[token.text][0][0]


def _uses(node: ParseNode) -> list[tuple[ParseUse, int, ParseNode]]:
    """Every operand of every production use, with its hole index.

    Parameters
    ----------
    node : ParseNode
        A reading.

    Returns
    -------
    list[tuple[ParseUse, int, ParseNode]]
        Each use, the index of one of its fills, and that fill's reading.
    """
    found: list[tuple[ParseUse, int, ParseNode]] = []
    pending: list[ParseNode] = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, ParseUse):
            for index, fill in enumerate(current.fills):
                if isinstance(fill, FillOperand):
                    found.append((current, index, fill.node))
                    pending.append(fill.node)
        elif isinstance(current, ParseConstructor):
            for argument in current.args:
                if isinstance(argument, ArgumentTerm):
                    pending.append(argument.node)
                elif isinstance(argument, ArgumentAbstraction):
                    pending.append(argument.body)
    return found


def _first_difference(left: ParseNode, right: ParseNode) -> tuple[ParseNode, ParseNode]:
    """The outermost subreadings where two readings differ.

    Parameters
    ----------
    left, right : ParseNode
        Two readings of one span.

    Returns
    -------
    tuple[ParseNode, ParseNode]
        Corresponding subreadings that differ at their top.
    """
    if (
        isinstance(left, ParseUse)
        and isinstance(right, ParseUse)
        and left.production == right.production
        and len(left.fills) == len(right.fills)
    ):
        for a, b in zip(left.fills, right.fills, strict=True):
            if isinstance(a, FillOperand) and isinstance(b, FillOperand):
                if node_key(a.node) != node_key(b.node):
                    return _first_difference(a.node, b.node)
    return left, right


def _head(node: ParseNode, table: NotationTable) -> str:
    """The production (or form) at the top of a reading, for messages.

    Parameters
    ----------
    node : ParseNode
        A reading.
    table : NotationTable
        The active notations.

    Returns
    -------
    str
        A description naming the production, its notation, and its module.
    """
    if isinstance(node, ParseUse):
        return _production(node.production, table).label
    if isinstance(node, ParseConstructor):
        return f"the constructor application `{node.token.text}(...)`"
    return "a name"


def _production(qualified: str, table: NotationTable) -> Production:
    for production in table.productions:
        if production.qualified == qualified:
            return production
    raise KeyError(qualified)


def production_of(use: ParseUse, table: NotationTable) -> Production:
    """The production a use applies.

    Parameters
    ----------
    use : ParseUse
        The use.
    table : NotationTable
        The active notations.

    Returns
    -------
    Production
        Its production.
    """
    return _production(use.production, table)


def _describe(token: ReadToken | None) -> str:
    if token is None:
        return "end of the quotation"
    if isinstance(token, TokenGroup):
        return "`(`"
    if isinstance(token, TokenAntiquote):
        return "an antiquotation"
    return f"`{getattr(token, 'text', '')}`"


def enforest(
    tokens: Sequence[ReadToken],
    table: NotationTable,
    sort: SortKey,
    *,
    file: str,
    line: int,
    col: int,
) -> Reading:
    """Read a quotation's tokens into exactly one reading.

    Parameters
    ----------
    tokens : Sequence[ReadToken]
        The quotation's tokens.
    table : NotationTable
        The active notations.
    sort : SortKey
        The sort the quotation must build, or ``None`` to accept any.
    file : str
        The file, for diagnostics.
    line, col : int
        The quotation's location.

    Returns
    -------
    Reading
        The reading and its sort.

    Raises
    ------
    QiecDiagnosticError
        If the quotation is empty, has no reading, has a reading only when
        two unrelated productions nest (naming both, their notations, and
        their modules), or has two readings (naming the productions where
        they differ).
    """
    if not tokens:
        raise fail("an empty quotation quotes nothing", file=file, line=line, col=col)
    strict = _Context(table, relaxed=False)
    reader = _Reader(tokens, strict)
    partial = reader.expression(0, sort)
    readings = [
        (node, found_sort) for end, node, found_sort in partial if end == len(tokens)
    ]
    for end, _, _ in partial:
        reader.reach(end)
    if len(readings) > 1:
        first, second = _first_difference(readings[0][0], readings[1][0])
        at = first if isinstance(first, ParseUse) else second
        where_line = getattr(at, "line", line) or line
        where_col = getattr(at, "col", col) if getattr(at, "line", 0) else col
        raise fail(
            f"the quotation reads two ways: as {_head(first, table)} and as "
            f"{_head(second, table)}; parenthesize, or relate the productions",
            file=file,
            line=where_line,
            col=where_col,
        )
    if readings:
        node, found_sort = readings[0]
        syntax, sort_name = found_sort if found_sort is not None else ("", "")
        return Reading(node=node, sort=sort_name, syntax=syntax)
    relaxed = _Reader(tokens, _Context(table, relaxed=True))
    loose = [node for end, node, _ in relaxed.expression(0, sort) if end == len(tokens)]
    for candidate in loose:
        for use, _, operand in _uses(candidate):
            if not isinstance(operand, ParseUse):
                continue
            outer = production_of(use, table)
            inner = production_of(operand, table)
            if outer.fixity == "closed" or inner.fixity == "closed":
                continue
            if table.unrelated(table.level(outer), table.level(inner)):
                raise fail(
                    f"{outer.label} and {inner.label} have no precedence relation, "
                    "so the quotation does not say which applies first; "
                    "parenthesize, or relate them with `>` in a notation",
                    file=file,
                    line=use.line or line,
                    col=use.col if use.line else col,
                )
    failing = reader
    inner_failure = strict.inner_failure
    if inner_failure is not None and reader.furthest < len(tokens):
        stop = reader.token(reader.furthest)
        if isinstance(stop, TokenGroup):
            failing = inner_failure
    stop = failing.token(failing.furthest)
    stop_line = getattr(stop, "line", 0) or line
    stop_col = getattr(stop, "col", 0) if getattr(stop, "line", 0) else col
    raise fail(
        f"the quotation does not read in the active notations at {_describe(stop)}",
        file=file,
        line=stop_line,
        col=stop_col,
    )


__all__ = [
    "ArgumentAbstraction",
    "ArgumentLiteral",
    "ArgumentTerm",
    "FillBinder",
    "FillData",
    "FillOperand",
    "FillToken",
    "ParseAntiquote",
    "ParseArgument",
    "ParseConstructor",
    "ParseFill",
    "ParseName",
    "ParseNode",
    "ParseUse",
    "Reading",
    "SortKey",
    "enforest",
    "node_key",
    "production_of",
]
