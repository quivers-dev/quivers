"""Notation declarations read against their binding signature, and the precedence DAG.

A `notation` declaration names its productions' shapes and templates. This
module reads each production against the signature its notation is for:
which holes are operands, which bind a variable (a hole named by an
abstraction of the template), and which hold a data literal; each hole's
sort; and the sort the production builds. A set of active notations then
forms one `NotationTable`, whose precedence levels are the classes of the
``=`` relation and whose order is the transitive closure of ``>``, a
directed acyclic graph rather than a ladder of integer levels (Danielsson
and Norell's mixfix operators).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import cached_property
from typing import Literal

import didactic.api as dx

from quivers.dsl.ast_nodes.notation import (
    NotationDecl,
    NotationPatternItem,
    NotationProduction,
)
from quivers.dsl.ast_nodes._shared import OptionEntry
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.names import member_name, split_module
from quivers.structural.patterns import PatternSyntax
from quivers.structural.families import family_name
from quivers.structural.signature import Constructor, Signature

NOTATION_CODE = "qiec-notation"
"""The diagnostic code of every notation and quotation refusal."""

CONTEXT_TURNSTILE = "⊢"
"""The token that ends a quotation's context, as in ``[| x, y ⊢ x y |]``."""

_SYMBOL_EXCLUDED = frozenset('()[]{}"$#')
"""Characters a symbol token cannot contain: brackets, quotes, and the
characters that open antiquotations and comments."""

_BRACKETS = frozenset({"[", "]", "{", "}"})
"""The bracket tokens a production may use; parentheses group."""


def fail(
    message: str, *, file: str, line: int = 0, col: int = 0
) -> QiecDiagnosticError:
    """A located notation diagnostic.

    Parameters
    ----------
    message : str
        What was refused.
    file : str
        The file.
    line : int
        The 1-based line.
    col : int
        The 0-based column.

    Returns
    -------
    QiecDiagnosticError
        The diagnostic, with code ``qiec-notation``.
    """
    return QiecDiagnosticError(
        message, code=NOTATION_CODE, file=file, line=line, column=col
    )


def is_word(text: str) -> bool:
    """Whether a token is spelled like a name.

    Parameters
    ----------
    text : str
        The token.

    Returns
    -------
    bool
        True for ``[A-Za-z_][A-Za-z0-9_]*``.
    """
    return (
        bool(text)
        and (text[0].isascii() and (text[0].isalpha() or text[0] == "_"))
        and all(c.isascii() and (c.isalnum() or c == "_") for c in text)
    )


def is_symbol(text: str) -> bool:
    """Whether a token is a run of symbol characters.

    Parameters
    ----------
    text : str
        The token.

    Returns
    -------
    bool
        True when no character is a space, an ASCII letter or digit, an
        underscore, a bracket, a quote, ``$``, or ``#``.
    """
    return bool(text) and all(
        not c.isspace()
        and not (c.isascii() and (c.isalnum() or c == "_"))
        and c not in _SYMBOL_EXCLUDED
        for c in text
    )


def notation_module(flat: str) -> str:
    """The module a flat notation name was declared in, for messages.

    Parameters
    ----------
    flat : str
        The notation's flat-program name.

    Returns
    -------
    str
        The module's dotted path, or ``the root module``.
    """
    module, _ = split_module(flat)
    return "the root module" if module is None else f"module {module}"


def describe_notation(flat: str) -> str:
    """A notation named with its module, for messages.

    Parameters
    ----------
    flat : str
        The notation's flat-program name.

    Returns
    -------
    str
        ``notation N of module m``.
    """
    _, local = split_module(flat)
    return f"notation {local} of {notation_module(flat)}"


# ---------------------------------------------------------------------------
# templates


class TemplateNode(dx.TaggedUnion, discriminator="kind"):
    """A production's template: a term of the signature over its holes."""


class TemplateApply(TemplateNode):
    """A constructor applied to arguments.

    Parameters
    ----------
    op : str
        The constructor's flat name.
    args : tuple[TemplateNode, ...]
        Its arguments; an argument that binds is a `TemplateAbstraction`.
    """

    op: str
    args: tuple[TemplateNode, ...] = ()
    kind: Literal["template_apply"] = "template_apply"


class TemplateAbstraction(TemplateNode):
    """``x y. body``: the argument of a binding position.

    Parameters
    ----------
    names : tuple[str, ...]
        The bound names: binder holes, or names the template binds itself.
    body : TemplateNode
        The body.
    """

    names: tuple[str, ...]
    body: TemplateNode
    kind: Literal["template_abstraction"] = "template_abstraction"


class TemplateHole(TemplateNode):
    """An operand or data hole.

    Parameters
    ----------
    name : str
        The hole.
    """

    name: str
    kind: Literal["template_hole"] = "template_hole"


class TemplateVariable(TemplateNode):
    """A reference to a variable a template abstraction binds.

    Parameters
    ----------
    name : str
        The variable's name in the template; when it is a binder hole, the
        variable is the one the user names there.
    """

    name: str
    kind: Literal["template_variable"] = "template_variable"


class TemplateLeaf(TemplateNode):
    """A data literal of the template.

    Parameters
    ----------
    text : str
        The literal's value, for a string.
    number : int
        The literal's value, for an integer.
    is_text : bool
        Whether the literal is a string.
    """

    text: str = ""
    number: int = 0
    is_text: bool = True
    kind: Literal["template_leaf"] = "template_leaf"


# ---------------------------------------------------------------------------
# productions


type ShapeRole = Literal["token", "space", "operand", "binder", "data"]
"""What one shape item is: a token, printing space, or a hole of some role."""


class ShapeItem(dx.Model):
    """One item of a production's shape.

    Parameters
    ----------
    role : ShapeRole
        A token, a run of printing space, an operand hole, a binder hole,
        or a data hole.
    text : str
        The token without its printing space, the space itself, or the
        hole's name.
    before : str
        Printing space written before a token.
    after : str
        Printing space written after a token.
    sort : str
        A hole's sort: the operand's object sort, the bound variable's
        sort, or the data sort.
    line, col : int
        Where the item is written.
    """

    role: ShapeRole
    text: str
    before: str = ""
    after: str = ""
    sort: str = ""
    line: int = 0
    col: int = 0


type Fixity = Literal["closed", "prefix", "postfix", "infix"]
"""Where a production's outer operand holes are: none, last, first, or both."""

type Associativity = Literal["left", "right", "none"]
"""How an infix production chains with itself and its level."""


class Production(dx.Model):
    """A production read against its signature.

    Parameters
    ----------
    notation : str
        The flat name of the notation that declares it.
    name : str
        Its name in the notation.
    syntax : str
        The flat name of the signature that declares the sort its template
        builds.
    items : tuple[ShapeItem, ...]
        Its shape.
    template : TemplateNode
        The term it stands for.
    sort : str
        The sort the template builds.
    assoc : Associativity
        Its associativity.
    order : int
        Its position among the active productions, which breaks ties when
        printing.
    line, col : int
        Where it is declared.
    file : str
        The file it is declared in.
    """

    notation: str
    name: str
    syntax: str
    items: tuple[ShapeItem, ...]
    template: TemplateNode
    sort: str
    assoc: Associativity = "none"
    order: int = 0
    line: int = 0
    col: int = 0
    file: str = ""

    @property
    def qualified(self) -> str:
        """The production's name qualified by its notation.

        Returns
        -------
        str
            ``notation.production``.
        """
        return member_name(self.notation, self.name)

    @property
    def label(self) -> str:
        """The production for messages: its name, notation, and module.

        Returns
        -------
        str
            ``production `app` of notation N of module m``.
        """
        return f"production `{self.name}` of {describe_notation(self.notation)}"

    @property
    def elements(self) -> tuple[ShapeItem, ...]:
        """The items that take part in reading: every item but printing space.

        Returns
        -------
        tuple[ShapeItem, ...]
            Tokens and holes, in order.
        """
        return tuple(item for item in self.items if item.role != "space")

    @property
    def fixity(self) -> Fixity:
        """Where the production's outer operand holes are.

        A binder or data hole reads one token, so it delimits like a
        token does.

        Returns
        -------
        Fixity
            ``closed``, ``prefix``, ``postfix``, or ``infix``.
        """
        elements = self.elements
        leading = elements[0].role == "operand"
        trailing = elements[-1].role == "operand" and len(elements) > 1
        if leading and trailing:
            return "infix"
        if leading:
            return "postfix"
        if trailing:
            return "prefix"
        return "closed"

    def hole(self, name: str) -> ShapeItem:
        """One hole of the shape.

        Parameters
        ----------
        name : str
            The hole's name.

        Returns
        -------
        ShapeItem
            The hole.

        Raises
        ------
        KeyError
            If the shape has no hole of that name.
        """
        for item in self.items:
            if item.role in ("operand", "binder", "data") and item.text == name:
                return item
        raise KeyError(name)

    @property
    def binder_holes(self) -> frozenset[str]:
        """The names of the binder holes.

        Returns
        -------
        frozenset[str]
            The holes an abstraction of the template binds.
        """
        return frozenset(item.text for item in self.items if item.role == "binder")

    @property
    def shape_key(self) -> tuple[str, ...]:
        """What two productions that read the same text share.

        Returns
        -------
        tuple[str, ...]
            The tokens and hole roles of the shape, with the result sort.
        """
        return (
            self.syntax,
            self.sort,
            *(
                f"t:{item.text}" if item.role == "token" else f"h:{item.role}"
                for item in self.elements
            ),
        )


def piece_edges(item: ShapeItem) -> tuple[bool, bool]:
    """Whether a printed shape item starts and ends like a name.

    Two printed pieces are separated by a space exactly when the first ends
    like a name and the second starts like one, so a name, a literal, or
    an operand never runs into its neighbour; a symbol token and declared
    printing space need none.

    Parameters
    ----------
    item : ShapeItem
        The item.

    Returns
    -------
    tuple[bool, bool]
        Whether its printing starts like a name, and whether it ends like
        one.
    """
    if item.role == "space":
        return False, False
    if item.role == "token":
        word = is_word(item.text)
        return word and not item.before, word and not item.after
    return True, True


def written_member(constructor: Constructor) -> str:
    """A constructor's name as source writes it where its sort is expected.

    Parameters
    ----------
    constructor : Constructor
        The constructor.

    Returns
    -------
    str
        The bare name, which a copy shares with what it copies.
    """
    return split_module(constructor.member)[1]


class SyntaxInfo(dx.Model):
    """A binding signature as notation reads it.

    Parameters
    ----------
    name : str
        The signature's flat name.
    signature : Signature
        The signature.
    """

    name: str
    signature: Signature

    def is_object(self, sort: str) -> bool:
        """Whether a sort is an object sort, whose terms notation writes.

        Parameters
        ----------
        sort : str
            The sort.

        Returns
        -------
        bool
            True for an ``object`` sort.
        """
        found = self.signature.sorts.get(sort)
        return found is not None and found.kind == "object"

    def key(self, sort: str) -> tuple[str, str]:
        """What identifies a sort across signatures.

        Parameters
        ----------
        sort : str
            The sort.

        Returns
        -------
        tuple[str, str]
            The signature that declares it, which an extension inherits it
            from, and its name.
        """
        return (self.signature.owner(sort), sort)

    def path(self, constructor: Constructor) -> str:
        """The flat name of a constructor as a member of its sort's family.

        Parameters
        ----------
        constructor : Constructor
            A constructor of the signature.

        Returns
        -------
        str
            ``Sig.S.C``, which names one constructor where a sort and the
            sort that extends it each have a ``C``.
        """
        return member_name(
            family_name(*self.key(constructor.codomain)), written_member(constructor)
        )

    @property
    def declared(self) -> tuple[Constructor, ...]:
        """The constructors into the sorts the signature declares.

        Returns
        -------
        tuple[Constructor, ...]
            Its constructors without those of the signatures it extends.
        """
        return tuple(
            constructor
            for constructor in self.signature.constructors_t
            if self.signature.owner(constructor.codomain) == self.name
        )


def _split_spacing(token: str) -> tuple[str, str, str]:
    """A quoted token's leading space, text, and trailing space.

    Parameters
    ----------
    token : str
        The token as written between quotes.

    Returns
    -------
    tuple[str, str, str]
        The leading space, the token, and the trailing space.
    """
    stripped = token.strip()
    if not stripped:
        return token, "", ""
    start = token.index(stripped)
    return token[:start], stripped, token[start + len(stripped) :]


def _check_token(text: str, item: NotationPatternItem, file: str) -> None:
    """Refuse a token no quotation could contain as one token.

    Parameters
    ----------
    text : str
        The token without its printing space.
    item : NotationPatternItem
        Where it is written.
    file : str
        The file.

    Raises
    ------
    QiecDiagnosticError
        If the token is not a name, a symbol run, or a bracket, or it is
        the context turnstile.
    """
    if text == CONTEXT_TURNSTILE:
        raise fail(
            f"`{CONTEXT_TURNSTILE}` ends a quotation's context and cannot be a "
            "notation token",
            file=file,
            line=item.line,
            col=item.col,
        )
    if text in ("(", ")"):
        raise fail(
            "parentheses group in a quotation and cannot be notation tokens",
            file=file,
            line=item.line,
            col=item.col,
        )
    if not (is_word(text) or is_symbol(text) or text in _BRACKETS):
        raise fail(
            f"token {text!r} is neither a name, a run of symbol characters, nor "
            "a bracket, so no quotation reads it as one token",
            file=file,
            line=item.line,
            col=item.col,
        )


def _associativity(options: tuple[OptionEntry, ...], file: str) -> Associativity:
    """The ``assoc`` option of a production.

    Parameters
    ----------
    options : tuple[OptionEntry, ...]
        The production's options.
    file : str
        The file.

    Returns
    -------
    Associativity
        ``left``, ``right``, or ``none`` (the default).

    Raises
    ------
    QiecDiagnosticError
        On an unknown option or associativity.
    """
    chosen: Associativity = "none"
    for entry in options:
        if entry.key != "assoc":
            raise fail(
                f"a production takes the option `assoc`, not `{entry.key}`",
                file=file,
                line=entry.line,
                col=entry.col,
            )
        value = getattr(entry.value, "value", None)
        if value == "left":
            chosen = "left"
        elif value == "right":
            chosen = "right"
        elif value == "none":
            chosen = "none"
        else:
            raise fail(
                "`assoc` is `left`, `right`, or `none`",
                file=file,
                line=entry.line,
                col=entry.col,
            )
    return chosen


class _TemplateReader:
    """Read one production's template against its signature."""

    def __init__(
        self,
        production: NotationProduction,
        syntax: SyntaxInfo,
        holes: Mapping[str, NotationPatternItem],
        file: str,
    ) -> None:
        self.production = production
        self.syntax = syntax
        self.holes = holes
        self.file = file
        self.sorts: dict[str, tuple[str, str]] = {}

    def fail(self, message: str, at: PatternSyntax) -> QiecDiagnosticError:
        line = at.line or self.production.line
        col = at.col if at.line else self.production.col
        return fail(
            f"production `{self.production.name}`: {message}",
            file=self.file,
            line=line,
            col=col,
        )

    def assign(self, hole: str, role: str, sort: str, at: PatternSyntax) -> None:
        previous = self.sorts.get(hole)
        if previous is not None and previous != (role, sort):
            raise self.fail(
                f"hole `{hole}` is used as {previous[0]} of sort {previous[1]} and "
                f"as {role} of sort {sort}",
                at,
            )
        self.sorts[hole] = (role, sort)

    def read(
        self, syntax: PatternSyntax, sort: str, scope: tuple[str, ...]
    ) -> TemplateNode:
        signature = self.syntax.signature
        if syntax.kind == "leaf":
            leaf = syntax.leaf
            if isinstance(leaf, str):
                return TemplateLeaf(text=leaf, is_text=True)
            if isinstance(leaf, int):
                return TemplateLeaf(number=leaf, is_text=False)
            raise self.fail("a template literal is a string or an integer", syntax)
        if syntax.kind == "name":
            name = syntax.name
            if name in scope:
                bound = self.sorts.get(name)
                if bound is not None and bound[0] == "binder" and bound[1] != sort:
                    raise self.fail(
                        f"`{name}` is a variable of sort {bound[1]}, used where "
                        f"{sort} is expected",
                        syntax,
                    )
                return TemplateVariable(name=name)
            if name in self.holes:
                if self.syntax.is_object(sort):
                    self.assign(name, "operand", sort, syntax)
                else:
                    self.assign(name, "data", sort, syntax)
                return TemplateHole(name=name)
            constructor = signature.constructors.get(name)
            if constructor is not None:
                if constructor.arity:
                    raise self.fail(
                        f"`{name}` takes {constructor.arity} arguments", syntax
                    )
                if constructor.codomain != sort:
                    raise self.fail(
                        f"`{name}` builds a {constructor.codomain}, where {sort} is "
                        "expected",
                        syntax,
                    )
                return TemplateApply(op=name)
            raise self.fail(
                f"`{name}` is neither a hole, a variable the template binds, nor a "
                f"nullary constructor of {self.syntax.name}",
                syntax,
            )
        if syntax.kind == "apply":
            constructor = signature.constructors.get(syntax.name)
            if constructor is None:
                raise self.fail(
                    f"`{syntax.name}` is not a constructor of {self.syntax.name}",
                    syntax,
                )
            if constructor.codomain != sort:
                raise self.fail(
                    f"`{syntax.name}` builds a {constructor.codomain}, where {sort} "
                    "is expected",
                    syntax,
                )
            if len(syntax.args) != constructor.arity:
                raise self.fail(
                    f"`{syntax.name}` takes {constructor.arity} arguments, the "
                    f"template gives {len(syntax.args)}",
                    syntax,
                )
            args: list[TemplateNode] = []
            for position, argument in enumerate(syntax.args):
                bound = constructor.bound_at(position)
                argument_sort = constructor.domain[position]
                if bound:
                    if argument.kind != "abstract" or len(argument.names) != len(bound):
                        raise self.fail(
                            f"argument {position + 1} of `{syntax.name}` binds "
                            f"{len(bound)} variable(s); write "
                            f"`{' '.join(v.name for v in bound)}. body`",
                            argument,
                        )
                    for name, variable in zip(argument.names, bound, strict=True):
                        if name in self.holes:
                            self.assign(name, "binder", variable.sort, argument)
                    (body,) = argument.args
                    args.append(
                        TemplateAbstraction(
                            names=argument.names,
                            body=self.read(body, argument_sort, scope + argument.names),
                        )
                    )
                    continue
                if argument.kind == "abstract":
                    raise self.fail(
                        f"argument {position + 1} of `{syntax.name}` binds nothing",
                        argument,
                    )
                args.append(self.read(argument, argument_sort, scope))
            return TemplateApply(op=syntax.name, args=tuple(args))
        if syntax.kind == "instance":
            raise self.fail(
                f"`{syntax.name}[...]`: a hole under an abstraction is in the "
                f"abstraction's scope already; write `{syntax.name}`",
                syntax,
            )
        raise self.fail(f"a {syntax.kind} form is not a term", syntax)


def read_production(
    notation: str,
    production: NotationProduction,
    syntax: SyntaxInfo,
    *,
    file: str,
    order: int = 0,
) -> Production:
    """Read one production against its signature.

    Parameters
    ----------
    notation : str
        The flat name of its notation.
    production : NotationProduction
        The production as written.
    syntax : SyntaxInfo
        The signature of its notation.
    file : str
        The file it is written in.
    order : int
        Its declaration order among the active productions.

    Returns
    -------
    Production
        The production, each hole with its role and sort.

    Raises
    ------
    QiecDiagnosticError
        If the shape has no token and is not juxtaposition, two operand
        holes are adjacent elsewhere, a token cannot be read, a hole is
        unused or appears twice in the shape, or the template is not a term
        of the signature.
    """
    holes: dict[str, NotationPatternItem] = {}
    for item in production.items:
        if item.hole is None:
            continue
        if item.hole in holes:
            raise fail(
                f"production `{production.name}` names hole `{item.hole}` twice",
                file=file,
                line=item.line,
                col=item.col,
            )
        holes[item.hole] = item
    reader = _TemplateReader(production, syntax, holes, file)
    template_syntax = production.template
    if template_syntax.kind != "apply" and not (
        template_syntax.kind == "name"
        and template_syntax.name in syntax.signature.constructors
    ):
        raise fail(
            f"production `{production.name}`: the template is a constructor "
            "application of the signature",
            file=file,
            line=production.line,
            col=production.col,
        )
    head = syntax.signature.constructors.get(template_syntax.name)
    if head is None:
        raise fail(
            f"production `{production.name}`: `{template_syntax.name}` is not a "
            f"constructor of {syntax.name}",
            file=file,
            line=template_syntax.line or production.line,
            col=template_syntax.col if template_syntax.line else production.col,
        )
    sort = head.codomain
    template = reader.read(template_syntax, sort, ())
    items: list[ShapeItem] = []
    for item in production.items:
        if item.token is not None:
            before, text, after = _split_spacing(item.token)
            if not text:
                items.append(
                    ShapeItem(
                        role="space", text=item.token, line=item.line, col=item.col
                    )
                )
                continue
            _check_token(text, item, file)
            items.append(
                ShapeItem(
                    role="token",
                    text=text,
                    before=before,
                    after=after,
                    line=item.line,
                    col=item.col,
                )
            )
            continue
        assert item.hole is not None
        assigned = reader.sorts.get(item.hole)
        if assigned is None:
            raise fail(
                f"production `{production.name}`: hole `{item.hole}` is not used "
                "by the template",
                file=file,
                line=item.line,
                col=item.col,
            )
        role, hole_sort = assigned
        items.append(
            ShapeItem(
                role="operand"
                if role == "operand"
                else ("binder" if role == "binder" else "data"),
                text=item.hole,
                sort=hole_sort,
                line=item.line,
                col=item.col,
            )
        )
    built = Production(
        notation=notation,
        name=production.name,
        syntax=syntax.signature.owner(sort),
        items=tuple(items),
        template=template,
        sort=sort,
        assoc=_associativity(production.options, file),
        order=order,
        line=production.line,
        col=production.col,
        file=file,
    )
    _check_shape(built)
    return built


def _check_shape(production: Production) -> None:
    """Refuse shapes no mixfix reader can take apart.

    Parameters
    ----------
    production : Production
        The production.

    Raises
    ------
    QiecDiagnosticError
        If the shape is one operand hole, has no token yet is not exactly
        two operand holes, puts two operand holes side by side otherwise,
        or gives an associativity to a production that is not infix.
    """
    elements = production.elements
    roles = [item.role for item in elements]

    def refuse(message: str) -> QiecDiagnosticError:
        return fail(
            f"production `{production.name}`: {message}",
            file=production.file,
            line=production.line,
            col=production.col,
        )

    if roles == ["operand"]:
        raise refuse("a shape of one operand hole is that hole; give it a token")
    if roles != ["operand", "operand"]:
        for left, right in zip(roles, roles[1:], strict=False):
            if left == "operand" and right == "operand":
                raise refuse(
                    "two operand holes are side by side only in a shape of exactly "
                    "two holes (juxtaposition)"
                )
    if production.assoc != "none" and production.fixity != "infix":
        raise refuse("only an infix production has an associativity")


# ---------------------------------------------------------------------------
# the active table


class Level(dx.Model):
    """One precedence level: productions that relate as one.

    Parameters
    ----------
    members : tuple[str, ...]
        The qualified names of its productions.
    tighter : tuple[int, ...]
        The levels that bind strictly tighter, transitively.
    """

    members: tuple[str, ...]
    tighter: tuple[int, ...] = ()


class NotationTable(dx.Model):
    """The active notations of one point of a module.

    Parameters
    ----------
    notations : tuple[str, ...]
        The flat names of the active notations, in activation order.
    productions : tuple[Production, ...]
        Their productions.
    levels : tuple[Level, ...]
        The precedence levels.
    level_of : tuple[int, ...]
        Each production's level, by position in ``productions``.
    syntaxes : tuple[SyntaxInfo, ...]
        The signatures the notations are for.
    """

    notations: tuple[str, ...] = ()
    productions: tuple[Production, ...] = ()
    levels: tuple[Level, ...] = ()
    level_of: tuple[int, ...] = ()
    syntaxes: tuple[SyntaxInfo, ...] = ()

    @cached_property
    def _index(self) -> dict[str, int]:
        return {p.qualified: i for i, p in enumerate(self.productions)}

    def level(self, production: Production) -> int:
        """The precedence level of a production.

        Parameters
        ----------
        production : Production
            An active production.

        Returns
        -------
        int
            Its level.
        """
        return self.level_of[self._index[production.qualified]]

    @cached_property
    def tighter_sets(self) -> tuple[frozenset[int], ...]:
        """Each level's strictly tighter levels.

        Returns
        -------
        tuple[frozenset[int], ...]
            By level.
        """
        return tuple(frozenset(level.tighter) for level in self.levels)

    def unrelated(self, left: int, right: int) -> bool:
        """Whether two levels are distinct and ordered neither way.

        Parameters
        ----------
        left, right : int
            Two levels.

        Returns
        -------
        bool
            True when no relation orders them.
        """
        return (
            left != right
            and right not in self.tighter_sets[left]
            and left not in self.tighter_sets[right]
        )

    @cached_property
    def tokens(self) -> frozenset[str]:
        """Every token of the active productions.

        Returns
        -------
        frozenset[str]
            The tokens.
        """
        return frozenset(
            item.text
            for production in self.productions
            for item in production.items
            if item.role == "token"
        )

    @cached_property
    def symbol_tokens(self) -> tuple[str, ...]:
        """The symbol tokens, longest first, for maximal munch.

        Returns
        -------
        tuple[str, ...]
            The tokens that are not names.
        """
        return tuple(
            sorted(
                (t for t in self.tokens if not is_word(t)), key=lambda t: (-len(t), t)
            )
        )

    @cached_property
    def reading_symbols(self) -> tuple[str, ...]:
        """The symbol tokens a quotation's symbol runs split into.

        Returns
        -------
        tuple[str, ...]
            The active symbol tokens and the punctuation of constructor
            application, ``,`` and ``.``, longest first.
        """
        return tuple(
            sorted(set(self.symbol_tokens) | {",", "."}, key=lambda t: (-len(t), t))
        )

    @cached_property
    def word_tokens(self) -> frozenset[str]:
        """The tokens spelled like names, which quotations read as tokens.

        Returns
        -------
        frozenset[str]
            The name-like tokens.
        """
        return frozenset(t for t in self.tokens if is_word(t))

    @cached_property
    def constructors(self) -> dict[str, tuple[SyntaxInfo, str]]:
        """Every constructor of the active signatures with its signature.

        Returns
        -------
        dict[str, tuple[SyntaxInfo, str]]
            By flat constructor name: the signature and the constructor's
            codomain.
        """
        found: dict[str, tuple[SyntaxInfo, str]] = {}
        for info in self.syntaxes:
            for constructor in info.declared:
                found[constructor.name] = (info, constructor.codomain)
        return found

    def syntax(self, name: str) -> SyntaxInfo:
        """One active signature by flat name.

        Parameters
        ----------
        name : str
            The signature.

        Returns
        -------
        SyntaxInfo
            It.

        Raises
        ------
        KeyError
            If no active notation is for it.
        """
        for info in self.syntaxes:
            if info.name == name:
                return info
        raise KeyError(name)

    def productions_for(self, syntax: str, sort: str) -> tuple[Production, ...]:
        """The productions that build a sort of a signature.

        Parameters
        ----------
        syntax : str
            The signature.
        sort : str
            The sort.

        Returns
        -------
        tuple[Production, ...]
            In activation order.
        """
        return tuple(
            production
            for production in self.productions
            if self.syntax(production.syntax).key(production.sort)
            == self.syntax(syntax).key(sort)
        )


def _qualified_reference(reference: str, notation: str, local: frozenset[str]) -> str:
    """The qualified production a relation names.

    Parameters
    ----------
    reference : str
        A production name as written in a relation: bare (a production of
        the declaring notation) or already qualified by a notation.
    notation : str
        The declaring notation's flat name.
    local : frozenset[str]
        The declaring notation's own production names.

    Returns
    -------
    str
        The qualified production name.
    """
    if reference in local:
        return member_name(notation, reference)
    return reference


def build_table(
    notations: Sequence[str],
    declarations: Mapping[str, NotationDecl],
    syntaxes: Mapping[str, SyntaxInfo],
    files: Mapping[str, str],
    *,
    file: str,
    line: int = 0,
    col: int = 0,
) -> NotationTable:
    """Read the active notations into one table.

    Parameters
    ----------
    notations : Sequence[str]
        The flat names of the active notations, in activation order.
    declarations : Mapping[str, NotationDecl]
        Every notation declaration of the program, by flat name. A
        relation's references are qualified production names
        (``notation.production``) or bare names of its own productions.
    syntaxes : Mapping[str, SyntaxInfo]
        Every signature, by flat name.
    files : Mapping[str, str]
        The file each notation is declared in, by flat name.
    file : str
        The file of the point the table serves, for activation refusals.
    line, col : int
        The location of that point.

    Returns
    -------
    NotationTable
        The productions, levels, and signatures.

    Raises
    ------
    QiecDiagnosticError
        If a notation's signature is unknown, a production does not read,
        two active productions have one shape, a relation names an unknown
        production, the relations form a cycle, or one level mixes
        associativities.
    """
    productions: list[Production] = []
    used: dict[str, SyntaxInfo] = {}
    for flat in notations:
        declaration = declarations[flat]
        where = files.get(flat, file)
        info = syntaxes.get(declaration.syntax)
        if info is None:
            raise fail(
                f"{describe_notation(flat)} is for `{declaration.syntax}`, which is "
                "not a binding signature (`syntax` declaration)",
                file=where,
                line=declaration.line,
                col=declaration.col,
            )
        used[info.name] = info
        for inherited in info.signature.inherited:
            used.setdefault(inherited.owner, syntaxes[inherited.owner])
        names: set[str] = set()
        for production in declaration.productions:
            if production.name in names:
                raise fail(
                    f"{describe_notation(flat)} declares production "
                    f"`{production.name}` twice",
                    file=where,
                    line=production.line,
                    col=production.col,
                )
            names.add(production.name)
            productions.append(
                read_production(
                    flat, production, info, file=where, order=len(productions)
                )
            )
    shapes: dict[tuple[str, ...], Production] = {}
    for production in productions:
        other = shapes.get(production.shape_key)
        if other is not None:
            raise fail(
                f"{production.label} and {other.label} read the same text; activate "
                "one of them",
                file=file,
                line=line,
                col=col,
            )
        shapes[production.shape_key] = production
    index = {p.qualified: i for i, p in enumerate(productions)}
    parent = list(range(len(productions)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges: list[tuple[int, int]] = []
    for flat in notations:
        declaration = declarations[flat]
        where = files.get(flat, file)
        local = frozenset(p.name for p in declaration.productions)
        for relation in declaration.relations:
            left = _qualified_reference(relation.left, flat, local)
            right = _qualified_reference(relation.right, flat, local)
            missing = _missing_reference(left, right, index, declarations)
            if missing is not None:
                raise fail(
                    f"{describe_notation(flat)} relates `{missing}`, which names no "
                    "production",
                    file=where,
                    line=relation.line,
                    col=relation.col,
                )
            if left not in index or right not in index:
                # A relation with a production of an inactive notation
                # orders nothing here.
                continue
            if relation.relation == "=":
                parent[find(index[left])] = find(index[right])
            else:
                edges.append((index[left], index[right]))
    roots = sorted({find(i) for i in range(len(productions))})
    level_number = {root: n for n, root in enumerate(roots)}
    level_of = tuple(level_number[find(i)] for i in range(len(productions)))
    looser_to_tighter: dict[int, set[int]] = {n: set() for n in range(len(roots))}
    for tight, loose in edges:
        a, b = level_of[tight], level_of[loose]
        if a == b:
            production = productions[tight]
            raise fail(
                f"{production.label} is related both `=` and `>` to "
                f"{productions[loose].label}",
                file=production.file,
                line=production.line,
                col=production.col,
            )
        looser_to_tighter[b].add(a)
    closure: dict[int, set[int]] = {}

    def tighter_than(level: int, path: tuple[int, ...]) -> set[int]:
        if level in path:
            members = [
                productions[i].label
                for i in range(len(productions))
                if level_of[i] == level
            ]
            first = next(i for i in range(len(productions)) if level_of[i] == level)
            raise fail(
                f"the precedence relations form a cycle through {members[0]}",
                file=productions[first].file,
                line=productions[first].line,
                col=productions[first].col,
            )
        if level in closure:
            return closure[level]
        found: set[int] = set()
        for nearer in looser_to_tighter[level]:
            found.add(nearer)
            found |= tighter_than(nearer, (*path, level))
        closure[level] = found
        return found

    levels: list[Level] = []
    for number in range(len(roots)):
        members = tuple(
            productions[i].qualified
            for i in range(len(productions))
            if level_of[i] == number
        )
        levels.append(
            Level(members=members, tighter=tuple(sorted(tighter_than(number, ()))))
        )
        members_of = [p for i, p in enumerate(productions) if level_of[i] == number]
        sides = {side for side in map(_side, members_of) if side is not None}
        lone = (
            any(p.fixity == "infix" and p.assoc == "none" for p in members_of)
            and len(members_of) > 1
        )
        if len(sides) > 1 or lone:
            first = members_of[0]
            raise fail(
                f"{first.label} shares a precedence level with productions that "
                "associate differently; give every production of one level the "
                "same associativity, and a non-associative production a level "
                "of its own",
                file=first.file,
                line=first.line,
                col=first.col,
            )
    return NotationTable(
        notations=tuple(notations),
        productions=tuple(productions),
        levels=tuple(levels),
        level_of=level_of,
        syntaxes=tuple(used.values()),
    )


def _missing_reference(
    left: str,
    right: str,
    index: Mapping[str, int],
    declarations: Mapping[str, NotationDecl],
) -> str | None:
    """The first production a relation names that no notation declares.

    Parameters
    ----------
    left, right : str
        The qualified productions the relation names.
    index : Mapping[str, int]
        The active productions, by qualified name.
    declarations : Mapping[str, NotationDecl]
        Every notation declaration, by flat name.

    Returns
    -------
    str | None
        The missing reference, or ``None`` when both name a production of
        some notation, active or not.
    """
    for reference in (left, right):
        if reference in index:
            continue
        notation, _, name = reference.rpartition(".")
        declaration = declarations.get(notation)
        if declaration is None or all(p.name != name for p in declaration.productions):
            return reference
    return None


def _side(production: Production) -> Literal["left", "right"] | None:
    """Which way a production chains within its level.

    Parameters
    ----------
    production : Production
        The production.

    Returns
    -------
    Literal["left", "right"] or None
        ``left`` for a left-associative infix or a postfix production,
        ``right`` for a right-associative infix or a prefix production,
        ``None`` for a closed or non-associative one.
    """
    if production.fixity == "postfix":
        return "left"
    if production.fixity == "prefix":
        return "right"
    if production.fixity == "infix" and production.assoc != "none":
        return production.assoc
    return None


def syntax_infos(signatures: Iterable[tuple[str, Signature]]) -> dict[str, SyntaxInfo]:
    """Signatures keyed by flat name, as notation reads them.

    Parameters
    ----------
    signatures : Iterable[tuple[str, Signature]]
        Each signature's flat name and value.

    Returns
    -------
    dict[str, SyntaxInfo]
        By flat name.
    """
    return {
        name: SyntaxInfo(name=name, signature=signature)
        for name, signature in signatures
    }


ReferenceResolver = Callable[[str, int, int], tuple[str, ...]]
"""Resolves an ``open notation`` target (as written, with its line and
column) to the flat names of the notations it activates."""


__all__ = [
    "CONTEXT_TURNSTILE",
    "NOTATION_CODE",
    "Associativity",
    "Fixity",
    "Level",
    "NotationTable",
    "Production",
    "ReferenceResolver",
    "ShapeItem",
    "SyntaxInfo",
    "TemplateAbstraction",
    "TemplateApply",
    "TemplateHole",
    "TemplateLeaf",
    "TemplateNode",
    "TemplateVariable",
    "build_table",
    "describe_notation",
    "fail",
    "is_symbol",
    "is_word",
    "piece_edges",
    "read_production",
    "syntax_infos",
]
