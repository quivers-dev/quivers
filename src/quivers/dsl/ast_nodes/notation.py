"""Source AST for scoped notation and typed quotation.

A ``notation`` declaration gives mixfix productions over the terms of a
binding signature; ``open notation`` makes notations active for the rest of
a module; a quotation ``[| ... |]`` holds a token tree that the front end
enforests against the active notations
([`quivers.dsl.notation`][quivers.dsl.notation]). Quotations occur as
values and as patterns; both carry the same token tree.
"""

from __future__ import annotations

from typing import Literal

import didactic.api as dx

from quivers._values import SettledModel
from quivers.dsl.ast_nodes._shared import OptionEntry, Statement
from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.dsl.ast_nodes.qiec import QiecPattern
from quivers.structural.patterns import PatternSyntax


class NotationItem(dx.TaggedUnion, SettledModel, discriminator="kind"):
    """One item of a quotation's token tree."""


class NotationAtom(NotationItem):
    """A token of a quotation: a name, an integer, a string, or a symbol run.

    Parameters
    ----------
    category
        ``"identifier"``, ``"integer"``, ``"string"``, or ``"symbol"``.
    text
        The token as written (a string keeps its quotes).
    start
        The token's byte offset in its file, which tells adjacent tokens
        apart from tokens separated by space.
    end
        The byte offset just past the token.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"notation_atom"``.
    """

    category: Literal["identifier", "integer", "string", "symbol"]
    text: str
    start: int = 0
    end: int = 0
    line: int = 0
    col: int = 0
    kind: Literal["notation_atom"] = "notation_atom"


class NotationGroup(NotationItem):
    """A bracketed group of a quotation's token tree.

    Parameters
    ----------
    opener
        ``"("``, ``"["``, or ``"{"``.
    items
        The items between the brackets.
    start
        The byte offset of the opening bracket.
    end
        The byte offset just past the closing bracket.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"notation_group"``.
    """

    opener: Literal["(", "[", "{"]
    items: tuple[NotationItem, ...] = ()
    start: int = 0
    end: int = 0
    line: int = 0
    col: int = 0
    kind: Literal["notation_group"] = "notation_group"


class NotationAntiquote(NotationItem):
    """``$x`` or ``$(e)``: a value of the host language inside a quotation.

    In an expression quotation the antiquoted value is spliced; in a
    pattern quotation ``$x`` binds ``x`` to the matched subterm and ``$_``
    matches anything.

    Parameters
    ----------
    name
        The name of ``$x``, or ``None`` for ``$(e)``.
    value
        The value of ``$(e)``, or ``None`` for ``$x``.
    start
        The byte offset of ``$``.
    end
        The byte offset just past the antiquotation.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"notation_antiquote"``.
    """

    name: str | None = None
    value: LetExprNode | None = None
    start: int = 0
    end: int = 0
    line: int = 0
    col: int = 0
    kind: Literal["notation_antiquote"] = "notation_antiquote"


class QiecQuotation(LetExprNode):
    """``[| ... |]`` in a value position: a term written in active notation.

    Parameters
    ----------
    items
        The token tree.
    notations
        The flat names of the notations active where the quotation stands,
        in activation order; filled in when the module's ``open notation``
        statements are read.
    scoped
        Whether ``notations`` has been filled in.
    source
        The quotation's source text, for diagnostics and hover.
    start
        The byte offset of ``[|`` in its file; a token's offset less this
        is its position in ``source``.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_quotation"``.
    """

    items: tuple[NotationItem, ...] = ()
    notations: tuple[str, ...] = ()
    scoped: bool = False
    source: str = ""
    start: int = 0
    line: int = 0
    col: int = 0
    kind: Literal["qiec_quotation"] = "qiec_quotation"


class QiecQuotationPattern(QiecPattern):
    """``[| ... |]`` in a pattern position.

    Parameters
    ----------
    items
        The token tree.
    notations
        The flat names of the active notations, as for `QiecQuotation`.
    scoped
        Whether ``notations`` has been filled in.
    source
        The quotation's source text.
    start
        The byte offset of ``[|`` in its file; a token's offset less this
        is its position in ``source``.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"qiec_quotation_pattern"``.
    """

    items: tuple[NotationItem, ...] = ()
    notations: tuple[str, ...] = ()
    scoped: bool = False
    source: str = ""
    start: int = 0
    line: int = 0
    col: int = 0
    kind: Literal["qiec_quotation_pattern"] = "qiec_quotation_pattern"


class NotationPatternItem(SettledModel):
    """One item of a production's shape: a quoted token or a hole.

    Parameters
    ----------
    token
        The token's text as written between the quotes (leading and
        trailing spaces are printing space), or ``None`` for a hole.
    hole
        The hole's name, or ``None`` for a token.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    token: str | None = None
    hole: str | None = None
    line: int = 0
    col: int = 0


class NotationProduction(SettledModel):
    """``name : shape [options] => template``: one mixfix production.

    Parameters
    ----------
    name
        The production's name, unique in its notation.
    items
        The shape: quoted tokens and holes, in order.
    template
        The term the production stands for, over the holes.
    options
        The option block (``assoc=left|right|none``).
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    name: str
    items: tuple[NotationPatternItem, ...]
    template: PatternSyntax
    options: tuple[OptionEntry, ...] = ()
    line: int = 0
    col: int = 0


class NotationRelation(SettledModel):
    """``a > b`` (``a`` binds tighter) or ``a = b`` (one precedence level).

    Parameters
    ----------
    left
        The left production, possibly qualified by its notation.
    relation
        ``">"`` or ``"="``.
    right
        The right production.
    line
        The 1-based source line.
    col
        The 0-based source column.
    """

    left: str
    relation: Literal[">", "="]
    right: str
    line: int = 0
    col: int = 0


class NotationDecl(Statement):
    """``notation NAME for SYNTAX``: mixfix productions over a signature.

    Parameters
    ----------
    name
        The notation's name.
    syntax
        The binding signature its templates are terms of.
    productions
        The productions, in declaration order.
    relations
        The precedence relations.
    docs
        The doc comment lines.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"notation_decl"``.
    """

    name: str
    syntax: str
    productions: tuple[NotationProduction, ...] = ()
    relations: tuple[NotationRelation, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["notation_decl"] = "notation_decl"


class OpenNotationDecl(Statement):
    """``open notation X``: activate notations for the rest of the module.

    Parameters
    ----------
    target
        A notation declaration (bare or qualified by an import) or a module
        whose exported notations all become active, as written.
    notations
        The flat names of the notations it activates, filled in when the
        module is resolved.
    line
        The 1-based source line.
    col
        The 0-based source column.
    kind
        The discriminator; always ``"open_notation_decl"``.
    """

    target: str
    notations: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["open_notation_decl"] = "open_notation_decl"


class NameSpelling(SettledModel):
    """How the root module writes one name another module declares.

    Parameters
    ----------
    flat
        The name in the flat program, ``module:name``.
    written
        The name as the root module writes it: bare when the root imports
        or opens it unqualified, qualified by the import's alias or path
        otherwise.
    """

    flat: str
    written: str


class NameSpellingsDecl(Statement):
    """The root module's spelling of the imported names a program prints.

    Static interpretation adds it to a flat program whose root imports a
    signature, so the generated ``show`` of the signature's sorts writes a
    constructor as the root module's source writes it.

    Parameters
    ----------
    entries
        One spelling per imported constructor.
    kind
        The discriminator; always ``"name_spellings_decl"``.
    """

    entries: tuple[NameSpelling, ...] = ()
    kind: Literal["name_spellings_decl"] = "name_spellings_decl"


NOTATION_STATEMENT_TYPES: tuple[type[Statement], ...] = (
    NotationDecl,
    OpenNotationDecl,
    NameSpellingsDecl,
)
"""The statement classes of the notation surface."""


__all__ = [
    "NOTATION_STATEMENT_TYPES",
    "NameSpelling",
    "NameSpellingsDecl",
    "NotationAntiquote",
    "NotationAtom",
    "NotationDecl",
    "NotationGroup",
    "NotationItem",
    "NotationPatternItem",
    "NotationProduction",
    "NotationRelation",
    "OpenNotationDecl",
    "QiecQuotation",
    "QiecQuotationPattern",
]
