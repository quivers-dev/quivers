"""From a quotation's token tree to the tokens the mixfix reader consumes.

Tree-sitter gives a quotation a shrubbery: names, literals, runs of symbol
characters, antiquotations, and bracketed groups. The active notations
decide what is a token. A run of adjacent symbol characters is split into
the active symbol tokens by maximal munch; a name spelled like an active
word token is that token; a dotted name splits at its dots, so ``λx.M``
reads as ``λ x . M`` (a name in a quotation is never qualified); ``,`` and
``.`` are tokens even where no production uses them, since a constructor
application ``Op(a, x. b)`` is written with them; parentheses group;
square and curly brackets are ordinary tokens.
"""

from __future__ import annotations

import ast
from typing import Literal

import didactic.api as dx

from quivers.dsl.ast_nodes.notation import (
    NotationAntiquote,
    NotationAtom,
    NotationGroup,
    NotationItem,
)
from quivers.dsl.notation.table import CONTEXT_TURNSTILE, NotationTable, fail


class ReadToken(dx.TaggedUnion, discriminator="kind"):
    """One token of a quotation, as the mixfix reader sees it."""


class TokenWord(ReadToken):
    """A token of an active notation.

    Parameters
    ----------
    text : str
        The token.
    start, end : int
        Its byte span.
    line, col : int
        Its location.
    """

    text: str
    start: int = 0
    end: int = 0
    line: int = 0
    col: int = 0
    kind: Literal["token_word"] = "token_word"


class TokenName(ReadToken):
    """A name: a variable, a constructor, or a binder.

    Parameters
    ----------
    text : str
        The name.
    start, end : int
        Its byte span.
    line, col : int
        Its location.
    """

    text: str
    start: int = 0
    end: int = 0
    line: int = 0
    col: int = 0
    kind: Literal["token_name"] = "token_name"


class TokenLiteral(ReadToken):
    """A string or integer literal, the value of a data hole.

    Parameters
    ----------
    text : str
        The literal as written.
    string : str
        Its value, for a string.
    number : int
        Its value, for an integer.
    is_text : bool
        Whether it is a string.
    start, end : int
        Its byte span.
    line, col : int
        Its location.
    """

    text: str
    string: str = ""
    number: int = 0
    is_text: bool = True
    start: int = 0
    end: int = 0
    line: int = 0
    col: int = 0
    kind: Literal["token_literal"] = "token_literal"


class TokenAntiquote(ReadToken):
    """An antiquotation.

    Parameters
    ----------
    antiquote : NotationAntiquote
        The antiquotation as written.
    start, end : int
        Its byte span.
    line, col : int
        Its location.
    """

    antiquote: NotationAntiquote
    start: int = 0
    end: int = 0
    line: int = 0
    col: int = 0
    kind: Literal["token_antiquote"] = "token_antiquote"


class TokenGroup(ReadToken):
    """A parenthesized group.

    Parameters
    ----------
    items : tuple[ReadToken, ...]
        Its tokens.
    start, end : int
        Its byte span.
    line, col : int
        Its location.
    """

    items: tuple[ReadToken, ...] = ()
    start: int = 0
    end: int = 0
    line: int = 0
    col: int = 0
    kind: Literal["token_group"] = "token_group"


type Located = TokenWord | TokenName | TokenLiteral | TokenAntiquote | TokenGroup
"""Every token kind; each has a span and a location."""


class QuotationText(dx.Model):
    """A quotation's tokens and the context it declares.

    Parameters
    ----------
    context : tuple[TokenName, ...]
        The names before ``⊢``, outermost first: the free variables the
        quoted term may mention.
    tokens : tuple[ReadToken, ...]
        The quoted term's tokens.
    """

    context: tuple[TokenName, ...] = ()
    tokens: tuple[ReadToken, ...] = ()


def _munch(
    run: str, table: NotationTable, *, start: int, line: int, col: int, file: str
) -> list[ReadToken]:
    """Split a run of symbol characters into active symbol tokens.

    Parameters
    ----------
    run : str
        The adjacent symbol characters.
    table : NotationTable
        The active notations.
    start : int
        The run's byte offset.
    line, col : int
        Its location.
    file : str
        The file, for diagnostics.

    Returns
    -------
    list[ReadToken]
        The tokens, longest match first at each position.

    Raises
    ------
    QiecDiagnosticError
        If some part of the run is no active token.
    """
    tokens: list[ReadToken] = []
    position = 0
    byte = start
    column = col
    candidates = table.reading_symbols
    while position < len(run):
        for candidate in candidates:
            if run.startswith(candidate, position):
                width = len(candidate.encode("utf-8"))
                tokens.append(
                    TokenWord(
                        text=candidate,
                        start=byte,
                        end=byte + width,
                        line=line,
                        col=column,
                    )
                )
                position += len(candidate)
                byte += width
                column += width
                break
        else:
            raise fail(
                f"`{run[position:]}` is not a token of the active notations",
                file=file,
                line=line,
                col=column,
            )
    return tokens


def _split_dotted(atom: NotationAtom, table: NotationTable) -> list[ReadToken]:
    """Read a name, splitting a dotted one when ``.`` is an active token.

    Parameters
    ----------
    atom : NotationAtom
        The name as tree-sitter read it.
    table : NotationTable
        The active notations.

    Returns
    -------
    list[ReadToken]
        The name, or its segments with ``.`` tokens between.
    """
    if "." not in atom.text:
        return [_name_or_word(atom.text, atom.start, atom.line, atom.col, table)]
    tokens: list[ReadToken] = []
    byte = atom.start
    column = atom.col
    for index, segment in enumerate(atom.text.split(".")):
        if index:
            tokens.append(
                TokenWord(
                    text=".", start=byte, end=byte + 1, line=atom.line, col=column
                )
            )
            byte += 1
            column += 1
        tokens.append(_name_or_word(segment, byte, atom.line, column, table))
        byte += len(segment)
        column += len(segment)
    return tokens


def _name_or_word(
    text: str, start: int, line: int, col: int, table: NotationTable
) -> ReadToken:
    """A name, or the word token it spells.

    Parameters
    ----------
    text : str
        The name.
    start : int
        Its byte offset.
    line, col : int
        Its location.
    table : NotationTable
        The active notations.

    Returns
    -------
    ReadToken
        A `TokenWord` when an active production uses the word, a
        `TokenName` otherwise.
    """
    end = start + len(text.encode("utf-8"))
    if text in table.word_tokens:
        return TokenWord(text=text, start=start, end=end, line=line, col=col)
    return TokenName(text=text, start=start, end=end, line=line, col=col)


def read_tokens(
    items: tuple[NotationItem, ...], table: NotationTable, *, file: str
) -> tuple[ReadToken, ...]:
    """The reader's tokens of a token tree.

    Parameters
    ----------
    items : tuple[NotationItem, ...]
        The token tree.
    table : NotationTable
        The active notations.
    file : str
        The file, for diagnostics.

    Returns
    -------
    tuple[ReadToken, ...]
        The tokens; parenthesized groups stay groups.

    Raises
    ------
    QiecDiagnosticError
        If a symbol run is not made of active tokens, or a square or curly
        bracket is not an active token.
    """
    tokens: list[ReadToken] = []
    index = 0
    while index < len(items):
        item = items[index]
        if isinstance(item, NotationAtom) and item.category == "symbol":
            run = item.text
            end = item.end
            following = index + 1
            while following < len(items):
                nxt = items[following]
                if (
                    isinstance(nxt, NotationAtom)
                    and nxt.category == "symbol"
                    and nxt.start == end
                ):
                    run += nxt.text
                    end = nxt.end
                    following += 1
                    continue
                break
            tokens.extend(
                _munch(
                    run,
                    table,
                    start=item.start,
                    line=item.line,
                    col=item.col,
                    file=file,
                )
            )
            index = following
            continue
        index += 1
        if isinstance(item, NotationAtom):
            if item.category == "identifier":
                tokens.extend(_split_dotted(item, table))
            elif item.category == "integer":
                tokens.append(
                    TokenLiteral(
                        text=item.text,
                        number=int(item.text),
                        is_text=False,
                        start=item.start,
                        end=item.end,
                        line=item.line,
                        col=item.col,
                    )
                )
            else:
                value = ast.literal_eval(item.text)
                tokens.append(
                    TokenLiteral(
                        text=item.text,
                        string=str(value),
                        is_text=True,
                        start=item.start,
                        end=item.end,
                        line=item.line,
                        col=item.col,
                    )
                )
            continue
        if isinstance(item, NotationAntiquote):
            tokens.append(
                TokenAntiquote(
                    antiquote=item,
                    start=item.start,
                    end=item.end,
                    line=item.line,
                    col=item.col,
                )
            )
            continue
        assert isinstance(item, NotationGroup)
        inner = read_tokens(item.items, table, file=file)
        if item.opener == "(":
            tokens.append(
                TokenGroup(
                    items=inner,
                    start=item.start,
                    end=item.end,
                    line=item.line,
                    col=item.col,
                )
            )
            continue
        closer = "]" if item.opener == "[" else "}"
        for bracket in (item.opener, closer):
            if bracket not in table.tokens:
                raise fail(
                    f"`{bracket}` is not a token of the active notations",
                    file=file,
                    line=item.line,
                    col=item.col,
                )
        tokens.append(
            TokenWord(
                text=item.opener,
                start=item.start,
                end=item.start + 1,
                line=item.line,
                col=item.col,
            )
        )
        tokens.extend(inner)
        tokens.append(
            TokenWord(
                text=closer,
                start=item.end - 1,
                end=item.end,
                line=item.line,
                col=item.col,
            )
        )
    return tuple(tokens)


def read_quotation(
    items: tuple[NotationItem, ...], table: NotationTable, *, file: str
) -> QuotationText:
    """A quotation's context and tokens.

    A quotation may begin with a context, the names of the free variables
    the quoted term may mention, separated by commas and ended by ``⊢``.

    Parameters
    ----------
    items : tuple[NotationItem, ...]
        The quotation's token tree.
    table : NotationTable
        The active notations.
    file : str
        The file, for diagnostics.

    Returns
    -------
    QuotationText
        The context names and the term's tokens.

    Raises
    ------
    QiecDiagnosticError
        If the context is not names separated by commas, or a token does
        not read.
    """
    turnstile = next(
        (
            position
            for position, item in enumerate(items)
            if isinstance(item, NotationAtom)
            and item.category == "symbol"
            and item.text == CONTEXT_TURNSTILE
        ),
        None,
    )
    if turnstile is None:
        return QuotationText(tokens=read_tokens(items, table, file=file))
    context: list[TokenName] = []
    expect_name = True
    for item in items[:turnstile]:
        if (
            expect_name
            and isinstance(item, NotationAtom)
            and item.category == "identifier"
            and "." not in item.text
        ):
            context.append(
                TokenName(
                    text=item.text,
                    start=item.start,
                    end=item.end,
                    line=item.line,
                    col=item.col,
                )
            )
            expect_name = False
            continue
        if (
            not expect_name
            and isinstance(item, NotationAtom)
            and item.category == "symbol"
            and item.text == ","
        ):
            expect_name = True
            continue
        line = getattr(item, "line", 0)
        col = getattr(item, "col", 0)
        raise fail(
            f"a quotation's context is names separated by commas before "
            f"`{CONTEXT_TURNSTILE}`",
            file=file,
            line=line,
            col=col,
        )
    if expect_name and context:
        raise fail(
            f"a quotation's context ends with a name before `{CONTEXT_TURNSTILE}`",
            file=file,
            line=context[-1].line,
            col=context[-1].col,
        )
    names = [name.text for name in context]
    if len(set(names)) != len(names):
        raise fail(
            "a quotation's context names each variable once",
            file=file,
            line=context[0].line,
            col=context[0].col,
        )
    return QuotationText(
        context=tuple(context),
        tokens=read_tokens(items[turnstile + 1 :], table, file=file),
    )


__all__ = [
    "Located",
    "QuotationText",
    "ReadToken",
    "TokenAntiquote",
    "TokenGroup",
    "TokenLiteral",
    "TokenName",
    "TokenWord",
    "read_quotation",
    "read_tokens",
]
