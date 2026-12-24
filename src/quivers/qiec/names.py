"""Qualified names of declarations and of the declarations they generate.

A QVR declaration may generate further declarations: a ``deduction G``
generates its item family ``G.Item``, its run computation ``G.run``, and,
for a selector ``read_goal``, the outcome family ``G.read_goal.Outcomes``.
A generated declaration is named by its parent's name followed by a dotted
member path, which records the declaration it came from. Identifier members
use the usual qualified notation in source. The generated deduction item
constructors for the two modal categories keep their category symbols.

A generated declaration a program has no use for, such as a deduction's
recursive derivation or its chart helpers, is a *hidden member*: its member
segment begins with ``$`` (``G.$derive``), which no QVR identifier holds and
which a quoted member keeps inside its quotes (``G."$derive"`` is another
name). `hidden_member_name` is the one producer of such names, so source
reaches a generated member only through a segment the generator chose to
expose, and a symbol a source declares never shares a name with a hidden
one.

A declaration of an imported module is named, in the single flat program
that static interpretation of the module graph produces, by its module path
and its name in that module, separated by ``:`` (``syntax.lambda:normalize``).
A root module's own declarations keep their bare names. Source never spells
``:``, so a flat name identifies its origin.

These helpers are the one place either separator is written, so every
producer and consumer of generated names agrees on their spelling.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

MEMBER_SEPARATOR = "."
"""Separates a declaration's name from the member path of what it generates."""

PRELUDE = "prelude"
"""The module that owns what every program may use and no module declares."""

MODULE_SEPARATOR = ":"
"""Separates a module path from a declaration name in a flat program."""

HIDDEN_MARK = "$"
"""Begins the member segment of a generated declaration source cannot name."""

_SEGMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MODAL_CATEGORY_SYMBOLS = frozenset({"◇", "□"})
_QUOTED_ESCAPE = re.compile(r"\\(.)")
"""An escaped character of a quoted member."""


def member_name(parent: str, *members: str) -> str:
    """The name of a declaration that ``parent`` generates.

    Parameters
    ----------
    parent : str
        The generating declaration's name, itself possibly qualified.
    *members : str
        The member path below the parent, outermost first.

    Returns
    -------
    str
        ``parent.member1.member2...``.

    Raises
    ------
    ValueError
        If no member is given, the parent is empty, or a member is neither a
        single identifier segment nor a built-in modal category symbol.
    """
    if not parent:
        raise ValueError("a generated name needs a non-empty parent name")
    if not members:
        raise ValueError(f"a generated name below {parent!r} needs a member")
    for member in members:
        if not _SEGMENT.fullmatch(member) and member not in _MODAL_CATEGORY_SYMBOLS:
            raise ValueError(
                f"member {member!r} of {parent!r} is not an identifier segment"
            )
    return MEMBER_SEPARATOR.join((parent, *members))


def hidden_member_name(parent: str, member: str) -> str:
    """The name of a declaration ``parent`` generates that source cannot name.

    Parameters
    ----------
    parent : str
        The generating declaration's name, itself possibly qualified.
    member : str
        What the member is for, an identifier segment.

    Returns
    -------
    str
        ``parent.$member``.

    Raises
    ------
    ValueError
        If the parent is empty or the member is not an identifier segment.
    """
    if not _SEGMENT.fullmatch(member):
        raise ValueError(
            f"hidden member {member!r} of {parent!r} is not an identifier segment"
        )
    if not parent:
        raise ValueError("a generated name needs a non-empty parent name")
    return f"{parent}{MEMBER_SEPARATOR}{HIDDEN_MARK}{member}"


def is_hidden_name(name: str) -> bool:
    """Whether a name is, or lies below, a hidden member.

    Parameters
    ----------
    name : str
        A plain, member, or flat-program name.

    Returns
    -------
    bool
        Whether a member segment of it begins with `HIDDEN_MARK`.
    """
    local = split_module(name)[1]
    return any(
        segment.startswith(HIDDEN_MARK) for segment in local.split(MEMBER_SEPARATOR)[1:]
    )


def hidden_member(name: str) -> tuple[str, str] | None:
    """The parent and purpose of a hidden member's name.

    Parameters
    ----------
    name : str
        A flat-program name.

    Returns
    -------
    tuple[str, str] | None
        The parent and the member without its mark, when ``name`` is one
        `hidden_member_name` writes, else ``None``.
    """
    split = split_member(name)
    if split is None or not split[1].startswith(HIDDEN_MARK):
        return None
    return split[0], split[1][len(HIDDEN_MARK) :]


_HIDDEN_MENTION = re.compile(
    r"(?P<quote>['`]?)(?P<parent>[A-Za-z_][A-Za-z0-9_.:]*)"
    + re.escape(MEMBER_SEPARATOR + HIDDEN_MARK)
    + r"(?P<member>[A-Za-z_][A-Za-z0-9_]*)(?P=quote)"
)


def shown_names(text: str) -> str:
    """A message with each hidden member named as its user would name it.

    A hidden member's spelling is no name the user can write, so a message
    that mentions one, quoted or not, says what it is instead: ``'G.$derive'``
    reads "the generated `derive` of `G`".

    Parameters
    ----------
    text : str
        A diagnostic message.

    Returns
    -------
    str
        The message with every hidden member reworded.
    """
    return _HIDDEN_MENTION.sub(
        lambda match: (
            f"the generated `{match.group('member')}` of `{match.group('parent')}`"
        ),
        text,
    )


type ValueReading = Literal["local", "constructor", "computation"]
"""What a name read as a value denotes."""


def value_reading(
    *, local: bool, constructor: bool, computation: bool
) -> ValueReading | None:
    """What a name written where a value is read denotes, of what it may name.

    A local binder is read first, then a constructor, then a computation.
    Source declares at most one module-level value of a name, so a
    constructor and a computation share one only when a declaration
    generates the computation beside a name the source declares. A
    deduction generates none such: its helpers are hidden
    (`hidden_member_name`) and the generated values a program names are
    reserved against its vocabulary
    (`quivers.dsl.deduction_interface.vocabulary_refusal`). Every reader of
    a value-position name, whether it is lowered, run by the test runner, or
    passed as a function, decides by this function.

    Parameters
    ----------
    local : bool
        Whether a local binder in scope has the name.
    constructor : bool
        Whether a constructor has it.
    computation : bool
        Whether a computation has it.

    Returns
    -------
    ValueReading | None
        What the name denotes, or ``None`` when it names none of these.
    """
    if local:
        return "local"
    if constructor:
        return "constructor"
    if computation:
        return "computation"
    return None


def quoted_member_name(parent: str, member: str) -> str:
    """The name of a member that may not be an identifier, such as a symbol.

    A member that is an identifier segment is named as `member_name` names
    it; any other is written as a QVR string literal, double-quoted with a
    backslash before each ``"`` and ``\\``, so ``Sigma.a`` and
    ``Sigma."tʃ"`` name the symbols ``a`` and ``tʃ`` as a program writes
    them.

    Parameters
    ----------
    parent : str
        The generating declaration's name.
    member : str
        The member, nonempty.

    Returns
    -------
    str
        ``parent.member`` or ``parent."member"``.

    Raises
    ------
    ValueError
        If the parent or the member is empty.
    """
    if not member:
        raise ValueError(f"a member of {parent!r} is nonempty")
    if _SEGMENT.fullmatch(member):
        return member_name(parent, member)
    if not parent:
        raise ValueError("a generated name needs a non-empty parent name")
    quoted = member.replace("\\", "\\\\").replace('"', '\\"')
    return f'{parent}{MEMBER_SEPARATOR}"{quoted}"'


def split_member(name: str) -> tuple[str, str] | None:
    """Split a member name into its parent and its last member's spelling.

    A quoted member, as `quoted_member_name` writes it, may itself hold a
    ``.``, so the parent ends where the quoted member begins.

    Parameters
    ----------
    name : str
        A plain or member name.

    Returns
    -------
    tuple of str, or None
        The parent and the member as spelled (quotes kept), or None for a
        name without a parent.
    """
    if name.endswith('"'):
        start = name.find(f'{MEMBER_SEPARATOR}"')
        if start <= 0:
            return None
        return name[:start], name[start + 1 :]
    parent, separator, member = name.rpartition(MEMBER_SEPARATOR)
    if not separator or not parent:
        return None
    return parent, member


def unquote_member(spelling: str) -> str:
    """The member a spelling names, as `quoted_member_name` writes it.

    Parameters
    ----------
    spelling : str
        An identifier segment, or a double-quoted member with a backslash
        before each ``"`` and ``\\``.

    Returns
    -------
    str
        The member: the segment itself, or the quoted text unescaped.
    """
    if len(spelling) >= 2 and spelling.startswith('"') and spelling.endswith('"'):
        return _QUOTED_ESCAPE.sub(lambda match: match.group(1), spelling[1:-1])
    return spelling


def member_prefix(parent: str) -> str:
    """The prefix every name generated below ``parent`` starts with.

    Parameters
    ----------
    parent : str
        The generating declaration's name.

    Returns
    -------
    str
        ``parent.``.
    """
    return parent + MEMBER_SEPARATOR


def is_member_of(name: str, parent: str) -> bool:
    """Whether ``name`` is generated below ``parent``.

    Parameters
    ----------
    name : str
        A declaration name.
    parent : str
        A candidate generating declaration.

    Returns
    -------
    bool
        Whether ``name`` is ``parent`` followed by a non-empty member path.
    """
    return name.startswith(member_prefix(parent)) and len(name) > len(parent) + 1


def member_path(name: str, parent: str) -> tuple[str, ...]:
    """The member path of ``name`` below ``parent``.

    Parameters
    ----------
    name : str
        A name generated below ``parent``.
    parent : str
        The generating declaration.

    Returns
    -------
    tuple[str, ...]
        The member segments, outermost first.

    Raises
    ------
    ValueError
        If ``name`` is not generated below ``parent``.
    """
    if not is_member_of(name, parent):
        raise ValueError(f"{name!r} is not generated below {parent!r}")
    return tuple(name[len(parent) + 1 :].split(MEMBER_SEPARATOR))


def deduction_of(structural_path: tuple[str | int, ...]) -> str | None:
    """The deduction whose elaboration a structural origin lies under.

    Parameters
    ----------
    structural_path : tuple[str | int, ...]
        A source origin's structural path.

    Returns
    -------
    str | None
        The deduction's name when the path is ``("deductions", name, ...)``,
        else ``None``.
    """
    if (
        len(structural_path) < 2
        or structural_path[0] != "deductions"
        or not isinstance(structural_path[1], str)
    ):
        return None
    return structural_path[1]


def is_generated_by(name: str, parent: str, *members: str) -> bool:
    """Whether ``name`` is exactly the declaration ``parent`` generates.

    Parameters
    ----------
    name : str
        A flat-program name.
    parent : str
        The generating declaration's name, in its module or flat.
    *members : str
        The member path below the parent, outermost first.

    Returns
    -------
    bool
        Whether ``name``, within its module, is ``member_name(parent,
        *members)``, and ``parent``, when it names a module, names the
        same one.
    """
    module, local = split_module(name)
    owner, parent_local = split_module(parent)
    if owner is not None and owner != module:
        return False
    return local == member_name(parent_local, *members)


def local_segment(name: str) -> str:
    """The last segment of a name, without its module or parent.

    Parameters
    ----------
    name : str
        A plain, member, or flat-program name.

    Returns
    -------
    str
        ``Item`` for ``G.Item`` and for ``syntax.ccg:G.Item``.
    """
    return split_module(name)[1].rsplit(MEMBER_SEPARATOR, 1)[-1]


def module_qualified(module_path: str, name: str) -> str:
    """The flat-program name of a declaration of an imported module.

    Parameters
    ----------
    module_path : str
        The dotted module path, e.g. ``syntax.lambda``.
    name : str
        The declaration's name in its module, possibly a generated member
        name such as ``G.Item``.

    Returns
    -------
    str
        ``module_path:name``.

    Raises
    ------
    ValueError
        If either part is empty or ``name`` is already module-qualified.
    """
    if not module_path or not name:
        raise ValueError("a module-qualified name needs a module path and a name")
    if MODULE_SEPARATOR in name:
        raise ValueError(f"{name!r} is already module-qualified")
    return f"{module_path}{MODULE_SEPARATOR}{name}"


def split_module(name: str) -> tuple[str | None, str]:
    """Split a flat-program name into its module path and its local name.

    Parameters
    ----------
    name : str
        A flat-program name.

    Returns
    -------
    tuple[str | None, str]
        The module path (``None`` for a root module's own declaration)
        and the name within the module. A separator inside brackets belongs
        to the path of a sealing, ``(M:>S)#site``, or to an argument of the
        name, and does not split it.
    """
    if MODULE_SEPARATOR not in name:
        return None, name
    depth = 0
    for position, char in enumerate(name):
        if char in "([":
            depth += 1
        elif char in ")]":
            depth -= 1
        elif char == MODULE_SEPARATOR and depth == 0:
            return name[:position], name[position + 1 :]
    return None, name


def declaration_of(structural_path: tuple[str | int, ...]) -> str:
    """The module-level declaration a structural path lies under.

    A path begins with the kind of the declaration and then its flat name,
    ``("computations", "f", ...)``; a structural component's has its role
    between the two, ``("structural", "encoder", "E", ...)``.

    Parameters
    ----------
    structural_path : tuple[str | int, ...]
        A source origin's structural path.

    Returns
    -------
    str
        The declaration's flat name, or the empty string for a path that
        names none.
    """
    position = 2 if structural_path[:1] == ("structural",) else 1
    if len(structural_path) <= position:
        return ""
    name = structural_path[position]
    return name if isinstance(name, str) else ""


def within_module(module_path: str, text: str) -> str:
    """Write a text's flat names as the named module writes them.

    Parameters
    ----------
    module_path : str
        The module.
    text : str
        A flat name, or a text that contains some.

    Returns
    -------
    str
        The text with the module's own names bare; every other module's stay
        qualified.
    """
    qualifier = f"{module_path}{MODULE_SEPARATOR}"
    if qualifier not in text:
        return text
    return re.sub(rf"(?<![\w.#)]){re.escape(qualifier)}(?!>)", "", text)


def source_spelling(name: str) -> str:
    """How a flat-program name reads in diagnostics.

    Parameters
    ----------
    name : str
        A flat-program name.

    Returns
    -------
    str
        The fully qualified dotted path, ``syntax.lambda.normalize`` for
        ``syntax.lambda:normalize``; a root declaration's name unchanged.
    """
    module, local = split_module(name)
    return local if module is None else f"{module}{MEMBER_SEPARATOR}{local}"


TARGET_MEMBER_SEPARATOR = "__"
"""How identifier-restricted consumers spell a ``.`` between two segments."""

TARGET_MODULE_SEPARATOR = "___"
"""How identifier-restricted consumers spell a ``:`` between two segments."""

TARGET_DRAW_SEPARATOR = "____"
"""How identifier-restricted consumers spell a ``$`` between two segments.

``theta$z`` names the site ``z`` of a program drawn under ``theta``.
"""

TARGET_ESCAPE = "_____"
"""Opens and closes an escaped run of punctuation in a target identifier."""

_SHORT_RUNS: dict[str, str] = {
    "_": "_",
    MEMBER_SEPARATOR: TARGET_MEMBER_SEPARATOR,
    MODULE_SEPARATOR: TARGET_MODULE_SEPARATOR,
    "$": TARGET_DRAW_SEPARATOR,
}
_SHORT_DECODING: dict[int, str] = {
    len(spelled): written for written, spelled in _SHORT_RUNS.items()
}

_ESCAPE_CODES: dict[str, str] = {
    "_": "u",
    ".": "d",
    ":": "m",
    "$": "s",
    "(": "l",
    ")": "r",
    ",": "c",
    "=": "e",
    "#": "h",
    "*": "a",
    " ": "p",
    "[": "b",
    "]": "k",
    "/": "q",
    ">": "g",
    "<": "t",
    "?": "w",
}
_ESCAPE_DECODING: dict[str, str] = {code: char for char, code in _ESCAPE_CODES.items()}
_HEX_OPEN = "U"
_HEX_CLOSE = "Z"
_HEX_DIGITS = frozenset("0123456789ABCDEF")


def _word_char(char: str) -> bool:
    """Test whether an identifier character can be copied as written.

    Parameters
    ----------
    char : str
        The character in the source name.

    Returns
    -------
    bool
        Whether the character is an ASCII letter or digit.
    """
    return char.isascii() and char.isalnum()


def _escape(run: str) -> str:
    """Encode a run of punctuation or non-ASCII characters.

    Parameters
    ----------
    run : str
        The contiguous source characters to encode.

    Returns
    -------
    str
        The escape delimiters and the code for each character between them.
    """
    codes: list[str] = []
    for char in run:
        code = _ESCAPE_CODES.get(char)
        codes.append(
            code if code is not None else f"{_HEX_OPEN}{ord(char):X}{_HEX_CLOSE}"
        )
    return TARGET_ESCAPE + "".join(codes) + TARGET_ESCAPE


def target_identifier(name: str) -> str:
    """Spell a qualified name as a plain identifier, injectively.

    Transpile targets and PyTorch module names admit only
    ``[A-Za-z_][A-Za-z0-9_]*``. A name is read as alternating runs of ASCII
    letters and digits, kept as they are, and maximal runs of every other
    character, each spelled by where it stands and what it holds:

    * between two letter-or-digit runs, a single ``_`` stays ``_``, a
      ``.`` is ``__``, a ``:`` is ``___``, and a ``$`` is ``____``;
    * at the start or the end of the name, a run of one to three
      underscores stays as written;
    * any other run is escaped: ``_____`` (five underscores), one code per
      character (``u`` for ``_``, ``d`` for ``.``, ``m`` for ``:``, ``s``
      for ``$``, ``l`` and ``r`` for the parentheses, ``c`` for ``,``,
      ``e`` for ``=``, ``h`` for ``#``, ``a`` for ``*``, ``p`` for a
      space, ``b`` and ``k`` for the brackets, ``q`` for ``/``, ``g`` and
      ``t`` for ``>`` and ``<``, ``w`` for ``?``, and ``U<hex>Z`` for any other character),
      and ``_____`` again.

    Every underscore run of the result therefore has a length that says
    what it is, so `source_name` reads the name back and two distinct names
    never share a spelling. A one-module program keeps its readable
    spellings: ``G.Item`` is ``G__Item``, ``lib.arith:shift`` is
    ``lib__arith___shift``, and ``theta$z`` is ``theta____z``.

    Parameters
    ----------
    name : str
        A flat-program name, a site address, or any other qualified name.

    Returns
    -------
    str
        The identifier spelling.

    Raises
    ------
    ValueError
        If ``name`` is empty or starts with a digit, which no qualified
        name does.
    """
    if not name:
        raise ValueError("an empty name has no target spelling")
    if name[0].isascii() and name[0].isdigit():
        raise ValueError(f"{name!r} starts with a digit and is not a qualified name")
    spelled: list[str] = []
    index = 0
    while index < len(name):
        end = index
        if _word_char(name[index]):
            while end < len(name) and _word_char(name[end]):
                end += 1
            spelled.append(name[index:end])
            index = end
            continue
        while end < len(name) and not _word_char(name[end]):
            end += 1
        run = name[index:end]
        edge = index == 0 or end == len(name)
        if edge and set(run) == {"_"} and len(run) <= 3:
            spelled.append(run)
        elif not edge and run in _SHORT_RUNS:
            spelled.append(_SHORT_RUNS[run])
        else:
            spelled.append(_escape(run))
        index = end
    return "".join(spelled)


def _decode_escape(identifier: str, start: int) -> tuple[str, int]:
    """Read one encoded run of a target identifier.

    Parameters
    ----------
    identifier : str
        The encoded identifier.
    start : int
        The position immediately after the opening delimiter.

    Returns
    -------
    tuple[str, int]
        The decoded run and the position after the closing delimiter.

    Raises
    ------
    ValueError
        If the run has no content or closing delimiter, or a code is invalid.
    """
    close = identifier.find(TARGET_ESCAPE, start)
    if close <= start:
        raise ValueError(f"{identifier!r} has an unterminated or empty escape")
    content = identifier[start:close]
    decoded: list[str] = []
    position = 0
    while position < len(content):
        code = content[position]
        if code == _HEX_OPEN:
            stop = content.find(_HEX_CLOSE, position + 1)
            digits = content[position + 1 : stop] if stop > 0 else ""
            if not digits or not set(digits) <= _HEX_DIGITS:
                raise ValueError(f"{identifier!r} has a malformed character code")
            decoded.append(chr(int(digits, 16)))
            position = stop + 1
            continue
        char = _ESCAPE_DECODING.get(code)
        if char is None:
            raise ValueError(f"{identifier!r} has an unknown escape code {code!r}")
        decoded.append(char)
        position += 1
    return "".join(decoded), close + len(TARGET_ESCAPE)


def source_name(identifier: str) -> str:
    """Read a target identifier back as the qualified name it spells.

    The inverse of `target_identifier`: ``source_name(target_identifier(n))``
    is ``n`` for every name ``n`` it accepts.

    Parameters
    ----------
    identifier : str
        An identifier `target_identifier` produced.

    Returns
    -------
    str
        The qualified name.

    Raises
    ------
    ValueError
        If ``identifier`` is not a spelling `target_identifier` produces.
    """
    if not identifier:
        raise ValueError("an empty identifier spells no name")
    decoded: list[str] = []
    index = 0
    while index < len(identifier):
        char = identifier[index]
        if _word_char(char):
            decoded.append(char)
            index += 1
            continue
        if char != "_":
            raise ValueError(f"{identifier!r} is not a target identifier")
        end = index
        while end < len(identifier) and identifier[end] == "_":
            end += 1
        length = end - index
        if length == len(TARGET_ESCAPE):
            text, index = _decode_escape(identifier, end)
            if index < len(identifier) and identifier[index] == "_":
                raise ValueError(f"{identifier!r} continues an escape with '_'")
            decoded.append(text)
            continue
        if length > len(TARGET_ESCAPE):
            raise ValueError(f"{identifier!r} has a run of {length} underscores")
        if index == 0 or end == len(identifier):
            if length > 3:
                raise ValueError(f"{identifier!r} has an edge run of {length}")
            decoded.append("_" * length)
        else:
            decoded.append(_SHORT_DECODING[length])
        index = end
    return "".join(decoded)


def target_names(names: Iterable[str]) -> dict[str, str]:
    """The reverse map from target identifiers to the names they spell.

    Parameters
    ----------
    names : Iterable[str]
        Qualified names one rendering spells.

    Returns
    -------
    dict[str, str]
        Each name's `target_identifier` mapped to the name, sorted by
        identifier. The map is a bijection because the spelling is
        injective.
    """
    spelled = {target_identifier(name): name for name in set(names)}
    return dict(sorted(spelled.items()))


__all__ = [
    "HIDDEN_MARK",
    "MEMBER_SEPARATOR",
    "MODULE_SEPARATOR",
    "TARGET_DRAW_SEPARATOR",
    "TARGET_ESCAPE",
    "TARGET_MEMBER_SEPARATOR",
    "TARGET_MODULE_SEPARATOR",
    "ValueReading",
    "deduction_of",
    "is_generated_by",
    "is_hidden_name",
    "is_member_of",
    "local_segment",
    "hidden_member",
    "hidden_member_name",
    "member_name",
    "quoted_member_name",
    "shown_names",
    "split_member",
    "unquote_member",
    "value_reading",
    "member_path",
    "member_prefix",
    "module_qualified",
    "source_name",
    "source_spelling",
    "split_module",
    "target_identifier",
    "target_names",
]
