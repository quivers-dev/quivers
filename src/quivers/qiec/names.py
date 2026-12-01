"""Qualified names of declarations and of the declarations they generate.

A QVR declaration may generate further declarations: a ``deduction G``
generates its item family ``G.Item``, its run computation ``G.run``, and,
for a selector ``read_goal``, the outcome family ``G.read_goal.Outcomes``.
A generated declaration is named by its parent's name followed by a dotted
member path, so source names it the way it names any qualified declaration
and the name records which declaration it came from.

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

MEMBER_SEPARATOR = "."
"""Separates a declaration's name from the member path of what it generates."""

MODULE_SEPARATOR = ":"
"""Separates a module path from a declaration name in a flat program."""

_SEGMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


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
        If no member is given, the parent is empty, or a member is not a
        single identifier segment.
    """
    if not parent:
        raise ValueError("a generated name needs a non-empty parent name")
    if not members:
        raise ValueError(f"a generated name below {parent!r} needs a member")
    for member in members:
        if not _SEGMENT.fullmatch(member):
            raise ValueError(
                f"member {member!r} of {parent!r} is not an identifier segment"
            )
    return MEMBER_SEPARATOR.join((parent, *members))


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
        and the name within the module.
    """
    module, separator, local = name.partition(MODULE_SEPARATOR)
    if not separator:
        return None, name
    return module, local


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
"""How identifier-restricted consumers spell ``.``."""

TARGET_MODULE_SEPARATOR = "___"
"""How identifier-restricted consumers spell ``:``."""


def target_identifier(name: str) -> str:
    """Spell a qualified name as a plain identifier.

    Transpile targets and PyTorch module names admit only
    ``[A-Za-z_][A-Za-z0-9_]*``. A member separator is spelled with two
    underscores and a module separator with three, so a single-module
    program spells its generated names as plain ``G__Item``. Distinct
    qualified names can still spell the same identifier when a declared
    name itself contains a run of underscores; `check_target_identifiers`
    refuses such a collision rather than conflating the two names.

    Parameters
    ----------
    name : str
        A flat-program name.

    Returns
    -------
    str
        The identifier spelling.
    """
    return name.replace(MODULE_SEPARATOR, TARGET_MODULE_SEPARATOR).replace(
        MEMBER_SEPARATOR, TARGET_MEMBER_SEPARATOR
    )


def check_target_identifiers(names: tuple[str, ...] | list[str] | set[str]) -> None:
    """Refuse two names that spell the same target identifier.

    Parameters
    ----------
    names : tuple[str, ...] | list[str] | set[str]
        The flat-program names one target renders.

    Raises
    ------
    ValueError
        Naming both declarations when two distinct names share a spelling.
    """
    seen: dict[str, str] = {}
    for name in sorted(set(names)):
        spelled = target_identifier(name)
        other = seen.get(spelled)
        if other is not None and other != name:
            raise ValueError(
                f"declarations {source_spelling(other)!r} and "
                f"{source_spelling(name)!r} both spell the target identifier "
                f"{spelled!r}; rename one of them"
            )
        seen[spelled] = name


__all__ = [
    "MEMBER_SEPARATOR",
    "MODULE_SEPARATOR",
    "TARGET_MEMBER_SEPARATOR",
    "TARGET_MODULE_SEPARATOR",
    "check_target_identifiers",
    "is_member_of",
    "local_segment",
    "member_name",
    "member_path",
    "member_prefix",
    "module_qualified",
    "source_spelling",
    "split_module",
    "target_identifier",
]
