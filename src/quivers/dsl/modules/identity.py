"""Module paths and module identities.

A ``.qvr`` file is a module, and its *path* follows the directory layout
below a search root: ``syntax/lambda.qvr`` is ``syntax.lambda``. A module's
*identity* says which module it is. A source module is identified by its
path; parameterized modules and filled holes extend the identity with how
they were instantiated, as further variants of `ModuleIdentity`. Two
references to one identity are one module, so a module reached along two
import paths contributes its declarations once.
"""

from __future__ import annotations

import re
from typing import Literal

import didactic.api as dx

from quivers.qiec.names import module_qualified

_SEGMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

ROOT_MODULE_NAME = "main"
"""The path of a root module given as source text rather than a file."""


def parse_module_path(text: str) -> tuple[str, ...]:
    """Split a dotted module path into its segments.

    Parameters
    ----------
    text : str
        A dotted path such as ``syntax.lambda``.

    Returns
    -------
    tuple[str, ...]
        The segments.

    Raises
    ------
    ValueError
        If a segment is not an identifier.
    """
    segments = tuple(text.split("."))
    for segment in segments:
        if not _SEGMENT.fullmatch(segment):
            raise ValueError(f"{text!r} is not a module path")
    return segments


class ModuleIdentity(dx.TaggedUnion, discriminator="kind"):
    """Which module a module is.

    Each variant names one way a module comes to exist. `module_display`
    renders any of them for diagnostics and for the module prefix of the
    flat names its declarations get.
    """


class SourceModule(ModuleIdentity):
    """A module given by a source file (or source text).

    Attributes
    ----------
    path : tuple[str, ...]
        The module path's segments.
    """

    path: tuple[str, ...]
    kind: Literal["source_module"] = "source_module"


HOLE_MARK = "?"
"""Marks the display of a hole, so ``?Worlds`` never names a source module."""


class HoleModule(ModuleIdentity):
    """An unfilled hole of a package (``hole Worlds : WorldModel``).

    Modules import a hole by its path like any module and are checked
    against its signature; linking fills it, and a module that depends on
    holes is then identified by the fillings it is linked with.

    Attributes
    ----------
    path : tuple[str, ...]
        The hole's module path's segments.
    """

    path: tuple[str, ...]
    kind: Literal["hole_module"] = "hole_module"


def module_display(identity: ModuleIdentity) -> str:
    """A module identity as people read it.

    Parameters
    ----------
    identity : ModuleIdentity
        The identity.

    Returns
    -------
    str
        The dotted module path for a source module; ``?`` and the path for
        a hole.

    Raises
    ------
    TypeError
        If ``identity`` is a variant this function does not render.
    """
    if isinstance(identity, SourceModule):
        return ".".join(identity.path)
    if isinstance(identity, HoleModule):
        return HOLE_MARK + ".".join(identity.path)
    raise TypeError(f"no display for module identity {type(identity).__name__}")


def flat_name(identity: ModuleIdentity, name: str) -> str:
    """The flat-program name of one of a module's declarations.

    Parameters
    ----------
    identity : ModuleIdentity
        The declaring module.
    name : str
        The declaration's name in the module, possibly a generated member
        such as ``G.Item``.

    Returns
    -------
    str
        ``display:name``.
    """
    return module_qualified(module_display(identity), name)


def source_module(text: str) -> SourceModule:
    """The identity of the source module with a dotted path.

    Parameters
    ----------
    text : str
        The dotted path.

    Returns
    -------
    SourceModule
        Its identity.

    Raises
    ------
    ValueError
        If ``text`` is not a module path.
    """
    return SourceModule(path=parse_module_path(text))


__all__ = [
    "HOLE_MARK",
    "HoleModule",
    "ModuleIdentity",
    "flat_name",
    "module_display",
    "ROOT_MODULE_NAME",
    "SourceModule",
    "parse_module_path",
    "source_module",
]
