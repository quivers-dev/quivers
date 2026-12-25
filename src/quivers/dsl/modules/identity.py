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


class StatedSignature(ModuleIdentity):
    """The source a theory or a view into a signature states as a signature.

    It holds the declaration of one signature, which the program names by
    the theory or the view (`quivers.dsl.modules.theory_signatures`).

    Attributes
    ----------
    declaration : ModuleIdentity
        The theory or the view, as a name declared in a module.
    """

    declaration: ModuleIdentity
    kind: Literal["stated_signature"] = "stated_signature"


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


class NestedModule(ModuleIdentity):
    """A module, signature, or computation template declared inside a module.

    Attributes
    ----------
    parent : ModuleIdentity
        The declaring module.
    name : str
        The declared name.
    """

    parent: ModuleIdentity
    name: str
    kind: Literal["nested_module"] = "nested_module"


class ParameterModule(ModuleIdentity):
    """A functor's (or a template's) module parameter, known by its signature.

    Generic code names its parameter's items through this identity; an
    application substitutes the argument for it, and the generic check
    gives its abstract items fresh declarations.

    Attributes
    ----------
    functor : ModuleIdentity
        The functor or template.
    name : str
        The parameter's name.
    """

    functor: ModuleIdentity
    name: str
    kind: Literal["parameter_module"] = "parameter_module"


class ModuleArgument(dx.Model):
    """One argument of a functor application.

    Attributes
    ----------
    parameter : str
        The parameter it instantiates.
    module : ModuleIdentity
        The argument.
    """

    parameter: str
    module: ModuleIdentity


class AppliedModule(ModuleIdentity):
    """A functor applied to its arguments.

    An applicative application is identified by the functor and the
    arguments alone, so ``F(X)`` written twice is one module. A generative
    one also carries the application it came from, so each application is
    a module of its own.

    Attributes
    ----------
    functor : ModuleIdentity
        The functor or template.
    arguments : tuple[ModuleArgument, ...]
        The arguments, in parameter order.
    instance : str
        Empty for an applicative application; for a generative one, the
        application site that makes it distinct.
    """

    functor: ModuleIdentity
    arguments: tuple[ModuleArgument, ...] = ()
    instance: str = ""
    kind: Literal["applied_module"] = "applied_module"


class SealedModule(ModuleIdentity):
    """A module sealed by a signature: ``M :> S``.

    Sealing hides what the signature leaves abstract, so each sealing is a
    module of its own, distinct from the sealed module and from every other
    sealing of it.

    Attributes
    ----------
    module : ModuleIdentity
        The sealed module.
    signature : str
        The signature, as `module_display` renders its declaring module and
        name.
    instance : str
        The sealing site.
    """

    module: ModuleIdentity
    signature: str
    instance: str
    kind: Literal["sealed_module"] = "sealed_module"


def module_display(identity: ModuleIdentity) -> str:
    """A module identity as people read it.

    A nested module extends its parent's display with its name, an
    application is ``F(A,B)`` (with ``#site`` when generative), a
    functor's parameter is ``F#W``, and a sealing is ``(M:>S)#site``. A
    site is a dotted display too, so a module nested in a generative
    application or a sealing extends the parenthesized parent,
    ``((M:>S)#site).Inner``; the rendering is injective.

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
    if isinstance(identity, NestedModule):
        parent = module_display(identity.parent)
        if isinstance(identity.parent, SealedModule) or (
            isinstance(identity.parent, AppliedModule) and identity.parent.instance
        ):
            return f"({parent}).{identity.name}"
        return f"{parent}.{identity.name}"
    if isinstance(identity, ParameterModule):
        return f"{module_display(identity.functor)}#{identity.name}"
    if isinstance(identity, AppliedModule):
        arguments = ",".join(module_display(item.module) for item in identity.arguments)
        rendered = f"{module_display(identity.functor)}({arguments})"
        return f"{rendered}#{identity.instance}" if identity.instance else rendered
    if isinstance(identity, SealedModule):
        return (
            f"({module_display(identity.module)}:>{identity.signature})"
            f"#{identity.instance}"
        )
    if isinstance(identity, StatedSignature):
        return module_display(identity.declaration)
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
    "AppliedModule",
    "ModuleArgument",
    "NestedModule",
    "ParameterModule",
    "SealedModule",
    "HOLE_MARK",
    "HoleModule",
    "ModuleIdentity",
    "flat_name",
    "module_display",
    "ROOT_MODULE_NAME",
    "SourceModule",
    "StatedSignature",
    "parse_module_path",
    "source_module",
]
