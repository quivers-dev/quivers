"""Source AST for the meta phase: meta declarations, assertions, splices, deriving.

A module has two phases. Run-time declarations reach the checked QIEC module;
meta declarations are checked and evaluated by the reference machine while
the module is checked, and never reach run time. These nodes carry the
meta-phase surface; [`quivers.dsl.meta`][quivers.dsl.meta] interprets them.
"""

from __future__ import annotations

from typing import Literal

from quivers.dsl.ast_nodes._shared import Statement
from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.dsl.ast_nodes.modules import ImportDecl
from quivers.dsl.ast_nodes.qiec import (
    DerivingClass,
    QiecComputationDecl,
    QiecFamilyDecl,
    QiecIndexDecl,
    QiecStaticArgument,
)


class MetaDecl(Statement):
    """``meta DECLARATION``: a declaration that exists in the meta phase only.

    Parameters
    ----------
    declaration
        The computation, family, or index sort declared for the meta phase,
        or the import (``meta import M``) whose module is available to the
        meta phase only.
    line
        The 1-based source line of ``meta``, or 0 when unknown.
    col
        The 0-based source column of ``meta``, or 0 when unknown.
    kind
        The discriminator; always ``"meta_decl"``.
    """

    declaration: QiecComputationDecl | QiecFamilyDecl | QiecIndexDecl | ImportDecl
    line: int = 0
    col: int = 0
    kind: Literal["meta_decl"] = "meta_decl"


class StaticAssertDecl(Statement):
    """``static assert VALUE``: a Boolean evaluated while the module is checked.

    Parameters
    ----------
    condition
        The asserted value. Calls of meta computations may occur in it.
    source
        The condition's source text, quoted by a failure diagnostic.
    docs
        The doc comment lines attached to the assertion.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"static_assert_decl"``.
    """

    condition: LetExprNode
    source: str = ""
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["static_assert_decl"] = "static_assert_decl"


class SpliceDecl(Statement):
    """``$generator[static](arguments)``: declarations generated at check time.

    Parameters
    ----------
    generator
        The meta computation called. It returns one quoted declaration
        (``SynDecl``) or a sequence of them (``Seq[SynDecl]``).
    static_arguments
        Its static arguments, in order.
    arguments
        Its value arguments, in order; calls of meta computations may occur
        in them.
    line
        The 1-based source line of ``$``, or 0 when unknown.
    col
        The 0-based source column of ``$``, or 0 when unknown.
    kind
        The discriminator; always ``"splice_decl"``.
    """

    generator: str
    static_arguments: tuple[QiecStaticArgument, ...] = ()
    arguments: tuple[LetExprNode, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["splice_decl"] = "splice_decl"


class DerivingDecl(Statement):
    """``deriving (CLASSES) for FAMILY``: derive classes for a named family.

    The family may be one a declaration generates, such as a deduction's
    item family.

    Parameters
    ----------
    classes
        The classes, in order.
    family
        The family's name.
    shown
        How diagnostics name the family when it is generated under a name
        people do not write, such as a deduction signature's item family
        at one sort instantiation (``std.grammar.ccg.Categorial.Item``);
        empty to name it by ``family``.
    sorts
        The other families the classes are derived for with it, when the
        family is the item family of a many-sorted deduction signature: one
        per declared sort, in order.
    docs
        The doc comment lines attached to the declaration.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"deriving_decl"``.
    """

    classes: tuple[DerivingClass, ...]
    family: str
    shown: str = ""
    sorts: tuple[str, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["deriving_decl"] = "deriving_decl"


META_STATEMENT_TYPES = (MetaDecl, StaticAssertDecl, SpliceDecl, DerivingDecl)
"""The statement classes that belong to the meta phase."""


__all__ = [
    "META_STATEMENT_TYPES",
    "DerivingDecl",
    "MetaDecl",
    "SpliceDecl",
    "StaticAssertDecl",
]
