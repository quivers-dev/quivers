"""Declarations of composable deductions: signatures and lexicon modules.

``deduction signature S`` declares atoms, binders, rules, and rule
schemata with no lexicon: the core that deductions extend
(`DeductionSignatureDecl`). ``lexicon L for S`` declares lexical entries
typed against a signature (`LexiconDecl`). Neither runs on its own;
`quivers.dsl.deduction_composition` composes them into the monolithic
deductions that extend and take them.
"""

from __future__ import annotations

from typing import Literal

from quivers.dsl.ast_nodes._shared import OpenedName, Statement
from quivers.dsl.ast_nodes.declarations import LexiconEntry, SequentRule
from quivers.dsl.ast_nodes.deduction_parts import (
    DeductionExtension,
    DeductionItemConstructor,
    RuleInstantiation,
)
from quivers.dsl.ast_nodes.qiec import DerivingClass


class DeductionSignatureDecl(Statement):
    """``deduction signature NAME``: atoms and rules with no lexicon.

    Parameters
    ----------
    name
        The signature's name.
    extends
        The signatures it includes.
    atoms
        The atoms it declares.
    item_constructors
        The explicitly declared constructors of its generated Item family.
    binders
        The binder constructors it declares.
    rules
        Its rules and rule schemata.
    instantiations
        Its ``rules`` lines.
    docs
        The doc comment.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    deriving
        The classes derived for its item family.
    opened
        The bare labels an ``open`` reads as imported constructors.
    kind
        The discriminator; always ``"deduction_signature_decl"``.
    """

    name: str
    extends: tuple[DeductionExtension, ...] = ()
    atoms: tuple[str, ...] = ()
    item_constructors: tuple[DeductionItemConstructor, ...] = ()
    binders: tuple[str, ...] = ()
    rules: tuple[SequentRule, ...] = ()
    instantiations: tuple[RuleInstantiation, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    deriving: tuple[DerivingClass, ...] = ()
    opened: tuple[OpenedName, ...] = ()
    kind: Literal["deduction_signature_decl"] = "deduction_signature_decl"


class LexiconDecl(Statement):
    """``lexicon NAME for S``: lexical entries typed against a signature.

    Parameters
    ----------
    name
        The lexicon module's name.
    signature
        The deduction signature its categories are drawn from.
    atoms
        The logical-form constants it declares.
    entries
        Its entries.
    docs
        The doc comment.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    kind
        The discriminator; always ``"lexicon_decl"``.
    """

    name: str
    signature: str
    atoms: tuple[str, ...] = ()
    entries: tuple[LexiconEntry, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["lexicon_decl"] = "lexicon_decl"


__all__ = ["DeductionSignatureDecl", "LexiconDecl"]
