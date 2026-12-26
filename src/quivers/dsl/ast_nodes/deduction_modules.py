"""Declarations of composable deductions: signatures and lexicon modules.

``deduction signature S`` declares atoms, binders, rules, rule schemata,
and the lexical declarations (category sets, semantics, templates,
lexical rules, featured atoms) with no lexicon: the core that deductions
extend (`DeductionSignatureDecl`). ``lexicon L for S`` declares lexical entries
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
    RuleAssertion,
    RuleInstantiation,
    DeductionFormers,
    SortedAtom,
)
from quivers.dsl.ast_nodes.lexical import (
    AtomFeatures,
    CategorySetDecl,
    LexicalRuleDecl,
    LexicalTemplate,
    SemanticsDecl,
)
from quivers.dsl.ast_nodes.qiec import DerivingClass
from quivers.dsl.ast_nodes.structural import SortDecl


class DeductionSignatureDecl(Statement):
    """``deduction signature NAME``: atoms and rules with no lexicon.

    A signature states every part of a deduction's body but the lexicon
    and a ``refines`` line, and a deduction extending it takes each part.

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
    category_sets
        Its ``categories`` lines.
    semantics
        Its ``semantics`` block, if any.
    templates
        Its ``template`` lines.
    lexical_rules
        Its ``lexical rule`` lines.
    features
        The atoms it declares with features.
    assertions
        Its static assertions, obligations of each deduction extending it.
    sorts
        The sorts of its ``sorts`` block.
    sorted_atoms
        The atoms it declares with a sort other than ``Item``.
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
    category_sets: tuple[CategorySetDecl, ...] = ()
    semantics: SemanticsDecl | None = None
    templates: tuple[LexicalTemplate, ...] = ()
    lexical_rules: tuple[LexicalRuleDecl, ...] = ()
    features: tuple[AtomFeatures, ...] = ()
    assertions: tuple[RuleAssertion, ...] = ()
    formers: tuple[DeductionFormers, ...] = ()
    sorts: tuple[SortDecl, ...] = ()
    sorted_atoms: tuple[SortedAtom, ...] = ()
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
    sorted_atoms
        Those it declares with a sort of the signature other than ``Item``.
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
    sorted_atoms: tuple[SortedAtom, ...] = ()
    entries: tuple[LexiconEntry, ...] = ()
    docs: tuple[str, ...] = ()
    line: int = 0
    col: int = 0
    kind: Literal["lexicon_decl"] = "lexicon_decl"


__all__ = ["DeductionSignatureDecl", "LexiconDecl"]
