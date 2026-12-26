"""Parse-tree walkers for the lexical parts of a deduction body.

A deduction body may hold ``categories``, ``semantics``, ``template``,
``lexical rule``, and ``refines`` lines and atoms with features; a lexicon
entry's category may be a ``∀`` schema. These walkers read them into the
nodes of `quivers.dsl.ast_nodes.lexical`.
"""

from __future__ import annotations

from collections.abc import Callable

import didactic.api as dx

from quivers.dsl.ast_nodes._shared import OptionEntry
from quivers.dsl.ast_nodes.declarations import LexiconCategoryPolymorphic
from quivers.dsl.ast_nodes.lexical import (
    AtomFeature,
    AtomFeatures,
    CategoryBinder,
    CategorySetDecl,
    LexicalRuleDecl,
    LexicalTemplate,
    SemanticClause,
    SemanticsDecl,
)
from quivers.dsl.parser._helpers import _required_text
from quivers.dsl.parser._registry import ParseError, _Tree
from quivers.dsl.parser.expressions import _walk_let_arith, _walk_type
from quivers.dsl.parser.rule_patterns import walk_rule_pattern

type PragmaWalker = Callable[[_Tree, str | None], tuple[OptionEntry, ...]]
"""Walks a ``lexicon_pragma`` field into its option entries."""


class LexicalBody(dx.Model):
    """The lexical parts of one deduction body.

    Parameters
    ----------
    atoms
        Every declared atom, a featured one by its name.
    features
        The atoms declared with features.
    category_sets
        The ``categories`` lines.
    semantics
        The ``semantics`` block, if any.
    templates
        The ``template`` lines.
    lexical_rules
        The ``lexical rule`` lines.
    refines
        The deduction a ``refines`` line names, or empty.
    """

    atoms: tuple[str, ...] = ()
    features: tuple[AtomFeatures, ...] = ()
    category_sets: tuple[CategorySetDecl, ...] = ()
    semantics: SemanticsDecl | None = None
    templates: tuple[LexicalTemplate, ...] = ()
    lexical_rules: tuple[LexicalRuleDecl, ...] = ()
    refines: str = ""


def walk_lexical_body(t: _Tree, vid: str, *, pragma: PragmaWalker) -> LexicalBody:
    """Walk the lexical lines of a deduction body.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``deduction_decl`` vertex.
    pragma : PragmaWalker
        Walks a ``lexicon_pragma``.

    Returns
    -------
    LexicalBody
        The parts, in source order.

    Raises
    ------
    ParseError
        If a line is malformed, a deduction has two ``semantics`` blocks
        or two ``refines`` lines, or a lexical rule has other than one
        premise.
    """
    atoms: list[str] = []
    features: list[AtomFeatures] = []
    sets: list[CategorySetDecl] = []
    semantics: SemanticsDecl | None = None
    templates: list[LexicalTemplate] = []
    lexical_rules: list[LexicalRuleDecl] = []
    refines = ""
    for child in t.positional(vid):
        kind = t.kind(child)
        line, col = t.line_col(child)
        if kind == "deduction_atoms":
            sort = t.field(child, "sort")
            if sort and t.text(sort) != "Item":
                continue
            for item in t.fields(child, "atoms"):
                if t.kind(item) == "atom_features":
                    featured = _walk_atom_features(t, item)
                    atoms.append(featured.atom)
                    features.append(featured)
                else:
                    atoms.append(t.text(item))
        elif kind == "deduction_category_set":
            sets.append(
                CategorySetDecl(
                    name=_required_text(t, t.field(child, "name"), child, "name"),
                    members=tuple(
                        _walk_type(t, member) for member in t.fields(child, "members")
                    ),
                    line=line,
                    col=col,
                )
            )
        elif kind == "deduction_semantics":
            if semantics is not None:
                raise ParseError(
                    f"line {line}, col {col}: a deduction has one semantics block"
                )
            semantics = SemanticsDecl(
                judgment=_required_text(
                    t, t.field(child, "judgment"), child, "judgment"
                ),
                clauses=tuple(
                    _walk_semantic_clause(t, clause)
                    for clause in t.fields(child, "clauses")
                ),
                line=line,
                col=col,
            )
        elif kind == "deduction_template":
            templates.append(_walk_template(t, child, pragma))
        elif kind == "deduction_lexical_rule":
            rule = t.field(child, "rule")
            if rule is None:
                raise ParseError(f"deduction_lexical_rule missing rule at {child}")
            lexical_rules.append(_walk_lexical_rule(t, rule, pragma))
        elif kind == "deduction_refines":
            if refines:
                raise ParseError(
                    f"line {line}, col {col}: a deduction refines one deduction"
                )
            refines = _required_text(t, t.field(child, "base"), child, "base")
    return LexicalBody(
        atoms=tuple(atoms),
        features=tuple(features),
        category_sets=tuple(sets),
        semantics=semantics,
        templates=tuple(templates),
        lexical_rules=tuple(lexical_rules),
        refines=refines,
    )


def walk_polymorphic_category(t: _Tree, vid: str) -> LexiconCategoryPolymorphic:
    """Walk a ``∀ X in S, ... . C`` category.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``lexicon_polymorphic_category`` vertex.

    Returns
    -------
    LexiconCategoryPolymorphic
        The category schema.

    Raises
    ------
    ParseError
        If the schema has no category.
    """
    category = t.field(vid, "category")
    if category is None:
        raise ParseError(f"lexicon_polymorphic_category missing category at {vid}")
    return LexiconCategoryPolymorphic(
        binders=_walk_binders(t, vid),
        category=walk_rule_pattern(t, category),
    )


def _walk_binders(t: _Tree, vid: str) -> tuple[CategoryBinder, ...]:
    """Walk the ``X in S`` binders of a category schema.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The schema vertex.

    Returns
    -------
    tuple[CategoryBinder, ...]
        The binders, in order.
    """
    binders: list[CategoryBinder] = []
    for binder in t.fields(vid, "binders"):
        line, col = t.line_col(binder)
        binders.append(
            CategoryBinder(
                name=_required_text(t, t.field(binder, "name"), binder, "name"),
                set_name=_required_text(t, t.field(binder, "set"), binder, "set"),
                line=line,
                col=col,
            )
        )
    return tuple(binders)


def _walk_atom_features(t: _Tree, vid: str) -> AtomFeatures:
    """Walk ``NP[num : Num, Person]``.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``atom_features`` vertex.

    Returns
    -------
    AtomFeatures
        The atom and its features.
    """
    line, col = t.line_col(vid)
    features: list[AtomFeature] = []
    for feature in t.fields(vid, "features"):
        fline, fcol = t.line_col(feature)
        name = t.field(feature, "name")
        features.append(
            AtomFeature(
                name=t.text(name) if name is not None else "",
                set_name=_required_text(t, t.field(feature, "set"), feature, "set"),
                line=fline,
                col=fcol,
            )
        )
    return AtomFeatures(
        atom=_required_text(t, t.field(vid, "name"), vid, "name"),
        features=tuple(features),
        line=line,
        col=col,
    )


def _walk_semantic_clause(t: _Tree, vid: str) -> SemanticClause:
    """Walk one ``category => type`` line.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``semantic_clause`` vertex.

    Returns
    -------
    SemanticClause
        The clause.

    Raises
    ------
    ParseError
        If a side is missing.
    """
    category = t.field(vid, "category")
    type_expr = t.field(vid, "type")
    if category is None or type_expr is None:
        raise ParseError(f"semantic_clause malformed at {vid}")
    line, col = t.line_col(vid)
    return SemanticClause(
        category=walk_rule_pattern(t, category),
        type_expr=_walk_type(t, type_expr),
        line=line,
        col=col,
    )


def _walk_template(t: _Tree, vid: str, pragma: PragmaWalker) -> LexicalTemplate:
    """Walk a ``template name(p) : category = meaning`` line.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``deduction_template`` vertex.
    pragma : PragmaWalker
        Walks the line's pragma.

    Returns
    -------
    LexicalTemplate
        The template.

    Raises
    ------
    ParseError
        If the category is ``*`` or a set of atoms, which name no one
        category, or the meaning is missing.
    """
    line, col = t.line_col(vid)
    category = t.field(vid, "category")
    lf = t.field(vid, "lf")
    if category is None or lf is None:
        raise ParseError(
            f"line {line}, col {col}: a template has a category and a meaning; "
            "`*` and a set of atoms name no single category"
        )
    if t.kind(category) == "enum_set_literal":
        raise ParseError(
            f"line {line}, col {col}: a template has one category, not a set of atoms"
        )
    binders: tuple[CategoryBinder, ...] = ()
    if t.kind(category) == "lexicon_polymorphic_category":
        schema = walk_polymorphic_category(t, category)
        binders, written = schema.binders, schema.category
    else:
        written = walk_rule_pattern(t, category)
    return LexicalTemplate(
        name=_required_text(t, t.field(vid, "name"), vid, "name"),
        parameter=_required_text(t, t.field(vid, "parameter"), vid, "parameter"),
        binders=binders,
        category=written,
        lf=_walk_let_arith(t, lf),
        options=pragma(t, t.field(vid, "pragma")),
        line=line,
        col=col,
    )


def _walk_lexical_rule(t: _Tree, vid: str, pragma: PragmaWalker) -> LexicalRuleDecl:
    """Walk the rule of a ``lexical rule`` line.

    Parameters
    ----------
    t : _Tree
        The parse tree.
    vid : str
        The ``deduction_rule`` vertex.
    pragma : PragmaWalker
        Walks the rule's pragma.

    Returns
    -------
    LexicalRuleDecl
        The lexical rule.

    Raises
    ------
    ParseError
        If the rule has other than one premise, or schema parameters.
    """
    line, col = t.line_col(vid)
    name = _required_text(t, t.field(vid, "name"), vid, "name")
    premises = t.fields(vid, "premises")
    conclusion = t.field(vid, "conclusion")
    if len(premises) != 1 or conclusion is None:
        raise ParseError(
            f"line {line}, col {col}: lexical rule {name!r} has one premise, the "
            f"lexical item it applies to, not {len(premises)}"
        )
    if t.field(vid, "parameters") is not None:
        raise ParseError(
            f"line {line}, col {col}: lexical rule {name!r} takes no schema parameters"
        )
    return LexicalRuleDecl(
        name=name,
        premise=walk_rule_pattern(t, premises[0]),
        conclusion=walk_rule_pattern(t, conclusion),
        options=pragma(t, t.field(vid, "pragma")),
        line=line,
        col=col,
    )


__all__ = [
    "LexicalBody",
    "walk_lexical_body",
    "walk_polymorphic_category",
]
