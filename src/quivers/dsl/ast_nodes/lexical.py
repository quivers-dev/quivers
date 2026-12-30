"""Parts of a deduction's lexicon beyond single entries.

A deduction may declare category sets (`CategorySetDecl`), the semantic
type of each category (`SemanticsDecl`), named templates for families of
entries (`LexicalTemplate`), and lexical rules (`LexicalRuleDecl`). A
lexicon entry's category may quantify over category sets
(`CategoryBinder`), and a refinement adds features to atoms
(`AtomFeatures`). `quivers.dsl.lexical` expands every one of these into
ordinary atoms, rules, and entries before any engine reads the deduction.
"""

from __future__ import annotations


from quivers._values import SettledModel
from quivers.dsl.ast_nodes._shared import OptionEntry
from quivers.dsl.ast_nodes.let_expressions import LetExprNode
from quivers.dsl.ast_nodes.objects import ObjectExpr


class CategorySetDecl(SettledModel):
    """``categories Conj = S, N, Bwd(Conj, Arg)``: a regular set of categories.

    The set is the least one holding every member, where a member names
    the set itself or another declared set at the positions it may take
    any of that set's elements.

    Parameters
    ----------
    name
        The set.
    members
        The members, each a category whose atoms may name declared sets.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    name: str
    members: tuple[ObjectExpr, ...]
    line: int = 0
    col: int = 0


class SemanticClause(SettledModel):
    """``Fwd(A, B) => Arr(B, A)``: the semantic type of a category shape.

    Parameters
    ----------
    category
        The category pattern; names that are not atoms are variables.
    type_expr
        The semantic type, a term of the typing judgment's syntax over the
        pattern's variables, each standing for its category's type.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    category: ObjectExpr
    type_expr: ObjectExpr
    line: int = 0
    col: int = 0


class SemanticsDecl(SettledModel):
    """``semantics Ty``: the semantic types of the deduction's categories.

    Parameters
    ----------
    judgment
        The typing judgment every lexical meaning is checked against,
        ``Ty(ctx, term, type)``.
    clauses
        One clause per category shape, tried in order.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    judgment: str
    clauses: tuple[SemanticClause, ...]
    line: int = 0
    col: int = 0


class CategoryBinder(SettledModel):
    """``X in Conj``: a category variable and the set it ranges over.

    Parameters
    ----------
    name
        The variable.
    set_name
        The declared category set.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    name: str
    set_name: str
    line: int = 0
    col: int = 0


class LexicalTemplate(SettledModel):
    """``template noun(p) : N = Lam(x, App(p, x))``: a family of entries.

    An entry whose category names the template takes the template's
    category and its meaning at the entry's own meaning.

    Parameters
    ----------
    name
        The template.
    parameter
        The name the template's meaning abstracts over.
    binders
        The category variables of a polymorphic template.
    category
        The category.
    lf
        The meaning, over ``parameter``.
    options
        The template's pragma, shared by every entry it makes.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    name: str
    parameter: str
    category: ObjectExpr
    lf: LetExprNode
    binders: tuple[CategoryBinder, ...] = ()
    options: tuple[OptionEntry, ...] = ()
    line: int = 0
    col: int = 0


class LexicalRuleDecl(SettledModel):
    """``lexical rule r : premise |- conclusion``: a rule over lexical items.

    Parameters
    ----------
    name
        The rule.
    premise
        The lexical item it applies to.
    conclusion
        The lexical item it derives, over the same span.
    options
        Its pragma: ``learnable``, ``mode`` (``compile`` or ``chart``),
        and ``bound`` (how many lexical rules a compiled entry may chain).
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    name: str
    premise: ObjectExpr
    conclusion: ObjectExpr
    options: tuple[OptionEntry, ...] = ()
    line: int = 0
    col: int = 0


class AtomFeature(SettledModel):
    """``num : Num``: one feature of an atom and the set its values range over.

    Parameters
    ----------
    name
        The feature's name, or empty when unnamed.
    set_name
        The category set of its values.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    set_name: str
    name: str = ""
    line: int = 0
    col: int = 0


class AtomFeatures(SettledModel):
    """``NP[num : Num]``: an atom declared with features.

    Parameters
    ----------
    atom
        The atom.
    features
        Its features, in order.
    line
        The 1-based source line, or 0 when unknown.
    col
        The 0-based source column, or 0 when unknown.
    """

    atom: str
    features: tuple[AtomFeature, ...]
    line: int = 0
    col: int = 0


class FixedBinding(SettledModel):
    """A variable of a rule bound once, when the rule is written.

    Parameters
    ----------
    name
        The variable of the source rule.
    value
        The category or meaning it is bound to.
    """

    name: str
    value: ObjectExpr


class AtomImage(SettledModel):
    """An atom of a refinement and the base atom it forgets to.

    Parameters
    ----------
    atom
        The refinement's atom, such as ``NP__sg``.
    image
        The base atom, such as ``NP``.
    """

    atom: str
    image: str


class SpecializedWeight(SettledModel):
    """The learned weight of another rule a rule reads.

    A rule specialized to a lazily instantiated entry reads its source
    rule's learned weight on the source's own bindings: those the
    specialized rule matches, and those the specialization fixed. A rule a
    refinement inherits from its base reads the base rule's learned weight
    on the forgetful images of its bindings, so the two deductions share
    the rule's parameters.

    Parameters
    ----------
    rule
        The source rule.
    bindings
        The source rule's variables the specialization fixed.
    deduction
        The deduction the source rule belongs to, when it is the base of a
        refinement; empty for the rule's own deduction.
    images
        The forgetful map on atoms, for a base rule: every binding is read
        through it.
    entries
        For a rule specialized to a lazily instantiated entry, the positions
        in the lexicon of the consumed instances whose weights the rule also
        reads: every one in a grammar normalized per left-hand side, whose
        production weights it reads, and otherwise those of an entry that
        weighs each instance apart, whose weight families it reads; empty
        otherwise.
    """

    rule: str
    bindings: tuple[FixedBinding, ...] = ()
    deduction: str = ""
    images: tuple[AtomImage, ...] = ()
    entries: tuple[int, ...] = ()


__all__ = [
    "AtomFeature",
    "AtomImage",
    "AtomFeatures",
    "CategoryBinder",
    "CategorySetDecl",
    "FixedBinding",
    "LexicalRuleDecl",
    "LexicalTemplate",
    "SemanticClause",
    "SemanticsDecl",
    "SpecializedWeight",
]
