"""Refinements: deductions that add features to the atoms of a base.

``refines Base`` makes a deduction an ornament of ``Base``'s item family
[@dagand2014transporting]: it declares features on some of the base's
atoms (``atoms NP[num : Num]``), so each refined category is a base
category with feature values, and the refined deduction's rules and
lexicon are those of the base written over refined categories. The
erasure of the ornament, the *forgetful map*, sends ``NP__sg`` (``NP[sg]``) to ``NP``
and every other symbol to itself.

A refinement inherits every part of the base it does not restate: rules,
entries, templates, lexical rules, category sets, and semantics. A base
rule or entry that mentions an atom the refinement gives features is
inherited only when restated, since its features are not determined; a
rule is restated by declaring one of the same name. The compiler checks
the restriction: the forgetful image of every rule of the refined
deduction is an instance of a rule of the base, and the image of every
lexical entry is an entry of the base, so the image of every refined
derivation is a base derivation and the refined grammar's language is a
subset of the base's.

The forgetful map is generated on items, as the derived instance
``R.Item.forget`` (class ``Forget`` of the meta library), and on host
derivations, as `Refinement.forget_derivation`. Functions over the base's
items transport along it: every class the base derives for its item family
is derived for the refinement's, a signature morphism (``Quote``,
``Include``) by Dagand and McBride's transport, which keeps the base's
algebra and recurs over the refined family, and a module test states that
the transported reification agrees with the base's after forgetting.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.ast_nodes import (
    DeductionDecl,
    LetExprCall,
    LetExprVar,
    LexiconEntry,
    ObjectExpr,
    QiecComputationDecl,
    QiecConstructorPattern,
    QiecNamePattern,
    QiecOrPattern,
    QiecPattern,
    QiecTypeName,
    SequentRule,
)
from quivers.dsl.ast_nodes.deduction_parts import LABEL_SEPARATOR
from quivers.dsl.ast_nodes.lexical import CategoryBinder
from quivers.dsl.emit import static_argument_to_source
from quivers.dsl.structure_terms import rename_identifiers
from quivers.dsl.lexical.errors import LexicalError
from quivers.qiec.names import member_name
from quivers.dsl.lexical.terms import (
    Node,
    Term,
    Variable,
    from_meaning,
    from_object,
    match,
    render,
)


class Derivation(ValueModel):
    """A derivation read off a chart: an item, its rule, its premises.

    Parameters
    ----------
    item
        The item derived, in the chart's representation. It may be any
        hashable host value and is compared by identity.
    rule
        The rule applied, or empty for a lexical axiom.
    premises
        The derivations of its premises, in order.
    """

    item: Hashable = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    rule: str = ""
    premises: tuple[Derivation, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )


class Refinement(ValueModel):
    """The forgetful map of one refinement.

    Parameters
    ----------
    name
        The refined deduction.
    base
        The deduction it refines.
    atom_images
        Each atom of the refinement that is not one of the base's, with the
        base atom it forgets to.
    rule_images
        Each rule of the refinement with the base rule it maps to.
    """

    name: str
    base: str
    atom_images: Mapping[str, str] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    rule_images: Mapping[str, str] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def forget(self, term: Term) -> Term:
        """The forgetful image of a category, item, or rule pattern.

        Parameters
        ----------
        term : Term
            A term of the refinement.

        Returns
        -------
        Term
            The base term.
        """
        if isinstance(term, Variable):
            return term
        assert isinstance(term, Node)
        head = self.atom_images.get(term.head, term.head)
        if not term.args:
            return term if head == term.head else Node(head=head)
        return term.with_(head=head, args=tuple(self.forget(a) for a in term.args))

    def forget_item(self, item: Hashable) -> Hashable:
        """The forgetful image of a chart item, as the agenda engine holds it.

        Parameters
        ----------
        item : Hashable
            A refined item: a tuple whose atoms are ``("atom", name)``.

        Returns
        -------
        Hashable
            The base item.
        """
        if not isinstance(item, tuple) or not item:
            return item
        if len(item) == 2 and item[0] == "atom" and isinstance(item[1], str):
            return ("atom", self.atom_images.get(item[1], item[1]))
        head = item[0]
        if isinstance(head, str):
            head = self.atom_images.get(head, head)
        return (head, *(self.forget_item(part) for part in item[1:]))

    def forget_derivation(self, derivation: Derivation) -> Derivation:
        """The forgetful image of a derivation.

        Parameters
        ----------
        derivation : Derivation
            A derivation in the refined deduction's chart.

        Returns
        -------
        Derivation
            Its image: every item forgotten, every rule its base rule.

        Raises
        ------
        LexicalError
            If the derivation applies a rule the refinement does not have.
        """
        rule = derivation.rule
        if rule:
            if rule not in self.rule_images:
                raise LexicalError(
                    f"deduction {self.name!r} has no rule {rule!r} to forget"
                )
            rule = self.rule_images[rule]
        return Derivation(
            item=self.forget_item(derivation.item),
            rule=rule,
            premises=tuple(self.forget_derivation(p) for p in derivation.premises),
        )


def sort_images(refined: DeductionDecl, base: DeductionDecl) -> dict[str, str]:
    """Pair the internal labels of each inherited sort in the two families."""
    return {
        f"{member_name(refined.name, sort.name)}{LABEL_SEPARATOR}{member_name(refined.name, symbol)}": f"{sort.family}{LABEL_SEPARATOR}{member_name(base.name, symbol)}"
        for sort in base.declared_sorts
        for symbol in sort.symbols
    }


def _relabel(base: DeductionDecl, refined: DeductionDecl) -> DeductionDecl:
    """Retarget constructor labels in inherited rule patterns and entries."""
    labels = {target: source for source, target in sort_images(refined, base).items()}
    if not labels:
        return base

    return base.with_(
        rules=tuple(rename_identifiers(rule, labels) for rule in base.rules),
        lexicon=tuple(rename_identifiers(entry, labels) for entry in base.lexicon),
    )


def inherit(
    refined: DeductionDecl,
    base: DeductionDecl,
    featured: frozenset[str],
    is_base_atom: Callable[[str], bool],
) -> DeductionDecl:
    """A refinement with the parts of its base it does not restate.

    Parameters
    ----------
    refined : DeductionDecl
        The refinement as written.
    base : DeductionDecl
        The base as written.
    featured : frozenset[str]
        The atoms the refinement gives features.
    is_base_atom : Callable[[str], bool]
        Whether a name is an atom of the base.

    Returns
    -------
    DeductionDecl
        The refinement with the base's atoms, binders, rules, entries,
        templates, lexical rules, category sets, and semantics it does not
        restate, keeping the refinement's own first. A base part that reads
        a featured atom bare is not inherited, since the refinement gives
        that atom no bare reading: a rule, lexical rule, or category set
        that names one, a template or entry whose category names one, and
        anything that ranges over or names a category set or template that
        is not inherited for that reason.

    Raises
    ------
    LexicalError
        If the base has a part the refinement cannot read: a lexicon file.
    """
    if base.lexicon_from_file is not None:
        raise LexicalError(
            f"deduction {refined.name!r} refines {base.name!r}, whose lexicon is "
            "read from a file; a refinement reads its base's entries",
            refined.line,
            refined.col,
        )
    base = _relabel(base, refined)
    restated_rules = {rule.name for rule in refined.rules}
    rules = [
        *refined.rules,
        *(
            rule
            for rule in base.rules
            if rule.name not in restated_rules
            and not _mentions(
                rule.premises + (rule.conclusion,), featured, is_base_atom
            )
        ),
    ]
    templates = {t.name for t in refined.templates}
    lexical_rules = {r.name for r in refined.lexical_rules}
    sets = {s.name for s in refined.category_sets}
    # The base's category sets and templates that read a featured atom
    # bare, directly or through another such set or template.
    unread: set[str] = set()
    pending = [
        *((s.name, s.members, ()) for s in base.category_sets if s.name not in sets),
        *(
            (x.name, (x.category,), x.binders)
            for x in base.templates
            if x.name not in templates
        ),
    ]
    changed = True
    while changed:
        changed = False
        for name, exprs, binders in pending:
            if name in unread:
                continue
            if _reads_bare(exprs, binders, featured, is_base_atom, unread):
                unread.add(name)
                changed = True
    entries = [*refined.lexicon]
    for entry in base.lexicon:
        category = getattr(entry.category, "category", None)
        binders = getattr(entry.category, "binders", ())
        if category is not None and _reads_bare(
            (category,), binders, featured, is_base_atom, unread
        ):
            continue
        entries.append(entry)
    atoms = [*refined.atoms]
    for atom in base.atoms:
        if atom not in atoms:
            atoms.append(atom)
    binders = [*refined.binders]
    for binder in base.binders:
        if binder not in binders:
            binders.append(binder)
    return refined.with_(
        atoms=tuple(atoms),
        binders=tuple(binders),
        rules=tuple(rules),
        lexicon=tuple(entries),
        templates=(
            *refined.templates,
            *(
                t
                for t in base.templates
                if t.name not in templates and t.name not in unread
            ),
        ),
        lexical_rules=(
            *refined.lexical_rules,
            *(
                r
                for r in base.lexical_rules
                if r.name not in lexical_rules
                and not _reads_bare(
                    (r.premise, r.conclusion), (), featured, is_base_atom, unread
                )
            ),
        ),
        category_sets=(
            *refined.category_sets,
            *(
                s
                for s in base.category_sets
                if s.name not in sets and s.name not in unread
            ),
        ),
        semantics=refined.semantics
        if refined.semantics is not None
        else base.semantics,
    )


def _reads_bare(
    exprs: Sequence[ObjectExpr],
    binders: Sequence[CategoryBinder],
    featured: frozenset[str],
    is_base_atom: Callable[[str], bool],
    unread: set[str],
) -> bool:
    """Whether a base part reads a featured atom bare.

    Parameters
    ----------
    exprs : Sequence[ObjectExpr]
        The part's categories.
    binders : Sequence[CategoryBinder]
        The part's category variables.
    featured : frozenset[str]
        The featured atoms.
    is_base_atom : Callable[[str], bool]
        Whether a name is an atom of the base.
    unread : set[str]
        The category sets and templates already found to read one.

    Returns
    -------
    bool
        Whether a category names a featured atom, or a category or binder
        names a set or template in ``unread``.
    """
    if any(binder.set_name in unread for binder in binders):
        return True
    if _mentions(exprs, featured, is_base_atom):
        return True
    names: set[str] = set()

    def collect(term: Term) -> None:
        if isinstance(term, Variable):
            names.add(term.name)
            return
        assert isinstance(term, Node)
        for argument in term.args:
            collect(argument)

    for expr in exprs:
        collect(from_object(expr, is_base_atom, owner="base"))
    return bool(names & unread)


def _mentions(
    exprs: Sequence[ObjectExpr],
    featured: frozenset[str],
    is_base_atom: Callable[[str], bool],
) -> bool:
    """Whether expressions mention a featured atom bare.

    Parameters
    ----------
    exprs : Sequence[ObjectExpr]
        Object expressions.
    featured : frozenset[str]
        The featured atoms.
    is_base_atom : Callable[[str], bool]
        Whether a name is an atom of the base.

    Returns
    -------
    bool
        Whether one names a featured atom.
    """

    def visit(term: Term) -> bool:
        if isinstance(term, Variable):
            return False
        assert isinstance(term, Node)
        if term.head in featured and term.form != "features":
            return True
        return any(visit(a) for a in term.args)

    for expr in exprs:
        term = from_object(expr, is_base_atom, owner="base")
        if visit(term):
            return True
    return False


def check_restriction(
    refinement: Refinement,
    rules: Sequence[SequentRule],
    entries: Sequence[LexiconEntry],
    base: DeductionDecl,
    is_atom: Callable[[str], bool],
    is_base_atom: Callable[[str], bool],
    sources: Mapping[str, str],
) -> dict[str, str]:
    """Check that a refinement only restricts its base; map its rules.

    Parameters
    ----------
    refinement : Refinement
        The refinement's forgetful map on atoms.
    rules : Sequence[SequentRule]
        The refinement's expanded rules.
    entries : Sequence[LexiconEntry]
        Its expanded lexicon.
    base : DeductionDecl
        The expanded base.
    is_atom : Callable[[str], bool]
        Whether a name is an atom of the refinement.
    is_base_atom : Callable[[str], bool]
        Whether a name is an atom of the base.
    sources : Mapping[str, str]
        Each expanded rule's written rule, for preferring a base rule of
        the same name.

    Returns
    -------
    dict[str, str]
        Each refined rule's base rule.

    Raises
    ------
    LexicalError
        If a rule's image is an instance of no base rule, naming the rule
        and its image, or an entry's image is no base entry.
    """
    owner = f"deduction {refinement.name!r}"
    base_rules = [
        (
            rule.name,
            tuple(from_object(p, is_base_atom, owner=owner) for p in rule.premises),
            from_object(rule.conclusion, is_base_atom, owner=owner),
        )
        for rule in base.rules
    ]
    images: dict[str, str] = {}
    for rule in rules:
        premises = tuple(
            refinement.forget(from_object(p, is_atom, owner=owner))
            for p in rule.premises
        )
        conclusion = refinement.forget(
            from_object(rule.conclusion, is_atom, owner=owner)
        )
        source = sources.get(rule.name, rule.name)
        candidates = sorted(base_rules, key=lambda item: item[0] != source)
        for name, base_premises, base_conclusion in candidates:
            if _instance_of((*premises, conclusion), (*base_premises, base_conclusion)):
                images[rule.name] = name
                break
        else:
            shown = ", ".join(render(p) for p in premises)
            raise LexicalError(
                f"{owner}: rule {rule.name!r} has no counterpart in {base.name!r}: "
                f"its image {shown} |- {render(conclusion)} is an instance of no "
                f"rule of {base.name!r}, so the refinement would not restrict it",
                rule.line,
                rule.col,
            )
    base_entries: set[tuple[str, Term, Term | None]] = set()
    for entry in base.lexicon:
        category = getattr(entry.category, "category", None)
        if category is None:
            continue
        for word in entry.words:
            base_entries.add(
                (
                    word,
                    from_object(category, is_base_atom, owner=owner),
                    None if entry.lf is None else from_meaning(entry.lf, owner=owner),
                )
            )
    for entry in entries:
        category = getattr(entry.category, "category", None)
        if category is None:
            raise LexicalError(
                f"{owner}: a latent category is not refined", entry.line, entry.col
            )
        image = refinement.forget(from_object(category, is_atom, owner=owner))
        meaning = None if entry.lf is None else from_meaning(entry.lf, owner=owner)
        for word in entry.words:
            if (word, image, meaning) not in base_entries:
                raise LexicalError(
                    f"{owner}: lexicon entry {word!r} : {render(image)} (forgotten) "
                    f"is no entry of {base.name!r}, so the refinement would add to "
                    "its lexicon",
                    entry.line,
                    entry.col,
                )
    return images


def _instance_of(terms: Sequence[Term], patterns: Sequence[Term]) -> bool:
    """Whether terms are jointly an instance of patterns.

    The terms' own variables are renamed apart and read as constants, so
    a rule is an instance of another when one substitution of the other's
    variables gives it.

    Parameters
    ----------
    terms : Sequence[Term]
        The rule's premises and conclusion.
    patterns : Sequence[Term]
        The base rule's premises and conclusion.

    Returns
    -------
    bool
        Whether one substitution of the patterns' variables gives the terms.
    """
    if len(terms) != len(patterns):
        return False
    frozen = tuple(_freeze(t) for t in terms)
    bindings: dict[str, Term] | None = {}
    for pattern, term in zip(patterns, frozen, strict=True):
        assert bindings is not None
        bindings = match(pattern, term, bindings)
        if bindings is None:
            return False
    return True


def _freeze(term: Term) -> Term:
    """Read a term's variables as constants no atom spells.

    Parameters
    ----------
    term : Term
        The term.

    Returns
    -------
    Term
        The term with each variable ``X`` the atom ``?X``.
    """
    if isinstance(term, Variable):
        return Node(head=f"?{term.name}")
    assert isinstance(term, Node)
    if not term.args:
        return term
    return term.with_(args=tuple(_freeze(a) for a in term.args))


def transport_guard(
    declaration: QiecComputationDecl,
    name: str,
    base: str,
    refined: str,
    preimages: Mapping[str, tuple[str, ...]],
) -> QiecComputationDecl:
    """A guard over a base's items transported to a refinement's items.

    A guard may not call another computation, so it cannot read its matched
    items through the forgetful map. It is transported the way Dagand and
    McBride transport a function defined by case analysis: each branch on a
    base constructor becomes a branch on every refined constructor that
    forgets to it, so the transported guard on a refined item decides what
    the base guard decides on its image.

    Parameters
    ----------
    declaration : QiecComputationDecl
        The base guard.
    name : str
        The transported guard's name.
    base : str
        The base deduction.
    refined : str
        The refinement.
    preimages : Mapping[str, tuple[str, ...]]
        Each base symbol with the refined symbols that forget to it.

    Returns
    -------
    QiecComputationDecl
        The transported guard.

    Raises
    ------
    LexicalError
        If the guard builds a base item, which has no single refinement.
    """
    base_item = member_name(base, "Item")
    refined_item = member_name(refined, "Item")

    def constructors(written: str) -> tuple[str, ...] | None:
        """The refined constructors a base constructor name stands for.

        Parameters
        ----------
        written : str
            A name.

        Returns
        -------
        tuple[str, ...] | None
            The refined constructors, or None for a name that is no base
            constructor.
        """
        prefix = f"{base}."
        if not written.startswith(prefix):
            return None
        symbol = written[len(prefix) :]
        if symbol not in preimages:
            return None
        return tuple(member_name(refined, s) for s in preimages[symbol])

    def visit(node: object) -> object:
        """Transport one node of the guard.

        Parameters
        ----------
        node : object
            A syntax node, a tuple of them, or a scalar.

        Returns
        -------
        object
            The transported node.
        """
        if isinstance(node, tuple):
            return tuple(visit(item) for item in node)
        if not isinstance(node, dx.Model):
            return node
        if isinstance(node, QiecTypeName) and node.name == base_item:
            return node.with_(name=refined_item)
        if isinstance(node, QiecConstructorPattern):
            images = constructors(node.constructor)
            moved = node.with_(arguments=tuple(visit(a) for a in node.arguments))
            if images is None:
                return moved
            return _alternatives(moved, images, "constructor")
        if isinstance(node, QiecNamePattern):
            images = constructors(node.name)
            if images is None:
                return node
            return _alternatives(node, images, "name")
        if isinstance(node, LetExprVar | LetExprCall):
            written = node.name if isinstance(node, LetExprVar) else node.func
            if constructors(written) is not None:
                raise LexicalError(
                    f"deduction {refined!r} inherits a rule guarded by "
                    f"{declaration.name!r}, which builds the {base_item} value "
                    f"{written}; a base item has no single refinement, so the "
                    "guard cannot be transported",
                    node.line,
                    node.col,
                )
        changed = {
            field: visit(getattr(node, field)) for field in type(node).__field_specs__
        }
        return node.with_(**changed)

    transported = visit(declaration)
    assert isinstance(transported, QiecComputationDecl)
    return transported.with_(name=name)


def _alternatives(
    pattern: QiecConstructorPattern | QiecNamePattern,
    constructors: tuple[str, ...],
    field: str,
) -> QiecPattern:
    """A pattern at each of several constructors, as one pattern.

    Parameters
    ----------
    pattern : QiecConstructorPattern | QiecNamePattern
        The pattern at the base constructor.
    constructors : tuple[str, ...]
        The refined constructors.
    field : str
        The field naming the constructor.

    Returns
    -------
    QiecPattern
        The pattern, or an or-pattern of one per constructor.
    """
    alternatives = tuple(pattern.with_(**{field: c}) for c in constructors)
    if len(alternatives) == 1:
        return alternatives[0]
    return QiecOrPattern(alternatives=alternatives, line=pattern.line, col=pattern.col)


def transport_weight(
    declaration: QiecComputationDecl, name: str, base: str, refined: str
) -> str:
    """A computed rule weight over a base's items, read on a refinement's.

    The weight is a computation, which may call others, so it transports
    by precomposition: the transported weight forgets each item it is
    given and calls the base weight.

    Parameters
    ----------
    declaration : QiecComputationDecl
        The base weight.
    name : str
        The transported weight's name.
    base : str
        The base deduction.
    refined : str
        The refinement.

    Returns
    -------
    str
        The transported weight's source.

    Raises
    ------
    LexicalError
        If the weight takes static parameters, which a rule weight does not.
    """
    if declaration.binders:
        raise LexicalError(
            f"rule weight {declaration.name!r} takes static parameters, which a "
            "rule weight does not",
            declaration.line,
            declaration.col,
        )
    base_item = member_name(base, "Item")
    refined_item = member_name(refined, "Item")
    forget = member_name(refined_item, "forget")
    parameters: list[str] = []
    lines: list[str] = []
    arguments: list[str] = []
    for parameter in declaration.parameters:
        written = static_argument_to_source(parameter.type_expr)
        if written == base_item:
            parameters.append(f"{parameter.name} : {refined_item}")
            local = f"{parameter.name}__base"
            lines.append(f"    let {local} <- {forget}({parameter.name})")
            arguments.append(local)
        else:
            parameters.append(f"{parameter.name} : {written}")
            arguments.append(parameter.name)
    result = static_argument_to_source(declaration.result_type)
    lines.append(f"    let weight <- {declaration.name}({', '.join(arguments)})")
    lines.append("    return weight")
    return (
        f"define {name}({', '.join(parameters)}) : {result} !{{}} =\n"
        + "\n".join(lines)
        + "\n"
    )


__all__ = [
    "Derivation",
    "Refinement",
    "check_restriction",
    "inherit",
    "transport_guard",
    "transport_weight",
]
