"""Lazy instantiation: a polymorphic entry instantiated where a rule uses it.

A lazily instantiated entry contributes one item per token, whose category
``__lazy_<k>`` stands for the entry with its category variables unbound. No
instance of the entry is an axiom of the chart. Instead each rule premise
that unifies with an instance's item is specialized: the specialized rule
takes the entry's item in that position, and its other premises and its
conclusion are those of the rule under the unifier, so the variable is
instantiated by the items the rule meets in the chart, and an instance
enters the chart only as part of what a rule derives from it. A
specialized rule reads its source rule's learned weight on the source's own
bindings, so lazy and bounded instantiation give every derived item the
same weight.

Specialization needs the entry's meaning to be a term without binders,
since it is written into the specialized rule's conclusion, and needs every
rule to take the entry's item only where it specializes: a premise whose
category is a bare variable that no other premise constrains would accept
the uninstantiated item, and is refused.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from quivers.dsl.ast_nodes import LetExprVar, SequentRule
from quivers.dsl.ast_nodes.lexical import FixedBinding, SpecializedWeight
from quivers.dsl.lexical.entries import Instance
from quivers.dsl.lexical.errors import LexicalError
from quivers.dsl.lexical.terms import (
    Node,
    Term,
    Variable,
    from_meaning,
    from_object,
    substitute,
    to_object,
    unify,
    variables_of,
)
from quivers.dsl.lexical.universe import SPAN_HEAD

REFUSED_RULE_OPTIONS = frozenset({"guard", "weight", "shared"})
"""Rule options a specialization cannot keep: they read the rule's own matches."""


def placeholder(source: int) -> str:
    """The atom standing for a lazily instantiated entry.

    Parameters
    ----------
    source : int
        The entry's position in the lexicon.

    Returns
    -------
    str
        ``__lazy_<source>``, a hidden name.
    """
    return f"__lazy_{source}"


def specialize(
    lazy: Sequence[Instance],
    rules: Sequence[SequentRule],
    is_atom: Callable[[str], bool],
    binders: frozenset[str],
    owner: str,
) -> tuple[tuple[Instance, ...], tuple[SequentRule, ...]]:
    """The placeholder entries and specialized rules of lazy entries.

    Parameters
    ----------
    lazy : Sequence[Instance]
        The instances of every lazily instantiated entry.
    rules : Sequence[SequentRule]
        The deduction's rules.
    is_atom : Callable[[str], bool]
        Whether a name is an atom.
    binders : frozenset[str]
        The deduction's binder constructors.
    owner : str
        The deduction, for diagnostics.

    Returns
    -------
    tuple[tuple[Instance, ...], tuple[SequentRule, ...]]
        One placeholder entry per word of each lazy entry, and the
        specialized rules.

    Raises
    ------
    LexicalError
        If a meaning has a binder, a rule has an option a specialization
        cannot keep, or a rule would accept the uninstantiated item.
    """
    if not lazy:
        return (), ()
    read = [
        (
            rule,
            tuple(
                from_object(p, is_atom, owner=f"{owner}: rule {rule.name!r}")
                for p in rule.premises
            ),
            from_object(rule.conclusion, is_atom, owner=f"{owner}: rule {rule.name!r}"),
        )
        for rule in rules
    ]
    placeholders: dict[tuple[int, str], Instance] = {}
    items: list[tuple[Instance, Term]] = []
    for instance in lazy:
        where = f"{owner}: lexicon entry {instance.word!r}"
        meaning = from_meaning(instance.meaning, owner=where)
        if _has_binder(meaning, binders):
            raise LexicalError(
                f"{where}: is instantiated lazily, so its meaning is written into "
                "the rules that use it, and a rule cannot hold a binder; "
                "instantiate it bounded",
                instance.line,
                instance.col,
            )
        name = placeholder(instance.source)
        placeholders.setdefault(
            (instance.source, instance.word),
            instance.with_(
                category=Node(head=name),
                meaning=LetExprVar(name=name, line=instance.line, col=instance.col),
            ),
        )
        items.append((instance, meaning))
    specialized: list[SequentRule] = []
    for rule, premises, conclusion in read:
        assignments = _assignments(premises, items)
        if not assignments:
            continue
        refused = [o.key for o in rule.options if o.key in REFUSED_RULE_OPTIONS]
        if refused:
            raise LexicalError(
                f"{owner}: rule {rule.name!r} uses a lazily instantiated entry and "
                f"has {refused[0]!r}, which reads the rule's own matches; "
                "instantiate the entry bounded",
                rule.line,
                rule.col,
            )
        for number, (positions, unifier) in enumerate(assignments):
            specialized.append(
                _specialized_rule(
                    rule, premises, conclusion, positions, unifier, number
                )
            )
    names = frozenset(placeholder(i.source) for i in lazy)
    _check_isolated(
        (*rules, *specialized), lambda name: name in names or is_atom(name), owner
    )
    return tuple(placeholders.values()), tuple(specialized)


def _assignments(
    premises: Sequence[Term], items: Sequence[tuple[Instance, Term]]
) -> list[tuple[dict[int, Instance], dict[str, Term]]]:
    """Every way a rule's premises unify with lazy instances.

    Each nonempty set of premise positions is given one instance per
    position, kept when the premises at those positions unify with the
    instances' items jointly.

    Parameters
    ----------
    premises : Sequence[Term]
        The rule's premises.
    items : Sequence[tuple[Instance, Term]]
        Each lazy instance and its meaning as a term.

    Returns
    -------
    list[tuple[dict[int, Instance], dict[str, Term]]]
        The instance at each specialized position and the unifier.
    """
    found: list[tuple[dict[int, Instance], dict[str, Term]]] = []

    def extend(
        position: int,
        chosen: dict[int, Instance],
        equations: list[tuple[Term, Term]],
    ) -> None:
        if position == len(premises):
            if chosen:
                unifier = _solve(equations)
                if unifier is not None:
                    found.append((dict(chosen), unifier))
            return
        extend(position + 1, chosen, equations)
        premise = premises[position]
        if not isinstance(premise, Node) or premise.head != SPAN_HEAD:
            return
        for instance, meaning in items:
            item = _item(premise, instance, meaning, f"__lazy{position}")
            if item is None:
                continue
            trial = [*equations, (item, premise)]
            if _solve(trial) is None:
                continue
            extend(position + 1, {**chosen, position: instance}, trial)

    extend(0, {}, [])
    return found


def _item(premise: Node, instance: Instance, meaning: Term, suffix: str) -> Term | None:
    """A lazy instance's item, shaped like a premise.

    Parameters
    ----------
    premise : Node
        A span premise.
    instance : Instance
        The instance.
    meaning : Term
        Its meaning as a term.
    suffix : str
        Renames the item's position variables apart.

    Returns
    -------
    Term | None
        ``span(i, j, category[, meaning])`` with fresh positions, or None
        when the premise is no span of three or four slots.
    """
    if len(premise.args) == 3:
        slots: tuple[Term, ...] = (instance.category,)
    elif len(premise.args) == 4:
        slots = (instance.category, meaning)
    else:
        return None
    return Node(
        head=SPAN_HEAD,
        args=(
            Variable(name=f"I{suffix}"),
            Variable(name=f"J{suffix}"),
            *slots,
        ),
        form="apply",
    )


def _solve(equations: Sequence[tuple[Term, Term]]) -> dict[str, Term] | None:
    """A most general unifier of several equations.

    Parameters
    ----------
    equations : Sequence[tuple[Term, Term]]
        The pairs to unify, each an instance's item and a rule's premise,
        so an item's fresh position variables are the ones bound.

    Returns
    -------
    dict[str, Term] | None
        The unifier, or None.
    """
    if not equations:
        return {}
    left = Node(head="__tuple", args=tuple(a for a, _ in equations), form="apply")
    right = Node(head="__tuple", args=tuple(b for _, b in equations), form="apply")
    return unify(left, right)


def _specialized_rule(
    rule: SequentRule,
    premises: Sequence[Term],
    conclusion: Term,
    positions: dict[int, Instance],
    unifier: dict[str, Term],
    number: int,
) -> SequentRule:
    """One specialization of a rule.

    Parameters
    ----------
    rule : SequentRule
        The source rule.
    premises : Sequence[Term]
        Its premises as terms.
    conclusion : Term
        Its conclusion as a term.
    positions : dict[int, Instance]
        The instance at each specialized premise.
    unifier : dict[str, Term]
        Their joint unifier.
    number : int
        The specialization's number among the rule's.

    Returns
    -------
    SequentRule
        The rule, reading its source's weight.
    """
    line, col = rule.line, rule.col
    written: list[Term] = []
    for index, premise in enumerate(premises):
        if index in positions:
            assert isinstance(premise, Node)
            instance = positions[index]
            name = placeholder(instance.source)
            slots: list[Term] = [
                substitute(premise.args[0], unifier),
                substitute(premise.args[1], unifier),
                Node(head=name),
            ]
            if len(premise.args) == 4:
                slots.append(Node(head=name))
            written.append(Node(head=SPAN_HEAD, args=tuple(slots), form="apply"))
        else:
            written.append(substitute(premise, unifier))
    result = substitute(conclusion, unifier)
    kept = {v for term in (*written, result) for v in variables_of(term)}
    source_variables = {
        v for term in (*premises, conclusion) for v in variables_of(term)
    }
    fixed = tuple(
        FixedBinding(
            name=v, value=to_object(substitute(Variable(name=v), unifier), line, col)
        )
        for v in sorted(source_variables - kept)
    )
    return SequentRule(
        name=f"{rule.name}__lazy{number}",
        premises=tuple(to_object(p, line, col) for p in written),
        conclusion=to_object(result, line, col),
        options=tuple(o for o in rule.options if o.key not in _WEIGHT_OPTIONS),
        line=line,
        col=col,
        weight_source=SpecializedWeight(rule=rule.name, bindings=fixed),
    )


_WEIGHT_OPTIONS = frozenset({"learnable", "parent", "bounded"})
"""Options a specialized rule takes from its source through its weight."""


def _check_isolated(
    rules: Sequence[SequentRule], is_atom: Callable[[str], bool], owner: str
) -> None:
    """Refuse a rule that could take an uninstantiated lazy item.

    Parameters
    ----------
    rules : Sequence[SequentRule]
        Every rule, source and specialized.
    is_atom : Callable[[str], bool]
        Whether a name is an atom.
    owner : str
        The deduction, for diagnostics.

    Raises
    ------
    LexicalError
        If a span premise's category is a variable that occurs inside a
        constructor of no other premise.
    """
    for rule in rules:
        premises = [
            from_object(p, is_atom, owner=f"{owner}: rule {rule.name!r}")
            for p in rule.premises
        ]
        for index, premise in enumerate(premises):
            if not isinstance(premise, Node) or premise.head != SPAN_HEAD:
                continue
            if len(premise.args) < 3 or not isinstance(premise.args[2], Variable):
                continue
            name = premise.args[2].name
            nested = any(
                _nested(name, other)
                for position, other in enumerate(premises)
                if position != index
            )
            if not nested:
                raise LexicalError(
                    f"{owner}: rule {rule.name!r} takes an item whose category is "
                    f"the bare variable {name} with nothing else constraining it, so "
                    "it would accept a lazily instantiated entry's uninstantiated "
                    "item; instantiate the entry bounded",
                    rule.line,
                    rule.col,
                )


def _nested(name: str, term: Term) -> bool:
    """Whether a variable occurs inside a constructor of a term's category.

    Parameters
    ----------
    name : str
        The variable.
    term : Term
        An item.

    Returns
    -------
    bool
        Whether the variable occurs strictly inside a category position.
    """
    if not isinstance(term, Node):
        return False
    categories = term.args[2:3] if term.head == SPAN_HEAD else term.args
    return any(
        isinstance(category, Node) and name in variables_of(category)
        for category in categories
    )


def _has_binder(term: Term, binders: frozenset[str]) -> bool:
    """Whether a meaning applies a binder constructor.

    Parameters
    ----------
    term : Term
        The meaning.
    binders : frozenset[str]
        The binder constructors.

    Returns
    -------
    bool
        Whether one occurs.
    """
    if not isinstance(term, Node):
        return False
    if term.head in binders and term.args:
        return True
    return any(_has_binder(a, binders) for a in term.args)


__all__ = ["placeholder", "specialize"]
