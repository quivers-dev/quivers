"""Lazy instantiation: a polymorphic entry instantiated where a rule uses it.

Lazy instantiation is how the agenda engine runs a deduction, not a change
to the deduction: the deduction every other reader sees (the checked
elaboration, its item family, deriving, proofs, and every transpile target)
has each instance of the entry as an entry of its lexicon. The agenda
engine runs an *agenda plan* (`quivers.dsl.ast_nodes.plans`) instead, in which
a lazily instantiated entry contributes, for each meaning its instances
have, one item per token whose category ``__lazy_<k>_<m>`` stands for the
entry with its category variables unbound and whose meaning is the
instances' meaning. No instance of the entry is an axiom of that chart.
Instead each rule premise whose category unifies with an instance's
category is specialized: the specialized rule takes the placeholder item in
that position, keeps the premise's meaning pattern, and instantiates its
other premises and its conclusion by the unifier, so the variable is
instantiated by the items the rule meets in the chart, and an instance
enters the chart only as part of what a rule derives from it. The meaning
is never written into a rule, so it may hold binders. A specialized rule
reads its source rule's learned weight on the source's own bindings, so
lazy and bounded instantiation give every derived item the same weight.
Every item and application the run hands out is read back through the
plan's reveal, which maps a placeholder to the instances it stands for and
a specialized application to its source rule's.

A specialized rule takes neither its source's guard nor its computed
weight (`OPERATION_OPTIONS`): the agenda engine evaluates neither and
refuses a deduction whose rules have one, which the source rule, kept in
the plan, still carries.

One refusal is necessary: a rule premise whose category is a bare variable
that no other premise constrains takes every item, so it would take the
placeholder itself, an item that stands for every instance at once and is
not one of them; specializing such a premise would instantiate the entry
at every category the variable can take, which is bounded instantiation.
The rule is refused, and the entry is instantiated bounded instead.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import didactic.api as dx

from quivers.dsl.ast_nodes import SequentRule
from quivers.dsl.ast_nodes.lexical import FixedBinding, SpecializedWeight
from quivers.dsl.lexical.entries import Instance
from quivers.dsl.lexical.errors import LexicalError
from quivers.dsl.lexical.terms import (
    Node,
    Term,
    Variable,
    from_meaning,
    from_object,
    render,
    substitute,
    to_object,
    unify,
    variables_of,
)
from quivers.dsl.lexical.universe import SPAN_HEAD

OPERATION_OPTIONS = frozenset({"guard", "weight"})
"""Rule options naming a computation over the rule's matched variables, which
a specialized rule does not take."""


def placeholder(source: int, meaning_class: int) -> str:
    """The atom standing for a lazily instantiated entry at one meaning.

    Parameters
    ----------
    source : int
        The entry's position in the lexicon.
    meaning_class : int
        The position of the meaning (and the weights) among the entry's.

    Returns
    -------
    str
        ``__lazy_<source>_<meaning_class>``, a hidden name.
    """
    return f"__lazy_{source}_{meaning_class}"


class Specialization(dx.Model):
    """What lazy instantiation adds to a deduction.

    Parameters
    ----------
    placeholders
        One entry per word and meaning of each lazy entry, its category the
        placeholder atom and its meaning the instances' meaning.
    rules
        The specialized rules.
    instances
        Each specialized rule's instance category at each position that
        takes a placeholder, for reading a derivation back as one over the
        instances.
    names
        The placeholder atom of each lazy instance, in the order given.
    consumed
        Each specialized rule's consumed instances, in premise order: the
        placeholder, the word, and the instance category.
    """

    placeholders: tuple[Instance, ...] = ()
    rules: tuple[SequentRule, ...] = dx.field(default=(), opaque=True)
    instances: Mapping[str, Mapping[int, Term]] = dx.field(
        default_factory=dict, opaque=True
    )
    names: tuple[str, ...] = ()
    consumed: Mapping[str, tuple[tuple[str, str, Term], ...]] = dx.field(
        default_factory=dict, opaque=True
    )


def specialize(
    lazy: Sequence[Instance],
    rules: Sequence[SequentRule],
    is_atom: Callable[[str], bool],
    owner: str,
    *,
    wrapper: str = "",
    suffix: str = "lazy",
    per_word: bool = False,
) -> Specialization:
    """The placeholder entries and specialized rules of lazy entries.

    Parameters
    ----------
    lazy : Sequence[Instance]
        The instances of every lazily instantiated entry.
    rules : Sequence[SequentRule]
        The rules to specialize.
    is_atom : Callable[[str], bool]
        Whether a name is an atom.
    owner : str
        The deduction, for diagnostics.
    wrapper : str
        The atom wrapping a lexical item's category when the rules take
        wrapped items (lexical rules in the chart), or empty.
    suffix : str
        What a specialized rule's name adds to its source's.
    per_word : bool
        Whether each word of an entry has a placeholder of its own, so a
        rule that consumes one knows the word: a grammar normalized per
        left-hand side reads the consumed instance's production, which is
        the word's.

    Returns
    -------
    Specialization
        The placeholders, the specialized rules, and their instances.

    Raises
    ------
    LexicalError
        If a rule would accept the uninstantiated item.
    """
    if not lazy:
        return Specialization()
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
    classes: dict[tuple[int, str, tuple[str, ...], bool, str], int] = {}
    placeholders: dict[tuple[str, str], Instance] = {}
    names: dict[int, str] = {}
    for position, instance in enumerate(lazy):
        where = f"{owner}: lexicon entry {instance.word!r}"
        meaning = render(from_meaning(instance.meaning, owner=where))
        key = (
            instance.source,
            meaning,
            instance.weights,
            instance.learnable,
            instance.word if per_word else "",
        )
        if key not in classes:
            classes[key] = sum(1 for k in classes if k[0] == instance.source)
        name = placeholder(instance.source, classes[key])
        names[position] = name
        placeholders.setdefault(
            (name, instance.word),
            instance.with_(category=Node(head=name)),
        )
    # One item per placeholder and category: the words a placeholder
    # covers share its item, so a rule takes it once.
    items: list[tuple[Instance, str]] = []
    seen: set[tuple[str, str]] = set()
    for position, instance in enumerate(lazy):
        mark = (names[position], render(instance.category))
        if mark not in seen:
            seen.add(mark)
            items.append((instance, names[position]))
    specialized: list[SequentRule] = []
    instances: dict[str, dict[int, Term]] = {}
    consumed: dict[str, tuple[tuple[str, str, Term], ...]] = {}
    for rule, premises, conclusion in read:
        assignments = _assignments(premises, items, wrapper)
        if not assignments:
            continue
        for number, (chosen, unifier) in enumerate(assignments):
            made = _specialized_rule(
                rule,
                premises,
                conclusion,
                chosen,
                unifier,
                f"{rule.name}__{suffix}{number}",
                wrapper,
            )
            specialized.append(made)
            instances[made.name] = {
                index: instance.category for index, (instance, _) in chosen.items()
            }
            consumed[made.name] = tuple(
                (name, instance.word, instance.category)
                for _, (instance, name) in sorted(chosen.items())
            )
    atoms = frozenset(names.values())
    _check_isolated(
        (*rules, *specialized), lambda name: name in atoms or is_atom(name), owner
    )
    return Specialization(
        placeholders=tuple(placeholders.values()),
        rules=tuple(specialized),
        instances=instances,
        names=tuple(names[position] for position in range(len(lazy))),
        consumed=consumed,
    )


def _assignments(
    premises: Sequence[Term],
    items: Sequence[tuple[Instance, str]],
    wrapper: str,
) -> list[tuple[dict[int, tuple[Instance, str]], dict[str, Term]]]:
    """Every way a rule's premises unify with lazy instances.

    Each nonempty set of premise positions is given one instance per
    position, kept when the premises at those positions unify with the
    instances' items jointly. Only categories constrain the unification:
    an item's meaning is the placeholder's, matched when the rule fires.

    Parameters
    ----------
    premises : Sequence[Term]
        The rule's premises.
    items : Sequence[tuple[Instance, str]]
        Each lazy instance and its placeholder atom.
    wrapper : str
        The atom wrapping item categories, or empty.

    Returns
    -------
    list[tuple[dict[int, tuple[Instance, str]], dict[str, Term]]]
        The instance and placeholder at each specialized position, and
        the unifier.
    """
    found: list[tuple[dict[int, tuple[Instance, str]], dict[str, Term]]] = []

    def extend(
        position: int,
        chosen: dict[int, tuple[Instance, str]],
        equations: list[tuple[Term, Term]],
    ) -> None:
        """Choose instances for the premises from a position on.

        Parameters
        ----------
        position : int
            The next premise.
        chosen : dict[int, tuple[Instance, str]]
            The instances chosen so far.
        equations : list[tuple[Term, Term]]
            The items and premises chosen so far.
        """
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
        for instance, name in items:
            item = _item(premise, instance, f"__lazy{position}", wrapper)
            if item is None:
                continue
            trial = [*equations, (item, premise)]
            if _solve(trial) is None:
                continue
            extend(position + 1, {**chosen, position: (instance, name)}, trial)

    extend(0, {}, [])
    return found


def _item(premise: Node, instance: Instance, suffix: str, wrapper: str) -> Term | None:
    """A lazy instance's item, shaped like a premise.

    Parameters
    ----------
    premise : Node
        A span premise.
    instance : Instance
        The instance.
    suffix : str
        Renames the item's variables apart.
    wrapper : str
        The atom wrapping the category, or empty.

    Returns
    -------
    Term | None
        ``span(i, j, category[, m])`` with fresh positions and a fresh
        meaning variable, or None when the premise is no span of three or
        four slots.
    """
    if len(premise.args) not in (3, 4):
        return None
    category: Term = instance.category
    if wrapper:
        category = Node(head=wrapper, args=(category,), form="apply")
    slots: list[Term] = [
        Variable(name=f"I{suffix}"),
        Variable(name=f"J{suffix}"),
        category,
    ]
    if len(premise.args) == 4:
        slots.append(Variable(name=f"M{suffix}"))
    return Node(head=SPAN_HEAD, args=tuple(slots), form="apply")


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
    chosen: dict[int, tuple[Instance, str]],
    unifier: dict[str, Term],
    name: str,
    wrapper: str,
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
    chosen : dict[int, tuple[Instance, str]]
        The instance and placeholder at each specialized premise.
    unifier : dict[str, Term]
        Their joint unifier.
    name : str
        The specialized rule's name.
    wrapper : str
        The atom wrapping item categories, or empty.

    Returns
    -------
    SequentRule
        The rule, reading its source's weight and taking none of its
        operations; a specialized premise takes the placeholder item and
        keeps the premise's own meaning pattern.
    """
    line, col = rule.line, rule.col
    written: list[Term] = []
    for index, premise in enumerate(premises):
        if index in chosen:
            assert isinstance(premise, Node)
            _, atom_name = chosen[index]
            category: Term = Node(head=atom_name)
            if wrapper:
                category = Node(head=wrapper, args=(category,), form="apply")
            slots: list[Term] = [
                substitute(premise.args[0], unifier),
                substitute(premise.args[1], unifier),
                category,
            ]
            if len(premise.args) == 4:
                slots.append(substitute(premise.args[3], unifier))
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
        name=name,
        premises=tuple(to_object(p, line, col) for p in written),
        conclusion=to_object(result, line, col),
        options=tuple(
            o
            for o in rule.options
            if o.key not in _WEIGHT_OPTIONS and o.key not in OPERATION_OPTIONS
        ),
        line=line,
        col=col,
        weight_source=SpecializedWeight(rule=rule.name, bindings=fixed),
    )


_WEIGHT_OPTIONS = frozenset({"learnable", "parent", "bounded", "shared"})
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
                    "it would take a lazily instantiated entry's placeholder item, "
                    "which stands for every instance at once, and specializing it "
                    "would instantiate the entry at every category the variable "
                    "can take; instantiate the entry bounded",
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


__all__ = [
    "OPERATION_OPTIONS",
    "Specialization",
    "placeholder",
    "specialize",
]
