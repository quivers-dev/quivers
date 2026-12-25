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
lazy and bounded instantiation give every derived item the same weight. An
entry that weighs each instance apart (``per_instance``) has a placeholder
that weighs nothing, and a rule specialized to it also reads the consumed
instance's own weight (`SpecializedWeight.entries`), the one weight the
instance's axiom carries under bounded instantiation.
Every item and application the run hands out is read back through the
plan's reveal, which maps a placeholder to the instances it stands for and
a specialized application to its source rule's.

A specialized rule carries neither its source's guard nor its computed
weight (`OPERATION_OPTIONS`), whose signatures are the source rule's
telescope, nor the computations of its views, which read variables of the
source rule: the agenda engine runs the source rule's, read through the
plan's record of the rule's source, on the specialized rule's bindings and
the variables the specialization fixed. A specialized view states only
which of the specialized rule's variables its value depends on.

A premise whose category is a variable nothing else constrains, or a
premise that is a bare variable, unifies with every instance, so it is
specialized to each, which is bounded instantiation for that rule alone.
Such a premise would also match the placeholder item itself, which stands
for every instance at once and is none of them; the agenda engine gives no
premise of a rule an item the plan generates unless the premise was
specialized to take it (`quivers.dsl.compiler.deductions`). A bare
premise binds a whole item, which a specialized rule has to spell; where a
term of the rule also holds the variable, the spelled item would hold its
chart positions as terms, so that rule is refused.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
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
a specialized rule reads from its source rather than carrying."""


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


class Specialization(ValueModel):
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
    rules: tuple[SequentRule, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    instances: Mapping[str, Mapping[int, Term]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    names: tuple[str, ...] = ()
    consumed: Mapping[str, tuple[tuple[str, str, Term], ...]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )


def specialize(
    lazy: Sequence[Instance],
    rules: Sequence[SequentRule],
    is_atom: Callable[[str], bool],
    owner: str,
    *,
    wrap: Callable[[Term], Term] | None = None,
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
    wrap : Callable[[Term], Term] | None
        Wraps a lexical item's category when the rules take wrapped items
        (lexical rules in the chart), or ``None``.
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
        If a premise that is a bare variable would be specialized while
        the variable also occurs inside a term of the rule.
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
    classes: dict[tuple[int, str, tuple[str, ...], bool, bool, str], int] = {}
    placeholders: dict[tuple[str, str], Instance] = {}
    names: dict[int, str] = {}
    for position, instance in enumerate(lazy):
        where = f"{owner}: lexicon entry {instance.word!r}"
        if instance.meaning is None:
            raise LexicalError(
                f"{where}: a lazy entry needs a form", instance.line, instance.col
            )
        meaning = render(from_meaning(instance.meaning, owner=where))
        # An entry that weighs each instance apart has one placeholder for
        # all of them, which weighs nothing: the rules specialized to it
        # read the consumed instance's weight.
        key = (
            instance.source,
            meaning,
            () if instance.apart else instance.weights,
            instance.learnable,
            instance.apart,
            instance.word if per_word else "",
        )
        if key not in classes:
            classes[key] = sum(1 for k in classes if k[0] == instance.source)
        name = placeholder(instance.source, classes[key])
        names[position] = name
        placeholders.setdefault(
            (name, instance.word),
            instance.with_(
                category=Node(head=name),
                weights=() if instance.apart else instance.weights,
            ),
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
    arity = _span_arity(read)
    for rule, premises, conclusion in read:
        assignments = _assignments(premises, items, wrap, arity)
        if not assignments:
            continue
        _check_whole_items(rule, premises, conclusion, assignments, owner)
        for number, (chosen, unifier) in enumerate(assignments):
            made = _specialized_rule(
                rule,
                premises,
                conclusion,
                chosen,
                unifier,
                tuple(
                    from_object(
                        view.pattern, is_atom, owner=f"{owner}: rule {rule.name!r}"
                    )
                    for view in rule.views
                ),
                f"{rule.name}__{suffix}{number}",
                wrap,
            )
            specialized.append(made)
            instances[made.name] = {
                index: instance.category for index, (instance, _) in chosen.items()
            }
            consumed[made.name] = tuple(
                (name, instance.word, instance.category)
                for _, (instance, name) in sorted(chosen.items())
            )
    return Specialization(
        placeholders=tuple(placeholders.values()),
        rules=tuple(specialized),
        instances=instances,
        names=tuple(names[position] for position in range(len(lazy))),
        consumed=consumed,
    )


def _check_whole_items(
    rule: SequentRule,
    premises: Sequence[Term],
    conclusion: Term,
    assignments: Sequence[
        tuple[Mapping[int, tuple[Instance, str]], Mapping[str, Term]]
    ],
    owner: str,
) -> None:
    """Refuse a whole item a specialization would have to spell inside a term.

    A premise that is a bare variable binds a whole item. Specialized, the
    premise takes the plan's item for the instance, so the instance item is
    never bound to the variable: the specialized rule spells it, and its
    chart positions are then held inside a term, where a deduction's pattern
    language keeps positions apart from terms.

    Parameters
    ----------
    rule : SequentRule
        The rule.
    premises : Sequence[Term]
        Its premises as terms.
    conclusion : Term
        Its conclusion as a term.
    assignments : Sequence[tuple[Mapping[int, tuple[Instance, str]], Mapping[str, Term]]]
        Its specializations: the premises each takes an instance at, and
        the unifier.
    owner : str
        The deduction, for diagnostics.

    Raises
    ------
    LexicalError
        If a specialized premise is a bare variable that occurs inside a
        term of another premise or of the conclusion.
    """
    for position in sorted({index for chosen, _ in assignments for index in chosen}):
        premise = premises[position]
        if not isinstance(premise, Variable):
            continue
        others = [term for index, term in enumerate(premises) if index != position]
        if any(
            isinstance(term, Node) and premise.name in variables_of(term)
            for term in [*others, conclusion]
        ):
            raise LexicalError(
                f"{owner}: rule {rule.name!r} takes a whole item as {premise.name} "
                f"and holds {premise.name} inside a term; a rule that meets a lazily "
                "instantiated entry or a chart lexical rule's entry there would have "
                "to spell the item, holding its positions as terms, which a "
                "deduction keeps apart; instantiate the entry bounded, or compile "
                "the lexical rule",
                rule.line,
                rule.col,
            )


def _span_arity(read: Sequence[tuple[SequentRule, tuple[Term, ...], Term]]) -> int:
    """The number of slots of a span item in the rules' deduction.

    Parameters
    ----------
    read : Sequence[tuple[SequentRule, tuple[Term, ...], Term]]
        Each rule with its premises and conclusion as terms.

    Returns
    -------
    int
        Four when a span pattern carries a logical form, else three.
    """
    for _, premises, conclusion in read:
        for term in (*premises, conclusion):
            if (
                isinstance(term, Node)
                and term.head == SPAN_HEAD
                and len(term.args) == 4
            ):
                return 4
    return 3


def _assignments(
    premises: Sequence[Term],
    items: Sequence[tuple[Instance, str]],
    wrap: Callable[[Term], Term] | None,
    arity: int,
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
    wrap : Callable[[Term], Term] | None
        Wraps item categories, or ``None``.
    arity : int
        The slots of a span item, which a premise that is a bare variable
        takes the instance's item with.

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
        if isinstance(premise, Variable):
            slots = arity
        elif isinstance(premise, Node) and premise.head == SPAN_HEAD:
            slots = len(premise.args)
        else:
            return
        for instance, name in items:
            item = _item(slots, instance, f"__lazy{position}", wrap)
            if item is None:
                continue
            trial = [*equations, (item, premise)]
            if _solve(trial) is None:
                continue
            extend(position + 1, {**chosen, position: (instance, name)}, trial)

    extend(0, {}, [])
    return found


def _item(
    slots: int, instance: Instance, suffix: str, wrap: Callable[[Term], Term] | None
) -> Term | None:
    """A lazy instance's item, shaped like a premise.

    Parameters
    ----------
    slots : int
        The number of slots of the premise's span.
    instance : Instance
        The instance.
    suffix : str
        Renames the item's variables apart.
    wrap : Callable[[Term], Term] | None
        Wraps the category, or ``None``.

    Returns
    -------
    Term | None
        ``span(i, j, category[, m])`` with fresh positions and a fresh
        meaning variable, or None when the premise is no span of three or
        four slots.
    """
    if slots not in (3, 4):
        return None
    category: Term = instance.category
    if wrap is not None:
        category = wrap(category)
    item: list[Term] = [
        Variable(name=f"I{suffix}"),
        Variable(name=f"J{suffix}"),
        category,
    ]
    if slots == 4:
        item.append(Variable(name=f"M{suffix}"))
    return Node(head=SPAN_HEAD, args=tuple(item), form="apply")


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
    images: Sequence[Term],
    name: str,
    wrap: Callable[[Term], Term] | None,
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
    images : Sequence[Term]
        The pattern each of its views matches, as a term.
    name : str
        The specialized rule's name.
    wrap : Callable[[Term], Term] | None
        Wraps item categories, or ``None``.

    Returns
    -------
    SequentRule
        The rule, reading its source's weight, guard, and computed weight
        rather than carrying them; a specialized premise takes the
        placeholder item and keeps the premise's own meaning pattern.
    """
    line, col = rule.line, rule.col
    written: list[Term] = []
    for index, premise in enumerate(premises):
        if index in chosen:
            # A premise that is a bare variable is the instance's item
            # under the unifier, so either way its slots are the unified
            # premise's, the category taking the placeholder.
            unified = substitute(premise, unifier)
            assert isinstance(unified, Node) and unified.head == SPAN_HEAD
            _, atom_name = chosen[index]
            category: Term = Node(head=atom_name)
            if wrap is not None:
                category = wrap(category)
            slots = (*unified.args[:2], category, *unified.args[3:])
            written.append(Node(head=SPAN_HEAD, args=slots, form="apply"))
        else:
            written.append(substitute(premise, unifier))
    result = substitute(conclusion, unifier)
    matched = [substitute(image, unifier) for image in images]
    kept = {v for term in (*written, *matched, result) for v in variables_of(term)}
    source_variables = {
        v for term in (*premises, *images, conclusion) for v in variables_of(term)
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
        views=tuple(
            view.with_(
                pattern=to_object(image, line, col),
                arguments=tuple(
                    dict.fromkeys(
                        variable
                        for argument in view.arguments
                        for variable in variables_of(
                            substitute(Variable(name=argument), unifier)
                        )
                    )
                ),
                computation="",
            )
            for view, image in zip(rule.views, matched, strict=True)
        ),
    )


_WEIGHT_OPTIONS = frozenset({"learnable", "parent", "bounded", "shared"})
"""Options a specialized rule takes from its source through its weight."""


__all__ = [
    "OPERATION_OPTIONS",
    "Specialization",
    "placeholder",
    "specialize",
]
