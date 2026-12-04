"""Lexical rules: unary rules whose premise is a lexical item.

``lexical rule r : span(I, J, NP, x) |- span(I, J, C, M)`` derives a
lexical item from a lexical item over the same span. A rule in ``compile``
mode (the default) closes the lexicon when the deduction is expanded: each
entry the premise matches yields a new entry, and entries derived this way
are closed again, up to the rule's ``bound`` (one application by default).
A rule in ``chart`` mode is a weighted unary rule over lexical items
instead, applied to the lexicon's items and to the items the chart rules
derive from them, up to the largest ``bound`` of the chart rules, and to
nothing an ordinary rule derives; so the deduction is the one compile mode
gives with the same bound. The deduction every reader sees has the entries
it derives, each naming the rule (`chart_lexicon`); the agenda engine
applies it in the chart (`quivers.dsl.ast_nodes.plans`), where a lexical
item is wrapped as ``__lexical_item(C, __lexical_level_<d>)``, ``d`` the
number of chart rule applications that derived it, the generated rule
``__lexical_lift`` unwraps it at any level, and the lexical rule has one
copy per level below the bound, taking a wrapped item at its level to one
at the next. Either way a ``learnable`` lexical rule has one learned weight,
the family ``__lexical_rule_<r>``: an entry it derives multiplies it into
its source entry's weight, and every copy of the chart rule reads it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from quivers.dsl.ast_nodes import OptionEntry, OptionName, OptionNumber, SequentRule
from quivers.dsl.ast_nodes.lexical import LexicalRuleDecl
from quivers.dsl.lexical.entries import Instance, family_of_entry
from quivers.dsl.lexical.errors import LexicalError
from quivers.dsl.lexical.terms import (
    Node,
    Term,
    Variable,
    from_meaning,
    from_object,
    match,
    render,
    substitute,
    to_meaning,
    to_object,
    variables_of,
)
from quivers.dsl.lexical.universe import SPAN_HEAD

RULE_OPTIONS = frozenset({"learnable", "mode", "bound"})
"""The options a lexical rule takes."""

MODES = ("compile", "chart")
"""Where a lexical rule is applied."""

WRAPPER = "__lexical_item"
"""The atom wrapping a lexical item's category when lexical rules run in the chart."""

LEVEL = "__lexical_level"
"""The prefix of the atoms counting the chart rule applications behind a lexical item."""

LIFT = "__lexical_lift"
"""The generated rule that unwraps a lexical item."""


def level(depth: int) -> str:
    """The atom marking a lexical item a number of chart rule applications derived.

    Parameters
    ----------
    depth : int
        The number of applications.

    Returns
    -------
    str
        ``__lexical_level_<depth>``, a hidden name.
    """
    return f"{LEVEL}_{depth}"


def wrapped(category: Term, depth: int) -> Term:
    """A lexical item's category as the chart's lexical rules read it.

    Parameters
    ----------
    category : Term
        The category.
    depth : int
        The number of chart rule applications that derived the item.

    Returns
    -------
    Term
        ``__lexical_item(category, __lexical_level_<depth>)``.
    """
    return Node(head=WRAPPER, args=(category, Node(head=level(depth))), form="apply")


def chart_depth(rules: Sequence[ReadRule]) -> int:
    """The number of chart rule applications a lexical item may have behind it.

    Parameters
    ----------
    rules : Sequence[ReadRule]
        The lexical rules in ``chart`` mode.

    Returns
    -------
    int
        Their largest ``bound``, or zero for none.
    """
    return max((rule.bound for rule in rules), default=0)


def chart_atoms(rules: Sequence[ReadRule]) -> tuple[str, ...]:
    """The atoms the chart's lexical rules add to a deduction's plan.

    Parameters
    ----------
    rules : Sequence[ReadRule]
        The lexical rules in ``chart`` mode.

    Returns
    -------
    tuple[str, ...]
        The wrapper and one level atom per depth, or none without rules.
    """
    if not rules:
        return ()
    return (WRAPPER, *(level(depth) for depth in range(chart_depth(rules) + 1)))


def family_of_rule(name: str) -> str:
    """The weight family of a learnable lexical rule.

    Parameters
    ----------
    name : str
        The lexical rule.

    Returns
    -------
    str
        ``__lexical_rule_<name>``, a hidden name no written family uses.
    """
    return f"__lexical_rule_{name}"


class ReadRule:
    """A lexical rule read as terms.

    Parameters
    ----------
    rule : LexicalRuleDecl
        The rule.
    is_atom : Callable[[str], bool]
        Whether a name is an atom.
    owner : str
        The deduction, for diagnostics.

    Raises
    ------
    LexicalError
        If an option is unknown or malformed, an item is not a span, the
        premise's positions are not variables, or the conclusion's span is
        not the premise's.
    """

    def __init__(
        self, rule: LexicalRuleDecl, is_atom: Callable[[str], bool], owner: str
    ) -> None:
        self.rule = rule
        where = f"{owner}: lexical rule {rule.name!r}"
        self.where = where
        self.learnable = False
        self.mode = "compile"
        self.bound = 1
        for option in rule.options:
            if option.key not in RULE_OPTIONS:
                raise LexicalError(
                    f"{where}: unknown option {option.key!r} (a lexical rule takes "
                    f"{', '.join(sorted(RULE_OPTIONS))})",
                    option.line or rule.line,
                    option.col or rule.col,
                )
            if option.key == "learnable":
                self.learnable = True
            elif option.key == "mode":
                if (
                    not isinstance(option.value, OptionName)
                    or option.value.value not in MODES
                ):
                    raise LexicalError(
                        f"{where}: mode is {' or '.join(MODES)}",
                        option.line or rule.line,
                        option.col or rule.col,
                    )
                self.mode = option.value.value
            else:
                value = option.value
                if (
                    not isinstance(value, OptionNumber)
                    or not float(value.value).is_integer()
                    or value.value < 1
                ):
                    raise LexicalError(
                        f"{where}: bound takes a positive integer",
                        option.line or rule.line,
                        option.col or rule.col,
                    )
                self.bound = int(value.value)
        self.premise = from_object(rule.premise, is_atom, owner=where)
        self.conclusion = from_object(rule.conclusion, is_atom, owner=where)
        for item in (self.premise, self.conclusion):
            if (
                not isinstance(item, Node)
                or item.head != SPAN_HEAD
                or len(item.args) not in (3, 4)
            ):
                raise LexicalError(
                    f"{where}: relates two lexical items, span(i, j, category"
                    f"[, meaning]), not {render(item)}",
                    rule.line,
                    rule.col,
                )
        assert isinstance(self.premise, Node) and isinstance(self.conclusion, Node)
        if len(self.premise.args) != len(self.conclusion.args):
            raise LexicalError(
                f"{where}: its premise and conclusion have different shapes",
                rule.line,
                rule.col,
            )
        start, stop = self.premise.args[0], self.premise.args[1]
        if not isinstance(start, Variable) or not isinstance(stop, Variable):
            raise LexicalError(
                f"{where}: its premise's positions are variables", rule.line, rule.col
            )
        if self.conclusion.args[:2] != (start, stop):
            raise LexicalError(
                f"{where}: keeps its item's span, so its conclusion's positions are "
                f"{start.name} and {stop.name}",
                rule.line,
                rule.col,
            )
        self.forms = len(self.premise.args) == 4

    @property
    def family(self) -> tuple[str, ...]:
        """The weight family the rule contributes, when it learns one.

        Returns
        -------
        tuple[str, ...]
            ``(__lexical_rule_<r>,)`` or empty.
        """
        return (family_of_rule(self.rule.name),) if self.learnable else ()

    def apply(self, instance: Instance) -> Instance | None:
        """The entry the rule derives from one entry, if its premise matches.

        Parameters
        ----------
        instance : Instance
            The entry.

        Returns
        -------
        Instance | None
            The derived entry, reading the entry's weights and the rule's.

        Raises
        ------
        LexicalError
            If the conclusion's category is not ground.
        """
        assert isinstance(self.premise, Node) and isinstance(self.conclusion, Node)
        slots: list[Term] = [
            Variable(name="__start"),
            Variable(name="__stop"),
            instance.category,
        ]
        if self.forms:
            if instance.meaning is None:
                raise LexicalError(
                    f"{self.where}: the entry for {instance.word!r} needs a form",
                    instance.line,
                    instance.col,
                )
            slots.append(from_meaning(instance.meaning, owner=self.where))
        bindings = match(
            self.premise, Node(head=SPAN_HEAD, args=tuple(slots), form="apply")
        )
        if bindings is None:
            return None
        category = substitute(self.conclusion.args[2], bindings)
        if variables_of(category):
            raise LexicalError(
                f"{self.where}: concludes with {render(category)}, whose "
                f"{variables_of(category)[0]} no premise binds",
                self.rule.line,
                self.rule.col,
            )
        meaning = instance.meaning
        if self.forms:
            meaning = to_meaning(
                substitute(self.conclusion.args[3], bindings),
                instance.line,
                instance.col,
            )
        return Instance(
            word=instance.word,
            category=category,
            meaning=meaning,
            learnable=False,
            weights=(*instance.weights, *self.family),
            source=instance.source,
            lazy=False,
            line=instance.line,
            col=instance.col,
        )


def compile_lexical_rules(
    found: Sequence[Instance], rules: Sequence[ReadRule]
) -> tuple[Instance, ...]:
    """Close a lexicon under its compiled lexical rules.

    Every entry first reads its own weight as the family of its written
    entry, so an entry a rule derives reads the same weight.

    Parameters
    ----------
    found : Sequence[Instance]
        The lexicon's entries.
    rules : Sequence[ReadRule]
        The lexical rules in ``compile`` mode.

    Returns
    -------
    tuple[Instance, ...]
        The entries, then the derived ones, chain by chain up to the
        largest ``bound``.
    """
    if not rules:
        return tuple(found)
    entries = list(share_weights(found))
    frontier = list(entries)
    for _ in range(max(rule.bound for rule in rules)):
        derived: list[Instance] = []
        for instance in frontier:
            for rule in rules:
                result = rule.apply(instance)
                if result is not None:
                    derived.append(result)
        entries.extend(derived)
        frontier = derived
        if not frontier:
            break
    return tuple(entries)


def share_weights(found: Sequence[Instance]) -> tuple[Instance, ...]:
    """Give every entry with a learned weight of its own its written entry's family.

    An entry a lexical rule derives reads its source entry's weight, so the
    source's own weight becomes the family of its written entry, which both
    read.

    Parameters
    ----------
    found : Sequence[Instance]
        The lexicon's entries.

    Returns
    -------
    tuple[Instance, ...]
        The entries, each learnable one reading its written entry's family
        instead of a weight of its own.
    """
    return tuple(
        instance.with_(
            learnable=False,
            weights=(*instance.weights, family_of_entry(instance.source)),
        )
        if instance.learnable
        else instance
        for instance in found
    )


def chart_lexicon(
    found: Sequence[Instance], rules: Sequence[ReadRule]
) -> tuple[tuple[Instance, str], ...]:
    """The entries lexical rules in chart mode derive from a lexicon.

    The chart rules close the lexicon as compiled rules do: each round
    applies every rule to the entries the previous round derived, up to the
    rules' largest ``bound``.

    Parameters
    ----------
    found : Sequence[Instance]
        The lexicon's entries, their weights shared (`share_weights`).
    rules : Sequence[ReadRule]
        The lexical rules in ``chart`` mode.

    Returns
    -------
    tuple[tuple[Instance, str], ...]
        Each derived entry, reading its source's weights and the rule's,
        and the rule deriving it, chain by chain.
    """
    derived: list[tuple[Instance, str]] = []
    frontier = list(found)
    for _ in range(chart_depth(rules)):
        step = [
            (result, rule.rule.name)
            for instance in frontier
            for rule in rules
            if (result := rule.apply(instance)) is not None
        ]
        derived.extend(step)
        frontier = [instance for instance, _ in step]
        if not frontier:
            break
    return tuple(derived)


def level_rule(name: str, depth: int) -> str:
    """The plan's copy of a chart lexical rule taking items at one level.

    Parameters
    ----------
    name : str
        The lexical rule.
    depth : int
        The level of the items the copy takes.

    Returns
    -------
    str
        ``<name>__level<depth>``.
    """
    return f"{name}__level{depth}"


def chart_rules(rules: Sequence[ReadRule]) -> tuple[SequentRule, ...]:
    """The chart rules lexical rules in ``chart`` mode become.

    Parameters
    ----------
    rules : Sequence[ReadRule]
        The lexical rules in ``chart`` mode.

    Returns
    -------
    tuple[SequentRule, ...]
        ``__lexical_lift``, which unwraps a lexical item at any level, and
        one copy of each lexical rule per level below the largest bound,
        taking a wrapped item at its level to one at the next.
    """
    forms = any(rule.forms for rule in rules)
    variables: list[Term] = [
        Variable(name="I"),
        Variable(name="J"),
        Node(head=WRAPPER, args=(Variable(name="X"), Variable(name="L")), form="apply"),
    ]
    if forms:
        variables.append(Variable(name="F"))
    lift_conclusion: list[Term] = [
        Variable(name="I"),
        Variable(name="J"),
        Variable(name="X"),
    ]
    if forms:
        lift_conclusion.append(Variable(name="F"))
    generated = [
        SequentRule(
            name=LIFT,
            premises=(
                to_object(Node(head=SPAN_HEAD, args=tuple(variables), form="apply")),
            ),
            conclusion=to_object(
                Node(head=SPAN_HEAD, args=tuple(lift_conclusion), form="apply")
            ),
        )
    ]
    for depth in range(chart_depth(rules)):
        for rule in rules:
            premise, conclusion = rule.premise, rule.conclusion
            assert isinstance(premise, Node) and isinstance(conclusion, Node)
            generated.append(
                SequentRule(
                    name=level_rule(rule.rule.name, depth),
                    premises=(
                        to_object(
                            _at_level(premise, depth), rule.rule.line, rule.rule.col
                        ),
                    ),
                    conclusion=to_object(
                        _at_level(conclusion, depth + 1), rule.rule.line, rule.rule.col
                    ),
                    line=rule.rule.line,
                    col=rule.rule.col,
                    options=(
                        (
                            OptionEntry(
                                key="shared",
                                value=OptionName(value=family_of_rule(rule.rule.name)),
                            ),
                        )
                        if rule.learnable
                        else ()
                    ),
                )
            )
    return tuple(generated)


def _at_level(item: Node, depth: int) -> Node:
    """A lexical rule's item with its category wrapped at a level.

    Parameters
    ----------
    item : Node
        The rule's premise or conclusion, ``span(i, j, C[, m])``.
    depth : int
        The level.

    Returns
    -------
    Node
        ``span(i, j, __lexical_item(C, __lexical_level_<depth>)[, m])``.
    """
    return item.with_(
        args=(item.args[0], item.args[1], wrapped(item.args[2], depth), *item.args[3:])
    )


def wrap(instance: Instance) -> Instance:
    """A lexical entry whose item lexical rules in the chart apply to.

    Parameters
    ----------
    instance : Instance
        The entry.

    Returns
    -------
    Instance
        The entry with its category wrapped at level zero,
        ``__lexical_item(C, __lexical_level_0)``.
    """
    return instance.with_(category=wrapped(instance.category, 0))


__all__ = [
    "LEVEL",
    "LIFT",
    "MODES",
    "WRAPPER",
    "ReadRule",
    "chart_atoms",
    "chart_depth",
    "chart_lexicon",
    "chart_rules",
    "compile_lexical_rules",
    "family_of_rule",
    "level",
    "level_rule",
    "share_weights",
    "wrap",
    "wrapped",
]
