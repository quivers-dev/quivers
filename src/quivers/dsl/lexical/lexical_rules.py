"""Lexical rules: unary rules whose premise is a lexical item.

``lexical rule r : span(I, J, NP, x) |- span(I, J, C, M)`` derives a
lexical item from a lexical item over the same span. A rule in ``compile``
mode (the default) closes the lexicon when the deduction is expanded: each
entry the premise matches yields a new entry, and entries derived this way
are closed again, up to the rule's ``bound`` (one application by default).
A rule in ``chart`` mode is a weighted unary rule over lexical items
instead: it applies once, to the lexicon's items and to nothing a rule
derives, so the deduction is the one compile mode gives with a bound of one.
The deduction every reader sees has the entries it derives, each naming the
rule (`chart_lexicon`); the agenda engine applies it in the chart (`quivers.dsl.ast_nodes.plans`), where the lexicon's items are wrapped as
``__lexical_item(C)``, the generated rule ``__lexical_lift`` unwraps them,
and the lexical rule takes a wrapped item to an ordinary one. Either way a
``learnable`` lexical rule has one learned weight, the family
``__lexical_rule_<r>``: an entry it derives multiplies it into its source
entry's weight, and the chart rule reads it.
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

LIFT = "__lexical_lift"
"""The generated rule that unwraps a lexical item."""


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
        if self.mode == "chart" and any(o.key == "bound" for o in rule.options):
            raise LexicalError(
                f"{where}: a lexical rule in chart mode applies once, to lexical "
                "items, since its conclusion is no lexical item; bound counts the "
                "applications of a compiled lexical rule",
                rule.line,
                rule.col,
            )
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

    A chart lexical rule takes a lexical item to an item no lexical rule
    reads, so it applies once, to each entry its premise matches.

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
        and the rule deriving it.
    """
    derived: list[tuple[Instance, str]] = []
    for instance in found:
        for rule in rules:
            result = rule.apply(instance)
            if result is not None:
                derived.append((result, rule.rule.name))
    return tuple(derived)


def chart_rules(rules: Sequence[ReadRule]) -> tuple[SequentRule, ...]:
    """The chart rules lexical rules in ``chart`` mode become.

    Parameters
    ----------
    rules : Sequence[ReadRule]
        The lexical rules in ``chart`` mode.

    Returns
    -------
    tuple[SequentRule, ...]
        ``__lexical_lift`` and one rule per lexical rule, its premise wrapped.
    """
    forms = any(rule.forms for rule in rules)
    variables: list[Term] = [
        Variable(name="I"),
        Variable(name="J"),
        Node(head=WRAPPER, args=(Variable(name="X"),), form="apply"),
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
    for rule in rules:
        premise = rule.premise
        assert isinstance(premise, Node)
        wrapped = premise.with_(
            args=(
                premise.args[0],
                premise.args[1],
                Node(head=WRAPPER, args=(premise.args[2],), form="apply"),
                *premise.args[3:],
            )
        )
        generated.append(
            SequentRule(
                name=rule.rule.name,
                premises=(to_object(wrapped, rule.rule.line, rule.rule.col),),
                conclusion=to_object(rule.conclusion, rule.rule.line, rule.rule.col),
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


def wrap(instance: Instance) -> Instance:
    """A lexical entry whose item lexical rules in the chart apply to.

    Parameters
    ----------
    instance : Instance
        The entry.

    Returns
    -------
    Instance
        The entry with its category wrapped as ``__lexical_item(C)``.
    """
    return instance.with_(
        category=Node(head=WRAPPER, args=(instance.category,), form="apply")
    )


__all__ = [
    "LIFT",
    "MODES",
    "WRAPPER",
    "ReadRule",
    "chart_lexicon",
    "chart_rules",
    "compile_lexical_rules",
    "family_of_rule",
    "share_weights",
    "wrap",
]
