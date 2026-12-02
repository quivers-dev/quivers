"""The reveal of an agenda plan: its chart items read as the deduction's.

A deduction with a lazily instantiated entry or a lexical rule in chart
mode runs on the agenda as its plan (`quivers.dsl.ast_nodes.plans`), whose
placeholder and wrapper atoms and generated rules stand for the
deduction's items and rules. `LexicalReveal` is the map from the plan back
to the deduction, which `DeductionSystem.run` applies to every result and
every rule-attached loss reads (`quivers.stochastic.agenda.ChartReveal`):

* a span item whose category is a placeholder stands for the span item of
  each instance the placeholder stands for, with the placeholder item's
  weight times, under ``normalize=lhs``, the instance's production weight,
  and otherwise, for an entry that weighs each instance apart, the
  instance's own learned weight;
* a span item whose category is wrapped stands for nothing, the lift's
  conclusion carrying the lexical item it wraps;
* an application of a rule specialized to a placeholder is an application
  of its source rule to the instance it consumed;
* an application of the lift or of a chart lexical rule is no step of the
  deduction: a lexical rule's conclusion is a wrapped item, which stands
  for nothing, and the lift's is an axiom occurrence of the lexical item
  it unwraps, a written entry's or one a lexical rule derives
  (`LexiconEntry.derived_by`).

`GeneratedItems` keeps the plan's written rules off its generated items: a
premise whose category, or which itself, is a bare variable would match a
placeholder item, which stands for every instance at once and is none of
them, or a wrapped item, which only the lift and a chart lexical rule read.
A rule takes a generated item only where the plan wrote it in.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch

from quivers._values import HeldValue
from quivers.dsl.compiler._deduction_presentation import (
    DeductionPresentation,
    chart_category,
)
from quivers.dsl.ast_nodes import TypeName
from quivers.dsl.ast_nodes.objects import ObjectExpr
from quivers.dsl.ast_nodes.plans import AgendaPlan
from quivers.stochastic.agenda import Bindings, ChartReveal, Item, Pattern, Wildcard
from quivers.stochastic.productions import ProductionKey, ProductionWeights
from quivers.stochastic.semiring import ChartSemiring


_SPAN = "span"
"""The judgment of a lexical item, the only item a plan's atoms occur in."""


class LexicalReveal(ChartReveal):
    """The map from an agenda plan's items and applications to its deduction's.

    Parameters
    ----------
    sources : Mapping[str, str]
        Each rule the plan generates, mapped to the deduction's rule it
        stands for.
    instances : Mapping[str, Mapping[int, HeldValue]]
        Each specialized rule's instance category, in the chart
        representation, at each premise position that takes a placeholder.
    placeholders : Mapping[HeldValue, tuple[tuple[HeldValue, tuple[ProductionKey, ...], tuple[torch.Tensor, ...]], ...]]
        Each placeholder category, in the chart representation, the
        instance categories it stands for, the production weights each
        instance reads under ``normalize=lhs`` (none otherwise), and the
        learned log weights of an instance its entry weighs apart (none
        otherwise).
    wrapper : str
        The atom wrapping lexical items, or empty.
    lift : str
        The rule unwrapping a lexical item, or empty.
    lexical : frozenset[str]
        The chart lexical rules, whose conclusions are entries.
    productions : ProductionWeights | None
        The deduction's production weights, read for an instance's
        production weight.
    """

    def __init__(
        self,
        sources: Mapping[str, str],
        instances: Mapping[str, Mapping[int, HeldValue]],
        placeholders: Mapping[
            HeldValue,
            tuple[
                tuple[HeldValue, tuple[ProductionKey, ...], tuple[torch.Tensor, ...]],
                ...,
            ],
        ],
        wrapper: str,
        lift: str,
        lexical: frozenset[str],
        productions: ProductionWeights | None,
    ) -> None:
        self.sources = sources
        self.instances = instances
        self.placeholders = placeholders
        self.wrapper = wrapper
        self.lift = lift
        self.lexical = lexical
        self.productions = productions

    def _category(self, item: Item) -> HeldValue | None:
        """The category of a span item.

        Parameters
        ----------
        item : Item
            A chart item.

        Returns
        -------
        HeldValue | None
            Its category, or ``None`` for an item that is no span.
        """
        if len(item) >= 4 and item[0] == _SPAN:
            return item[3]
        return None

    def _unwrapped(self, item: Item) -> Item:
        """A span item with its category's wrapper removed.

        Parameters
        ----------
        item : Item
            A chart item.

        Returns
        -------
        Item
            The lexical item a wrapped item wraps; any other item itself.
        """
        category = self._category(item)
        if (
            self.wrapper
            and isinstance(category, tuple)
            and len(category) == 3
            and category[0] == self.wrapper
        ):
            return (*item[:3], category[1], *item[4:])
        return item

    def _weighted(
        self,
        weight: torch.Tensor,
        keys: tuple[ProductionKey, ...],
        factors: tuple[torch.Tensor, ...],
        semiring: ChartSemiring,
    ) -> torch.Tensor:
        """A placeholder item's weight read as one of its instances'.

        Parameters
        ----------
        weight : torch.Tensor
            The placeholder item's weight.
        keys : tuple[ProductionKey, ...]
            The production weights the instance reads.
        factors : tuple[torch.Tensor, ...]
            The instance's own learned log weights, which only a semiring
            of log weights reads.
        semiring : ChartSemiring
            The run's semiring.

        Returns
        -------
        torch.Tensor
            The weight times each production weight and each factor.
        """
        for key in keys:
            assert self.productions is not None
            weight = semiring.times(weight, self.productions.weight(key))
        if semiring.log_weights:
            for factor in factors:
                weight = semiring.times(weight, factor)
        return weight

    def _instances(
        self, item: Item, weight: torch.Tensor, semiring: ChartSemiring
    ) -> tuple[tuple[Item, torch.Tensor], ...] | None:
        """The instance items a placeholder item stands for.

        Parameters
        ----------
        item : Item
            An unwrapped chart item.
        weight : torch.Tensor
            Its weight.
        semiring : ChartSemiring
            The run's semiring.

        Returns
        -------
        tuple[tuple[Item, torch.Tensor], ...] | None
            Each instance's item and weight, or ``None`` for an item that
            is no placeholder item.
        """
        category = self._category(item)
        held = self.placeholders.get(category) if category is not None else None
        if held is None:
            return None
        return tuple(
            (
                (*item[:3], instance, *item[4:]),
                self._weighted(weight, keys, factors, semiring),
            )
            for instance, keys, factors in held
        )

    def item(
        self, item: Item, weight: torch.Tensor, semiring: ChartSemiring
    ) -> tuple[tuple[Item, torch.Tensor], ...]:
        """The deduction's items a chart item of the plan stands for.

        Parameters
        ----------
        item : Item
            An item of the run.
        weight : torch.Tensor
            Its weight.
        semiring : ChartSemiring
            The run's semiring.

        Returns
        -------
        tuple[tuple[Item, torch.Tensor], ...]
            Nothing for a wrapped item, whose lift carries its weight; each
            instance for a placeholder item; the item itself otherwise.
        """
        if self._unwrapped(item) != item:
            return ()
        held = self._instances(item, weight, semiring)
        return held if held is not None else ((item, weight),)

    def axiom(self, item: Item) -> tuple[Item, ...]:
        """The deduction's axiom occurrences an axiom occurrence of the plan stands for.

        Parameters
        ----------
        item : Item
            The item of an axiom occurrence of the run.

        Returns
        -------
        tuple[Item, ...]
            Nothing for a wrapped item, whose lift concludes the lexical
            item's occurrence; the instance items of a placeholder item;
            the item itself otherwise.
        """
        if self._unwrapped(item) != item:
            return ()
        category = self._category(item)
        held = self.placeholders.get(category) if category is not None else None
        if held is None:
            return (item,)
        return tuple((*item[:3], instance, *item[4:]) for instance, _, _ in held)

    def application(
        self,
        rule: str,
        antecedents: Sequence[tuple[Item, torch.Tensor]],
        conclusion: Item,
        semiring: ChartSemiring,
    ) -> tuple[str, tuple[tuple[Item, torch.Tensor], ...], Item] | None:
        """The deduction's application a rule application of the plan stands for.

        Parameters
        ----------
        rule : str
            The applied rule.
        antecedents : Sequence[tuple[Item, torch.Tensor]]
            Its antecedents with their weights.
        conclusion : Item
            Its conclusion.
        semiring : ChartSemiring
            The run's semiring.

        Returns
        -------
        tuple[str, tuple[tuple[Item, torch.Tensor], ...], Item] | None
            ``None`` for the lift and a chart lexical rule; otherwise the
            source rule applied to the consumed instances.
        """
        if rule == self.lift or self.sources.get(rule, rule) in self.lexical:
            return None
        consumed = self.instances.get(rule, {})
        revealed: list[tuple[Item, torch.Tensor]] = []
        for position, (antecedent, weight) in enumerate(antecedents):
            unwrapped = self._unwrapped(antecedent)
            if position not in consumed:
                revealed.append((unwrapped, weight))
                continue
            held = self._instances(unwrapped, weight, semiring)
            assert held is not None
            instance = (*unwrapped[:3], consumed[position], *unwrapped[4:])
            revealed.append(next(pair for pair in held if pair[0] == instance))
        return self.sources.get(rule, rule), tuple(revealed), conclusion


def lexical_reveal(
    plan: AgendaPlan,
    presented: DeductionPresentation,
    entries: Sequence[tuple[int, ...]],
    productions: ProductionWeights | None,
    family: Callable[[str], torch.Tensor],
) -> LexicalReveal:
    """The reveal of an agenda plan, its categories in the chart representation.

    Parameters
    ----------
    plan : AgendaPlan
        The plan.
    presented : DeductionPresentation
        The plan's presentation, which spells its categories.
    entries : Sequence[tuple[int, ...]]
        Each plan lexicon entry's production positions, read when the
        weights are normalized per left-hand side.
    productions : ProductionWeights | None
        The plan's production weights; an instance reads its production's
        weight when they are normalized per left-hand side.
    family : Callable[[str], torch.Tensor]
        The learned log weight of a weight family, read for an instance
        its entry weighs apart.

    Returns
    -------
    LexicalReveal
        The map from the plan's items and applications to the deduction's.
    """
    normalized = productions is not None and productions.normalize

    def spelled(category: ObjectExpr) -> HeldValue:
        """A category in the chart representation.

        Parameters
        ----------
        category : ObjectExpr
            The category.

        Returns
        -------
        HeldValue
            Its spelling in the chart.
        """
        return chart_category(presented, category)

    return LexicalReveal(
        sources=plan.sources,
        instances={
            rule: {position: spelled(category) for position, category in held.items()}
            for rule, held in plan.instances.items()
        },
        placeholders={
            spelled(TypeName(name=name)): tuple(
                (
                    spelled(category),
                    tuple(("lexicon", k) for k in entries[index]) if normalized else (),
                    tuple(
                        family(weights)
                        for weights in plan.deduction.lexicon[index].weights
                    )
                    if name in plan.apart and not normalized
                    else (),
                )
                for category, index in held
            )
            for name, held in plan.placeholders.items()
        },
        wrapper=plan.wrapper,
        lift=plan.lift,
        lexical=frozenset(plan.lexical),
        productions=productions,
    )


class GeneratedItems:
    """The categories an agenda plan generates, which no written premise takes.

    A placeholder is the category of a lazy entry's item, wrapped or not,
    and a wrapped category the category of a lexical item. The plan's rules
    take one only where the plan wrote it in: a specialized rule's chosen
    premise, a chart lexical rule's wrapped premise, and the lift, which
    unwraps every lexical item. Anywhere else a variable that binds one
    would take an item that stands for several, or for none, of the
    deduction's.

    Parameters
    ----------
    placeholders : frozenset[HeldValue]
        The placeholder categories, in the chart representation.
    wrapper : str
        The atom wrapping lexical items, or empty.
    lift : str
        The rule unwrapping a lexical item, which takes every one, or empty.
    """

    def __init__(
        self, placeholders: frozenset[HeldValue], wrapper: str, lift: str
    ) -> None:
        self.placeholders = placeholders
        self.wrapper = wrapper
        self.lift = lift

    def generated(self, value: HeldValue) -> bool:
        """Whether a chart value is a generated category.

        Parameters
        ----------
        value : HeldValue
            A chart value.

        Returns
        -------
        bool
            Whether it is a placeholder or a wrapped category.
        """
        if not isinstance(value, tuple):
            return False
        if self.wrapper and len(value) == 3 and value[0] == self.wrapper:
            return True
        return value in self.placeholders

    def exclusion(
        self, rule: str, premises: Sequence[Pattern]
    ) -> Callable[[Bindings], bool] | None:
        """The condition keeping a rule's variables off generated items.

        A placeholder occurs only as an item's category or as the argument
        of a wrapper, and a wrapped category only as an item's category. So
        a variable takes a generated item it was not written to take exactly
        when it binds a placeholder, or when it is a premise or a premise's
        argument and binds a wrapped category or an item with one.

        Parameters
        ----------
        rule : str
            The rule.
        premises : Sequence[Pattern]
            Its premises.

        Returns
        -------
        Callable[[Bindings], bool] | None
            Whether a firing takes no generated item it was not written to
            take, or ``None`` when the plan generates nothing, the rule is
            the lift, or the rule has no variable.
        """
        if (not self.placeholders and not self.wrapper) or rule == self.lift:
            return None
        exposed: list[str] = []
        nested: list[str] = []
        for premise in premises:
            if isinstance(premise, Wildcard):
                exposed.append(premise.name)
            elif isinstance(premise, tuple):
                for part in premise:
                    if isinstance(part, Wildcard):
                        exposed.append(part.name)
                    else:
                        nested.extend(_variables(part))
        top = tuple(dict.fromkeys(exposed))
        inner = tuple(name for name in dict.fromkeys(nested) if name not in top)
        if not top and not inner:
            return None

        def admits(bindings: Bindings) -> bool:
            """Whether the firing takes no generated item it was not written to.

            Parameters
            ----------
            bindings : Bindings
                A firing's chart values.

            Returns
            -------
            bool
                Whether its variables bind no placeholder, and its exposed
                variables no generated category or item.
            """
            for name in inner:
                value = bindings[name]
                if isinstance(value, tuple) and value in self.placeholders:
                    return False
            for name in top:
                value = bindings[name]
                if self.generated(value) or (
                    isinstance(value, tuple)
                    and any(self.generated(part) for part in value[1:])
                ):
                    return False
            return True

        return admits


def _variables(pattern: Pattern) -> list[str]:
    """The variables of a pattern, in order of occurrence.

    Parameters
    ----------
    pattern : Pattern
        A pattern.

    Returns
    -------
    list[str]
        Its variables.
    """
    if isinstance(pattern, Wildcard):
        return [pattern.name]
    if isinstance(pattern, tuple):
        return [name for part in pattern for name in _variables(part)]
    return []


def generated_items(
    plan: AgendaPlan, presented: DeductionPresentation
) -> GeneratedItems:
    """The categories an agenda plan generates, in the chart representation.

    Parameters
    ----------
    plan : AgendaPlan
        The plan.
    presented : DeductionPresentation
        The plan's presentation, which spells its categories.

    Returns
    -------
    GeneratedItems
        Its placeholder categories, its wrapper, and its lift.
    """
    return GeneratedItems(
        frozenset(
            chart_category(presented, TypeName(name=name)) for name in plan.placeholders
        ),
        plan.wrapper,
        plan.lift,
    )


__all__ = ["GeneratedItems", "LexicalReveal", "generated_items", "lexical_reveal"]
