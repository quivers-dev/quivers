"""Close a Boolean chart whose rules count toward bounds on their uses.

A rule may spend one unit of a named budget each time it is applied. The
count of a derivation is read per branch: the count of an input is zero,
and the count of a rule application is the componentwise maximum of its
premises' counts plus one unit of each budget the rule spends. A query
fixes a value per budget, and a derivation is admitted when its count is
within the budget in every component.

The closure records each item with the counts of its derivations that no
other recorded count of the same item dominates: when ``u <= w`` in every
component, every consequence of the item at ``w`` is a consequence at
``u`` with a count no larger, so the item at ``w`` adds nothing. It pops
graded items by the sum of their counts, and items of one sum in the order
of arrival the query asks for. A rule's conclusion counts at
least as much as each premise, so no count below one already popped is
derived afterwards, and a dominated count is never admitted.

An application whose conclusion would exceed the budget is cut. When every
cut conclusion is dominated by a recorded count of its item, a larger
budget derives no new item: by induction on a derivation within any larger
budget, each node's item is recorded with a count no larger than the
node's, since its premises are, and the application on the recorded
premises is either within the budget or a cut that a recorded count
dominates. A closure without such a cut therefore refutes every item it
lacks at every budget; one with such a cut decides nothing beyond its
budget.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._boolean_chart import BooleanInference
from quivers.qiec._models import QiecModel
from quivers.qiec._search_order import SearchOrder, arrival_rank
from quivers.qiec.rules import Binding, Item, Rule, evaluate_index
from quivers.stochastic.indexed import IndexedChart

type Grade = tuple[int, ...]
"""The count of a derivation in each budget, in the order of the budgets."""


class GradedInference(QiecModel):
    """One admitted rule instance with the count of each premise it used.

    Parameters
    ----------
    inference : BooleanInference
        The rule, its binding and its premise items in source order.
    grades : tuple of Grade
        The recorded count of each premise item that the instance used,
        in premise order.
    """

    inference: BooleanInference = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    grades: tuple[Grade, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def dominates(lower: Grade, upper: Grade) -> bool:
    """Whether one count is at most another in every budget.

    Parameters
    ----------
    lower, upper : Grade
        Two counts over the same budgets.

    Returns
    -------
    bool
        ``True`` when ``lower <= upper`` componentwise.
    """
    return all(a <= b for a, b in zip(lower, upper, strict=True))


def rule_grade(spent: Grade, premises: Sequence[Grade], width: int) -> Grade:
    """The count of a rule application from its premises' counts.

    Parameters
    ----------
    spent : Grade
        The units the rule spends of each budget.
    premises : Sequence of Grade
        The counts of the premises' derivations.
    width : int
        The number of budgets.

    Returns
    -------
    Grade
        The componentwise maximum of the premises' counts, zero for none,
        plus the units the rule spends.
    """
    return tuple(
        max((grade[k] for grade in premises), default=0) + spent[k]
        for k in range(width)
    )


class GradedClosure:
    """The closure of a chart under rules that spend named budgets.

    Parameters
    ----------
    chart : IndexedChart
        The initially empty chart that matches rules to admitted items.
    spent : Mapping[str, Grade]
        The units each rule spends of each budget, by rule name; a rule not
        listed spends none.
    budget : Grade
        The value the query fixes for each budget.
    allows : Callable[[Item], bool]
        Whether to admit a newly inferred conclusion at all.
    spend_step : Callable[[], None]
        Charge a conclusion or agenda step.
    order : SearchOrder
        Which of the open items whose counts have the same sum to take next.
    spend_trigger : Callable[[], None] or None
        Optionally charge trying a rule at one premise position.
    """

    def __init__(
        self,
        chart: IndexedChart,
        spent: Mapping[str, Grade],
        budget: Grade,
        allows: Callable[[Item], bool],
        spend_step: Callable[[], None],
        *,
        order: SearchOrder,
        spend_trigger: Callable[[], None] | None = None,
    ) -> None:
        self.chart = chart
        self.width = len(budget)
        self.spent = spent
        self.budget = budget
        self.allows = allows
        self.spend_step = spend_step
        self.spend_trigger = spend_trigger
        self.admitted: dict[Item, list[Grade]] = {}
        self.pending: dict[Item, list[Grade]] = {}
        self.cuts: list[tuple[Item, Grade]] = []
        self._queue: list[tuple[int, int, Item, Grade]] = []
        self._order: SearchOrder = order
        self._arrivals = itertools.count()

    def spends(self, rule: Rule) -> Grade:
        """The units one application of a rule spends of each budget.

        Parameters
        ----------
        rule : Rule
            A presentation rule.

        Returns
        -------
        Grade
            Its entry of ``spent``, or zero in every budget.
        """
        return self.spent.get(rule.name, (0,) * self.width)

    def recorded(self, item: Item, grade: Grade) -> bool:
        """Whether an admitted or pending count of an item dominates a count.

        Parameters
        ----------
        item : Item
            An item.
        grade : Grade
            A count of one of its derivations.

        Returns
        -------
        bool
            ``True`` when the item is already admitted or pending at a
            count no larger in any budget.
        """
        return any(
            dominates(known, grade)
            for known in (*self.admitted.get(item, ()), *self.pending.get(item, ()))
        )

    def offer(self, item: Item, grade: Grade) -> bool:
        """Queue an item at a count unless a recorded count dominates it.

        Parameters
        ----------
        item : Item
            The item.
        grade : Grade
            The count of the derivation that reached it.

        Returns
        -------
        bool
            Whether the item was queued at the count.
        """
        if self.recorded(item, grade):
            return False
        self.pending.setdefault(item, []).append(grade)
        rank = arrival_rank(next(self._arrivals), self._order)
        heapq.heappush(self._queue, (sum(grade), rank, item, grade))
        return True

    def conclude(
        self, rule: Rule, binding: Binding, premises: tuple[Item, ...]
    ) -> Iterator[tuple[Item, Grade, Sequence[Grade]]]:
        """The conclusions of a rule instance at every count its premises give.

        Parameters
        ----------
        rule : Rule
            The rule.
        binding : Binding
            The ground binding the premises share.
        premises : tuple of Item
            The admitted premise items, in premise order.

        Yields
        ------
        tuple of Item, Grade and Sequence of Grade
            The conclusion, a count within the budget that no recorded
            count dominates, and the premise counts that give it. A count
            beyond the budget is recorded as a cut instead.
        """
        self.spend_step()
        conclusion = self.chart.items.intern(
            rule.conclusion.family,
            tuple(evaluate_index(term, binding) for term in rule.conclusion.arguments),
        )
        if not self.allows(conclusion):
            return
        spent = self.spends(rule)
        options = [self.admitted[premise] for premise in premises]
        for chosen in itertools.product(*options):
            grade = rule_grade(spent, chosen, self.width)
            if not dominates(grade, self.budget):
                self.cuts.append((conclusion, grade))
                continue
            if self.offer(conclusion, grade):
                yield conclusion, grade, chosen

    def discoveries[T](
        self, inputs: Iterable[tuple[Item, T]]
    ) -> Iterator[tuple[Item, Grade, T | GradedInference]]:
        """Admit graded items in the order of their counts' sums.

        Parameters
        ----------
        inputs : Iterable of tuple of Item and T
            Ground input items with caller-provided evidence, each at the
            count zero.

        Yields
        ------
        tuple of Item, Grade, and T or GradedInference
            Each admitted item, its count, and its input occurrence or the
            rule instance with the premise counts that admitted it.
        """
        sources: dict[tuple[Item, Grade], T | GradedInference] = {}
        zero: Grade = (0,) * self.width
        for item, source in inputs:
            if self.offer(item, zero):
                sources[(item, zero)] = source
        for rule, constant in self.chart.constants():
            inference = BooleanInference(rule=rule, binding=constant, premises=())
            for conclusion, grade, chosen in self.conclude(rule, constant, ()):
                sources[(conclusion, grade)] = GradedInference(
                    inference=inference, grades=tuple(chosen)
                )
        by_premise = self.chart.presentation.rules_by_premise
        while self._queue:
            self.spend_step()
            _, _, item, grade = heapq.heappop(self._queue)
            self.pending[item].remove(grade)
            if any(dominates(known, grade) for known in self.admitted.get(item, ())):
                continue
            first = item not in self.admitted
            self.admitted.setdefault(item, []).append(grade)
            if first:
                self.chart.add(item)
            yield item, grade, sources[(item, grade)]
            for rule, position in by_premise.get(item.family, ()):
                if self.spend_trigger is not None:
                    self.spend_trigger()
                for binding, premises in self.chart.instances(
                    rule, position, item, self.admitted.__contains__
                ):
                    inference = BooleanInference(
                        rule=rule, binding=binding, premises=premises
                    )
                    for conclusion, reached, chosen in self.conclude(
                        rule, binding, premises
                    ):
                        sources[(conclusion, reached)] = GradedInference(
                            inference=inference, grades=tuple(chosen)
                        )

    def new_cut(self) -> tuple[Item, Grade] | None:
        """A cut whose conclusion no admitted count of its item dominates.

        Returns
        -------
        tuple of Item and Grade, or None
            The first such cut, or None when the closure refutes every item
            it lacks at every budget.
        """
        for item, grade in self.cuts:
            if not any(
                dominates(known, grade) for known in self.admitted.get(item, ())
            ):
                return item, grade
        return None


__all__ = ["GradedClosure", "GradedInference", "dominates", "rule_grade"]
