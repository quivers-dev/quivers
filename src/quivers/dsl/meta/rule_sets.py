"""Reflect the rules of a composed deduction as data of the meta phase.

A ``static assert`` in the body of a deduction reads the deduction's rules
as ``rules``, a value of the meta library's family ``RuleSet``. The rules are
those of the deduction's presentation
(`quivers.dsl.compiler._deduction_presentation`), which every engine
searches: the rules of each signature the deduction extends, the instances of
its schemata, and its own. The structural laws taken through views, and the
operations they relate, are part of the value.

Terms are quoted from the presentation's index terms, whose shapes are few.
A data constructor is quoted by its declared name and the type it builds, not
by the label the presentation gives it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from quivers.dsl.ast_nodes._shared import OptionName
from quivers.dsl.ast_nodes.declarations import DeductionDecl
from quivers.dsl.ast_nodes.deduction_parts import LABEL_SEPARATOR, NAT_FIELD
from quivers.dsl.ast_nodes.qiec import QiecComputationDecl
from quivers.dsl.compiler._deduction_presentation import (
    TERM_ITEM,
    DeductionPresentation,
    DeductionRule,
    deduction_presentation,
)
from quivers.dsl.compiler._options import find_option
from quivers.dsl.deduction_data import variable_sorts
from quivers.dsl.meta.reflect import ReflectionError
from quivers.dsl.meta.universe import MetaUniverse
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.identifiers import FamilyId
from quivers.qiec.kinds import IndexBinder, IntSort, NatSort, TextSort, UserIndexSort
from quivers.qiec.names import split_module
from quivers.qiec.rules import ComputedRuleWeight, Judgment
from quivers.qiec.types import (
    IndexConstructor,
    IndexInstantiation,
    IndexLiteral,
    IndexSum,
    IndexTerm,
    IndexVariable,
)

ITEM_KIND = "Item"
"""The sort of a telescope variable that stands for an item."""


def reflect_rules(
    universe: MetaUniverse,
    deduction: DeductionDecl,
    computations: Mapping[str, QiecComputationDecl],
) -> tuple[RuntimeConstructor, DeductionPresentation]:
    """The rule set of a composed deduction as a ``RuleSet`` value.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    deduction : DeductionDecl
        The deduction, composed and with its data described.
    computations : Mapping[str, QiecComputationDecl]
        The module's computations by name, among them the rules' guards.

    Returns
    -------
    tuple of RuntimeConstructor and DeductionPresentation
        The value, and the presentation it quotes.

    Raises
    ------
    DeductionPresentationError
        If the deduction has no presentation.
    ReflectionError
        If a term of the presentation has no quoted form.
    """
    presented = deduction_presentation(deduction, defer_guards=True)
    return _Quoter(universe, deduction, presented, computations).rule_set(), presented


def _distance(scope: tuple[int, ...], space: int, index: int) -> int | None:
    """How many scoped variables lie between an occurrence and its own.

    Parameters
    ----------
    scope : tuple[int, ...]
        The space of each variable bound around the occurrence, outermost
        first.
    space : int
        The variable's space.
    index : int
        Its de Bruijn index in that space.

    Returns
    -------
    int or None
        The number of variables of every space bound inside its own, or
        ``None`` for a variable no scope binds.
    """
    own = [distance for distance, bound in enumerate(reversed(scope)) if bound == space]
    return own[index] if index < len(own) else None


class _Quoter:
    """Quote one deduction's presentation.

    Parameters
    ----------
    universe : MetaUniverse
        The meta universe.
    deduction : DeductionDecl
        The deduction.
    presented : DeductionPresentation
        Its presentation.
    computations : Mapping[str, QiecComputationDecl]
        The module's computations by name.
    """

    def __init__(
        self,
        universe: MetaUniverse,
        deduction: DeductionDecl,
        presented: DeductionPresentation,
        computations: Mapping[str, QiecComputationDecl],
    ) -> None:
        self.universe = universe
        self.deduction = deduction
        self.presented = presented
        self.computations = computations
        self.types = {data.key: data for data in deduction.data}
        self.variable_sorts = variable_sorts(deduction.data)
        self.slots = {
            (slot.symbol, slot.slot): slot.key for slot in deduction.data_slots
        }
        self.forms: dict[FamilyId, str] = {
            judgment.id: judgment.name for judgment in presented.presentation.judgments
        }
        self.origins = {
            origin.symbol: origin.origin for origin in deduction.rule_origins
        }
        # the kind of each variable of the rule being quoted
        self.kinds: dict[str, str] = {}

    def rule_set(self) -> RuntimeConstructor:
        """The whole presentation.

        Returns
        -------
        RuntimeConstructor
            The ``RuleSet`` value.
        """
        make = self.universe.make
        laws = self.presented.presentation.laws
        return make(
            "RuleSet",
            (
                self._seq(
                    (self._rule(item) for item in self.presented.rules), "RuleDesc"
                ),
                self._seq(
                    (
                        make(
                            "LawDesc",
                            (
                                law.local,
                                law.origin,
                                self.universe.strings(law.variables),
                                self._term(law.lhs, ITEM_KIND),
                                self._term(law.rhs, ITEM_KIND),
                            ),
                        )
                        for law in laws.laws
                    ),
                    "LawDesc",
                ),
                self._seq(
                    (
                        make(
                            "OperationDesc",
                            (
                                operation.name,
                                operation.origin,
                                self.universe.strings(operation.holes),
                                self._term(operation.template, ITEM_KIND),
                            ),
                        )
                        for operation in laws.operations
                    ),
                    "OperationDesc",
                ),
            ),
        )

    def _seq(
        self, items: Iterable[RuntimeConstructor], family: str
    ) -> RuntimeConstructor:
        """A sequence of values of one library family.

        Parameters
        ----------
        items : Iterable[RuntimeConstructor]
            The values.
        family : str
            The family's name.

        Returns
        -------
        RuntimeConstructor
            The ``Seq`` value.
        """
        return self.universe.seq(tuple(items), self.universe.family_type(family))

    def _rule(self, item: DeductionRule) -> RuntimeConstructor:
        """One rule.

        Parameters
        ----------
        item : DeductionRule
            The rule with its declaration.

        Returns
        -------
        RuntimeConstructor
            The ``RuleDesc`` value.
        """
        rule = item.rule
        self.kinds = {}
        premises = tuple(self._judgment(premise.judgment) for premise in rule.premises)
        conditions = self._conditions(item)
        conclusion = self._judgment(rule.conclusion)
        return self.universe.make(
            "RuleDesc",
            (
                rule.name,
                self.origins.get(item.source.name, self.deduction.name),
                self._seq(
                    tuple(
                        self._binder(binder)
                        for binder in rule.telescope
                        if isinstance(binder, IndexBinder)
                    ),
                    "SynBinder",
                ),
                self._seq(premises, "RuleTerm"),
                conclusion,
                self._seq(conditions, "RuleCondition"),
                self._weight(item),
            ),
        )

    def _judgment(self, judgment: Judgment) -> RuntimeConstructor:
        """A premise or a conclusion.

        Parameters
        ----------
        judgment : Judgment
            The judgment. One of the form `TERM_ITEM` is the item it holds,
            such as a premise that is a bare variable.

        Returns
        -------
        RuntimeConstructor
            The ``RuleTerm`` value.
        """
        head = self.forms[judgment.family]
        if head == TERM_ITEM:
            (item,) = judgment.arguments
            return self._term(item, ITEM_KIND)
        return self._applied(head, judgment.arguments)

    def _applied(
        self,
        symbol: str,
        arguments: tuple[IndexTerm, ...],
        scope: tuple[int, ...] = (),
    ) -> RuntimeConstructor:
        """A symbol of the deduction, or a data constructor, at arguments.

        Parameters
        ----------
        symbol : str
            The symbol, or the constructor's label.
        arguments : tuple[IndexTerm, ...]
            Its arguments.
        scope : tuple[int, ...]
            The space of each variable bound around it in the item,
            outermost first.

        Returns
        -------
        RuntimeConstructor
            The ``RuleApply`` or ``RuleData`` value.
        """
        if LABEL_SEPARATOR not in symbol:
            return self.universe.make(
                "RuleApply",
                (
                    symbol,
                    self._seq(
                        (
                            self._term(
                                argument,
                                self.slots.get((symbol, slot), ITEM_KIND),
                                scope,
                            )
                            for slot, argument in enumerate(arguments)
                        ),
                        "RuleTerm",
                    ),
                ),
            )
        key, _, name = symbol.rpartition(LABEL_SEPARATOR)
        constructor = next(
            item for item in self.types[key].constructors if item.name == name
        )
        return self.universe.make(
            "RuleData",
            (
                key,
                split_module(name)[1],
                self._seq(
                    (
                        self._reference(argument, referred, scope)
                        if referred
                        else self._term(
                            argument,
                            kind,
                            (*scope, *map(self.variable_sorts.index, bound)),
                        )
                        for argument, kind, bound, referred in zip(
                            arguments,
                            constructor.fields,
                            constructor.binds or ((),) * len(arguments),
                            constructor.references or ("",) * len(arguments),
                            strict=True,
                        )
                    ),
                    "RuleTerm",
                ),
            ),
        )

    def _reference(
        self, term: IndexTerm, sort: str, scope: tuple[int, ...]
    ) -> RuntimeConstructor:
        """An argument of an index sort, which names a variable.

        Parameters
        ----------
        term : IndexTerm
            The argument.
        sort : str
            The index sort.
        scope : tuple[int, ...]
            The space of each variable bound around it, outermost first.

        Returns
        -------
        RuntimeConstructor
            A ``RuleBound`` for a variable a scope binds, and the argument
            as a position otherwise.
        """
        if (
            isinstance(term, IndexLiteral)
            and isinstance(term.value, int)
            and sort in self.variable_sorts
        ):
            distance = _distance(scope, self.variable_sorts.index(sort), term.value)
            if distance is not None:
                return self.universe.make("RuleBound", (distance,))
        return self._term(term, NAT_FIELD, scope)

    def _term(
        self, term: IndexTerm, kind: str, scope: tuple[int, ...] = ()
    ) -> RuntimeConstructor:
        """A term filling a slot of a known kind.

        Parameters
        ----------
        term : IndexTerm
            The term.
        kind : str
            The key of the data type the slot holds, or `ITEM_KIND`.
        scope : tuple[int, ...]
            The space of each variable bound around the term in the item,
            outermost first. A variable written ``A[x]`` at all of them, in order, is
            presented as ``A``, and is quoted at them.

        Returns
        -------
        RuntimeConstructor
            The ``RuleTerm`` value.

        Raises
        ------
        ReflectionError
            If the term has a shape no rule pattern is read into.
        """
        make = self.universe.make
        if isinstance(term, IndexVariable):
            bound = (
                range(len(scope) - 1, -1, -1)
                if isinstance(term.sort, UserIndexSort)
                else ()
            )
            return self._variable(
                term,
                (self.universe.make("RuleBound", (index,)) for index in bound),
                kind,
            )
        if isinstance(term, IndexLiteral):
            if isinstance(term.sort, UserIndexSort):
                assert isinstance(term.value, str)
                return self._applied(term.value, ())
            if isinstance(term.value, str):
                return make("RuleText", (term.value,))
            return make("RuleNumber", (int(term.value),))
        if isinstance(term, IndexConstructor):
            space = (
                term.sort.variable_space(term.name)
                if isinstance(term.sort, UserIndexSort)
                else None
            )
            if space is not None:
                (index,) = term.arguments
                if isinstance(index, IndexLiteral):
                    distance = _distance(scope, space, int(index.value))
                    if distance is not None:
                        return make("RuleBound", (distance,))
            return self._applied(term.name, term.arguments, scope)
        if isinstance(term, IndexInstantiation) and isinstance(
            term.body, IndexVariable
        ):
            return self._variable(
                term.body,
                (
                    self._term(value, parameter.rpartition(LABEL_SEPARATOR)[0], scope)
                    for value, parameter in zip(
                        term.values, term.parameters, strict=True
                    )
                ),
                kind,
            )
        if isinstance(term, IndexSum) and len(term.terms) == 1:
            (variable,) = term.terms
            if isinstance(variable, IndexVariable):
                return make("RuleOffset", (variable.name, term.constant))
        raise ReflectionError(f"the rule pattern {term!r} has no quoted form")

    def _variable(
        self,
        variable: IndexVariable,
        values: Iterable[RuntimeConstructor],
        kind: str,
    ) -> RuntimeConstructor:
        """A variable of a rule or a law, at the values it is instantiated at.

        Parameters
        ----------
        variable : IndexVariable
            The variable.
        values : Iterable[RuntimeConstructor]
            The quoted value of each scope parameter, outermost first.
        kind : str
            The kind of the slot it fills, recorded as the variable's.

        Returns
        -------
        RuntimeConstructor
            The ``RuleVariable`` value.
        """
        self.kinds[variable.name] = kind
        return self.universe.make(
            "RuleVariable",
            (
                variable.name,
                self._seq(values, "RuleTerm"),
            ),
        )

    def _binder(self, binder: IndexBinder) -> RuntimeConstructor:
        """A variable of a rule's telescope.

        Parameters
        ----------
        binder : IndexBinder
            The binder.

        Returns
        -------
        RuntimeConstructor
            The ``SynBinder`` value: a position has the sort ``Nat``, and
            another variable the sort named by its scalar type, by the data
            type it ranges over, or by `ITEM_KIND`.
        """
        if isinstance(binder.sort, NatSort):
            sort = self.universe.make("SortNat")
        elif isinstance(binder.sort, IntSort):
            sort = self.universe.make("SortNamed", ("Int",))
        elif isinstance(binder.sort, TextSort):
            sort = self.universe.make("SortNamed", ("String",))
        else:
            sort = self.universe.make("SortNamed", (self.kinds[binder.name],))
        return self.universe.make("BindIndex", (binder.name, sort))

    def _conditions(self, item: DeductionRule) -> tuple[RuntimeConstructor, ...]:
        """What a rule requires or spends beside its premises.

        Parameters
        ----------
        item : DeductionRule
            The rule with its declaration.

        Returns
        -------
        tuple[RuntimeConstructor, ...]
            The patterns read through views in the order they bind, the
            values the conclusion computes, the scopes, the guard, and the
            budgets.
        """
        make = self.universe.make
        conditions = [
            make(
                "RuleComputed",
                (
                    written.computation,
                    view.hidden,
                    self.universe.strings(view.arguments),
                ),
            )
            if written.view is None
            else make(
                "RuleViewed",
                (
                    written.view.operation,
                    view.hidden,
                    self._term(view.pattern, written.codomain),
                ),
            )
            for written, view in zip(item.source.views, item.rule.views, strict=True)
        ]
        conditions.extend(
            make(
                "RuleScoped",
                (scope.variable, scope.bound, self.variable_sorts[scope.space]),
            )
            for scope in item.rule.scopes
        )
        guard = find_option(item.source.options, "guard")
        if guard is not None and isinstance(guard.value, OptionName):
            name = guard.value.value
            conditions.append(
                make(
                    "RuleGuard",
                    (
                        name,
                        self.universe.strings(
                            tuple(
                                parameter.name
                                for parameter in self.computations[name].parameters
                            )
                        ),
                    ),
                )
            )
        conditions.extend(make("RuleSpends", (budget,)) for budget in item.budgets)
        return tuple(conditions)

    def _weight(self, item: DeductionRule) -> RuntimeConstructor:
        """The weight of a rule's applications.

        Parameters
        ----------
        item : DeductionRule
            The rule with its declaration.

        Returns
        -------
        RuntimeConstructor
            The ``RuleWeight`` value. A learned weight is named by the weight
            family the rule shares, by the rule, or by the parent whose
            weight it reads.
        """
        weight = item.rule.weight
        if isinstance(weight, ComputedRuleWeight):
            return self.universe.make("RuleComputedWeight", (weight.operation,))
        if weight is None:
            return self.universe.make("RuleUnitWeight")
        name = item.shared or (item.source.name if item.learnable else item.parent)
        assert name is not None
        return self.universe.make("RuleLearnedWeight", (name,))


__all__: list[str] = []
