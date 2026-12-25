"""A deduction's guards and computed rule weights, evaluated as the agenda fires a rule.

A rule's guard (``#[guard=g]``) and computed weight (``#[weight=w]``) are
checked QIEC computations over the rule's matched telescope
(`quivers.qiec.rules.SideCondition`, `quivers.qiec.rules.ComputedRuleWeight`).
The reference machine calls them from the deduction's elaborated search;
the agenda engine calls the same computations on the bindings of each rule
firing:

* the guard decides whether the firing is a hyperedge at all, before any
  weight is read;
* the computed weight is the log weight of the application, multiplied
  under the semiring into the premises' weights, so gradients reach the
  premises through it.

The agenda's bindings are chart values (`DeductionPresentation.chart_term`);
`ChartGrounds` reads them back as the presentation's ground terms, which
the computations take: a position as an ``Int``, a term as its ground
value, and, at the deduction's ``Item`` type, as the item value
(`ItemValues`). A bound variable is named in the chart by its level and in
a ground term by the number of binders between it and its own, so a value
is read at the depth its variable has in the rule.

A rule an agenda plan specializes to a lazily instantiated entry
(`quivers.dsl.ast_nodes.plans`) stands for its source rule with some
variables fixed, so it runs its source rule's guard and computed weight on
its own bindings and the fixed ones.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Hashable, Mapping, Sequence

import torch

from quivers._values import HeldValue
from quivers.dsl.compiler._deduction_positions import BOUND_SYMBOL
from quivers.dsl.compiler._deduction_presentation import DeductionPresentation
from quivers.dsl.compiler._deduction_terms import TERM_ATOM_TAG, TERM_VARIABLE_TAG
from quivers.qiec._ground_values import TEXT_HEAD, text_ground
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.evaluator import Evaluator, RuntimeConstructor
from quivers.qiec.kinds import NAT, IndexBinder
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.rules import (
    Ground,
    Rule,
    _static,
    _variables,
    admits_image,
    scopes_hold,
)
from quivers.qiec.types import (
    INT,
    IndexConstructor,
    IndexProduct,
    IndexSum,
    IndexTerm,
    IndexVariable,
    TypeApplication,
    scalar_sort_type,
)
from quivers.qiec.types import index_variables
from quivers.stochastic.agenda import (
    Bindings,
    Completion,
    Wildcard,
    instantiate,
    match,
)
from quivers.stochastic.indexed import guard_holds
from quivers.stochastic.semiring import ChartSemiring

_LEVEL = re.compile(r"#v(\d+)\Z")
"""A bound variable's chart name: its level."""


class OperationError(ValueError):
    """A chart value no ground term of the presentation spells, or a weight out of range."""


class ChartGrounds:
    """The presentation's ground terms of chart values.

    Parameters
    ----------
    presented : DeductionPresentation
        The deduction's presentation, whose forms spell its head symbols
        in the chart.
    constructors : Mapping[str, ConstructorDecl] | None
        Checked item constructors keyed by their labels. These also name
        heads that only appear inside closed lexical meanings.

    Raises
    ------
    OperationError
        If two head symbols share one spelling, so a chart value would not
        say which it is.
    """

    def __init__(
        self,
        presented: DeductionPresentation,
        constructors: Mapping[str, ConstructorDecl] | None = None,
    ) -> None:
        self.binders = presented.binders
        self.atoms: dict[str, str] = {}
        self.numerals: dict[str, str] = {}
        self.products: list[str] = []
        self.applied: dict[str, str] = {}
        for head, form in presented.forms.items():
            if form.kind == "atom":
                self._claim(self.atoms, form.text, head)
            elif form.kind == "numeral":
                self._claim(self.numerals, str(int(form.text)), head)
            elif form.kind == "product":
                self.products.append(head)
            else:
                self._claim(self.applied, form.text, head)
        # A constructor used only in a lexical meaning under a binder is
        # checked in the item family even when no rule writes its form.
        for head, constructor in (constructors or {}).items():
            table = self.applied if constructor.fields else self.atoms
            table.setdefault(head, head)
        if len(self.products) > 1:
            raise OperationError(
                f"product heads {self.products!r} share one chart spelling"
            )

    @staticmethod
    def _claim(table: dict[str, str], spelling: str, head: str) -> None:
        """Record the head a spelling names.

        Parameters
        ----------
        table : dict[str, str]
            The spellings of one form kind.
        spelling : str
            The spelling.
        head : str
            The head symbol.

        Raises
        ------
        OperationError
            If another head has the spelling.
        """
        other = table.setdefault(spelling, head)
        if other != head:
            raise OperationError(
                f"head symbols {other!r} and {head!r} share the spelling {spelling!r}"
            )

    def ground(self, value: HeldValue, depth: int) -> Ground:
        """The ground term a chart value spells.

        Parameters
        ----------
        value : HeldValue
            A position or a chart term.
        depth : int
            The number of binders around the value in its item.

        Returns
        -------
        Ground
            A position as an ``int``, a string as its text ground, an atom
            as its head, an application as its head followed by its
            arguments' grounds.

        Raises
        ------
        OperationError
            If the value spells no ground term of the presentation.
        """
        if isinstance(value, bool) or not isinstance(value, (int, tuple)):
            raise OperationError(f"{value!r} is no chart term of the deduction")
        if isinstance(value, int):
            return value
        if not value:
            raise OperationError("an empty tuple is no chart term of the deduction")
        if len(value) == 2 and value[0] == TEXT_HEAD and isinstance(value[1], str):
            return text_ground(value[1])
        if len(value) == 2 and value[0] == TERM_ATOM_TAG:
            return self._head(self.atoms, value[1])
        if len(value) == 2 and value[0] == TERM_VARIABLE_TAG:
            level = _LEVEL.match(str(value[1]))
            if level is None or int(level.group(1)) >= depth:
                raise OperationError(f"{value!r} is no variable bound in its item")
            return (BOUND_SYMBOL, depth - 1 - int(level.group(1)))
        if len(value) == 2 and value[0] == "literal":
            return self._head(self.numerals, str(value[1]))
        if len(value) == 2 and value[0] == "product" and self.products:
            parts = value[1]
            assert isinstance(parts, tuple)
            return (
                self.products[0],
                *(self.ground(part, depth) for part in parts),
            )
        head = self._head(self.applied, value[0])
        if head in self.binders:
            _slot, *body = value[1:]
            return (
                head,
                (BOUND_SYMBOL, 0),
                *(self.ground(part, depth + 1) for part in body),
            )
        return (head, *(self.ground(part, depth) for part in value[1:]))

    @staticmethod
    def _head(table: Mapping[str, str], spelling: HeldValue) -> str:
        """The head symbol of a spelling.

        Parameters
        ----------
        table : Mapping[str, str]
            The spellings of one form kind.
        spelling : HeldValue
            The spelling.

        Returns
        -------
        str
            The head symbol.

        Raises
        ------
        OperationError
            If no head has the spelling.
        """
        head = table.get(spelling) if isinstance(spelling, str) else None
        if head is None:
            raise OperationError(f"{spelling!r} spells no head of the deduction")
        return head


class ItemValues:
    """The values of a deduction's ``Item`` family that ground terms denote.

    Parameters
    ----------
    family : FamilyDecl
        The deduction's item family.
    constructors : Sequence[ConstructorDecl]
        Its constructors, in family order.
    """

    def __init__(
        self, family: FamilyDecl, constructors: Sequence[ConstructorDecl]
    ) -> None:
        prefix = family.name.removesuffix("Item")
        self.type = TypeApplication(constructor=family.type_constructor, arguments=())
        self.constructors = {
            constructor.name.removeprefix(prefix): constructor
            for constructor in constructors
        }

    def value(self, ground: Ground) -> RuntimeConstructor:
        """The item value of a ground term.

        Parameters
        ----------
        ground : Ground
            A head, or a head applied to arguments.

        Returns
        -------
        RuntimeConstructor
            The value.

        Raises
        ------
        OperationError
            If the head is no constructor of the family, or takes another
            number of fields.
        """
        label, fields = (
            (ground, ())
            if isinstance(ground, str)
            else (ground[0], ground[1:])
            if isinstance(ground, tuple) and ground and isinstance(ground[0], str)
            else (None, ())
        )
        constructor = self.constructors.get(label) if label is not None else None
        if constructor is None or len(constructor.fields) != len(fields):
            raise OperationError(f"{ground!r} is no value of the deduction's items")
        return RuntimeConstructor(
            constructor=constructor.id,
            static_arguments=(),
            fields=tuple(
                torch.tensor(part, dtype=torch.int64)
                if declared.type == INT and isinstance(part, int)
                else self.value(part)
                for declared, part in zip(constructor.fields, fields, strict=True)
            ),
            result_type=self.type,
        )


def variable_depths(rule: Rule, binders: frozenset[str]) -> dict[str, int]:
    """The number of binders around each variable of a rule where it is bound.

    Parameters
    ----------
    rule : Rule
        The rule.
    binders : frozenset[str]
        The deduction's binder constructors.

    Returns
    -------
    dict[str, int]
        The depth of each variable of a premise or a view's pattern at its
        first occurrence.
    """
    depths: dict[str, int] = {}

    def visit(term: IndexTerm, depth: int) -> None:
        """Record the variables of a term.

        Parameters
        ----------
        term : IndexTerm
            The term.
        depth : int
            The binders around it.
        """
        if isinstance(term, IndexVariable):
            depths.setdefault(term.name, depth)
        elif isinstance(term, IndexSum | IndexProduct):
            for variable in index_variables(term):
                depths.setdefault(variable.name, depth)
        elif isinstance(term, IndexConstructor):
            inner = depth + 1 if term.name in binders else depth
            for position, argument in enumerate(term.arguments):
                visit(argument, depth if position == 0 else inner)

    for premise in rule.premises:
        for argument in premise.judgment.arguments:
            visit(argument, 0)
    for view in rule.views:
        visit(view.pattern, 0)
    return depths


def with_fixed(bindings: Bindings, fixed: Mapping[str, Hashable]) -> Bindings:
    """A specialized rule's firing read as a firing of its source rule.

    The variables a specialization fixed are terms over the specialized
    rule's own variables: a category the unifier chose is ground, and a
    premise that was a bare variable is the item the specialized premise
    spells, whose positions the firing binds. Each is instantiated by the
    firing's bindings.

    Parameters
    ----------
    bindings : Bindings
        The specialized rule's firing.
    fixed : Mapping[str, Hashable]
        The source rule's variables the specialization fixed, as chart
        patterns.

    Returns
    -------
    Bindings
        The source rule's bindings: the firing's and the fixed ones.

    Raises
    ------
    KeyError
        If a fixed pattern names a variable the firing does not bind.
    """
    return {
        **bindings,
        **{
            name: instantiate(value, bindings)
            if isinstance(value, tuple | Wildcard)
            else value
            for name, value in fixed.items()
        },
    }


def _grounded(
    grounds: ChartGrounds,
    depths: Mapping[str, int],
    names: Sequence[str],
    bindings: Mapping[str, HeldValue],
) -> dict[str, Ground]:
    """The ground values of a firing's variables.

    Parameters
    ----------
    grounds : ChartGrounds
        The reading of chart values.
    depths : Mapping[str, int]
        Each variable's binder depth.
    names : Sequence[str]
        The variables read.
    bindings : Mapping[str, HeldValue]
        The firing's chart values, the fixed ones included.

    Returns
    -------
    dict[str, Ground]
        Each read variable's ground value.

    Raises
    ------
    OperationError
        If a value spells no ground term of the presentation.
    """
    return {name: grounds.ground(bindings[name], depths.get(name, 0)) for name in names}


def rule_guard(
    presented: DeductionPresentation,
    rule: Rule,
    fixed: Mapping[str, HeldValue],
) -> Callable[[Bindings], bool]:
    """The side condition the agenda checks before a rule's firing is a hyperedge.

    It is the rule's guard and its scopes (`RuleScope`). A rule's views
    are matched before it (`rule_views`).

    Parameters
    ----------
    presented : DeductionPresentation
        The presentation holding the rule and its guard.
    rule : Rule
        The rule whose guard and scopes are read; for a specialized rule, its
        source. It has a guard or a scope.
    fixed : Mapping[str, HeldValue]
        The source rule's variables a specialization fixed, as chart values.

    Returns
    -------
    Callable[[Bindings], bool]
        Whether a firing's bindings satisfy the guard and the scopes.
    """
    condition = rule.side_condition
    assert condition is not None or rule.scopes
    grounds = ChartGrounds(presented)
    depths = variable_depths(rule, presented.binders)
    presentation = presented.presentation
    names = tuple(
        dict.fromkeys(
            (
                *(() if condition is None else condition.arguments),
                *(
                    name
                    for scope in rule.scopes
                    for name in (scope.variable, scope.bound)
                ),
            )
        )
    )

    def holds(bindings: Bindings) -> bool:
        """Evaluate the guard on one firing.

        Parameters
        ----------
        bindings : Bindings
            The firing's chart values.

        Returns
        -------
        bool
            The guard's value.

        Raises
        ------
        OperationError
            If a binding spells no ground term of the presentation.
        """
        values = _grounded(grounds, depths, names, with_fixed(bindings, fixed))
        return scopes_hold(rule, values) and guard_holds(presentation, rule, values)

    return holds


def rule_views(
    presented: DeductionPresentation,
    rule: Rule,
    fixed: Mapping[str, HeldValue],
) -> Completion:
    """What a rule's views bind once the agenda joins its premises.

    Parameters
    ----------
    presented : DeductionPresentation
        The presentation holding the rule and its views' computations.
    rule : Rule
        The rule whose views are matched; for a specialized rule, its
        source.
    fixed : Mapping[str, HeldValue]
        The source rule's variables a specialization fixed, as chart values.

    Returns
    -------
    Completion
        The bindings of a firing extended by each view's pattern, matched
        against the image of the value the view reads.
    """
    grounds = ChartGrounds(presented)
    depths = variable_depths(rule, presented.binders)
    presentation = presented.presentation
    (sort,) = presentation.index_sorts
    patterns = tuple(presented.chart_term(view.pattern) for view in rule.views)

    def complete(bindings: Bindings) -> Bindings | None:
        """Match every view of one firing.

        Parameters
        ----------
        bindings : Bindings
            The firing's chart values.

        Returns
        -------
        Bindings or None
            The bindings with what the patterns bind, or ``None`` when an
            image does not match its pattern.

        Raises
        ------
        OperationError
            If a binding spells no ground term of the presentation.
        """
        found = with_fixed(bindings, fixed)
        for view, pattern in zip(rule.views, patterns, strict=True):
            read = _grounded(grounds, depths, view.arguments, found)
            image = presentation.view_images(
                view, tuple(read[name] for name in view.arguments)
            )
            if not admits_image(view.pattern, image):
                return None
            # A number or a string is the chart's own value; any other image is
            # a term, which the chart spells.
            value = (
                image
                if isinstance(view.pattern, IndexVariable)
                and scalar_sort_type(view.pattern.sort) is not None
                else presented.chart_term(_static(image, sort))
            )
            matched = match(pattern, value, found)
            if matched is None:
                return None
            found = matched
        return found

    return Completion(
        binds=tuple(
            dict.fromkeys(
                variable.name
                for view in rule.views
                for variable in _variables(view.pattern)
            )
        ),
        complete=complete,
    )


def rule_computed_weight(
    presented: DeductionPresentation,
    rule: Rule,
    operation: NamedComputation,
    module: QiecModule,
    items: ItemValues,
    fixed: Mapping[str, HeldValue],
) -> Callable[[Bindings, tuple[torch.Tensor, ...], ChartSemiring], torch.Tensor]:
    """The weight function of a rule whose weight a checked computation supplies.

    Parameters
    ----------
    presented : DeductionPresentation
        The presentation holding the rule.
    rule : Rule
        The rule whose weight is read; for a specialized rule, its source.
    operation : NamedComputation
        The checked weight computation, taking the rule's telescope in order.
    module : QiecModule
        The checked module the computation's calls resolve in.
    items : ItemValues
        The deduction's item values, which term fields are passed as.
    fixed : Mapping[str, HeldValue]
        The source rule's variables a specialization fixed, as chart values.

    Returns
    -------
    Callable[[Bindings, tuple[torch.Tensor, ...], ChartSemiring], torch.Tensor]
        The firing's conclusion weight: the premises' weights times the
        computed log weight.
    """
    grounds = ChartGrounds(presented)
    depths = variable_depths(rule, presented.binders)
    binders = [binder for binder in rule.written if isinstance(binder, IndexBinder)]
    names = [binder.name for binder in binders]
    positional = [binder.sort == NAT for binder in binders]
    evaluator = Evaluator(module=module)

    def weight_fn(
        bindings: Bindings,
        premise_weights: tuple[torch.Tensor, ...],
        semiring: ChartSemiring,
    ) -> torch.Tensor:
        """The weight of one firing.

        Parameters
        ----------
        bindings : Bindings
            The firing's chart values.
        premise_weights : tuple[torch.Tensor, ...]
            Its premises' weights.
        semiring : ChartSemiring
            The run's semiring, whose carrier holds log weights.

        Returns
        -------
        torch.Tensor
            The conclusion's weight.

        Raises
        ------
        OperationError
            If the computed weight is NaN or positive infinity.
        """
        values = _grounded(grounds, depths, names, with_fixed(bindings, fixed))
        arguments = [
            values[name] if position else items.value(values[name])
            for name, position in zip(names, positional, strict=True)
        ]
        weight = evaluator.evaluate(
            operation.body, dict(zip(operation.parameters, arguments, strict=True))
        )
        assert isinstance(weight, torch.Tensor)
        if bool(weight.isnan()) or bool(weight.isposinf()):
            raise OperationError(
                f"computed rule weight of {rule.name!r} must be finite or "
                "negative infinity"
            )
        total = weight
        for factor in premise_weights:
            total = semiring.times(factor, total)
        return total

    return weight_fn


__all__ = [
    "ChartGrounds",
    "ItemValues",
    "OperationError",
    "rule_computed_weight",
    "rule_guard",
    "rule_views",
    "variable_depths",
    "with_fixed",
]
