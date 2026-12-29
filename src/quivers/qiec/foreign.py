"""What a foreign handler computes, stated as data on its declaration.

A foreign handler's clauses run in a runtime provider, so its
declaration says what they compute, and the provider builds them from
that statement and from nothing else; in particular never from the
handler's name. A search that sums its shots and a collector that
multiplies the weights of one derivation carry the semiring they work
in as a `KernelSemiring`: a member of the algebra hierarchy of
`quivers.core.algebras`, named by the subject of its law claims, with
the kernel type that holds its elements. The provider asks the member
for the laws the handler relies on and refuses a member that does not
establish them.

The elements of a kernel semiring are numbers of the machine, so the
operations apply the member's own operations to them: a real or log weight
in its own dtype, keeping its gradient, and a truth value or a count in
``float64`` and back. The conversion is exact or refused: a natural number
is exact in ``float64`` below ``2 / eps``, the bound beyond which the
counting algebra refuses its own closure, and a truth value is ``0`` or
``1``.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Literal

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_VALUE
from quivers.core.algebras import (
    Semiring,
)
from quivers.core.laws import (
    PLUS_ASSOCIATIVE,
    PLUS_COMMUTATIVE,
    PLUS_UNIT,
    TIMES_ASSOCIATIVE,
    TIMES_UNIT,
    ClaimSubject,
    Law,
)
from quivers._positions import demand
from quivers.qiec._kernel_algebras import KERNEL_ALGEBRAS
from quivers.qiec._models import QiecModel
from quivers.qiec._relation_layout import relation_layout
from quivers.qiec.contracts import ParameterId, PresentationId
from quivers.qiec.identifiers import ComputationId, ConstructorId
from quivers.qiec.numbers import NumberDomain, machine_value
from quivers.qiec.canonical import LOG_WEIGHT
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL as REAL_TYPE,
    STRING,
    IndexVariable,
    TypeApplication,
    TypeExpr,
)

if TYPE_CHECKING:
    from quivers.structural.signature import Signature
    from quivers.structural.theories.judgments import JudgmentForm, JudgmentRule

    from quivers.qiec._span_finiteness import SpanOrder
    from quivers.qiec.rules import RulePresentation
    from quivers.stochastic.planning import Plan, RuleJoin
else:
    Signature = JudgmentForm = JudgmentRule = dx.Model


KERNEL_CARRIERS: tuple[TypeExpr, ...] = (LOG_WEIGHT, REAL_TYPE, BOOL, INT)
"""The kernel types that hold the element of a kernel semiring."""

type KernelValue = bool | int | float
"""A literal element of a kernel scalar type, as elaboration writes it."""

type LexicalField = int | str | tuple[LexicalField, ...]
"""A ground field of a lexical span: a position, an atom, or an application."""

EXACT_COUNT = 2.0 / torch.finfo(torch.float64).eps
"""The bound below which every natural number is exact in ``float64``."""


class MissingLaw(ValueError):
    """A handler relies on a law its semiring does not establish."""


class InexactKernelValue(ValueError):
    """A kernel value has no exact image in the semiring's tensors."""


class KernelSemiring(QiecModel):
    """A semiring of the algebra hierarchy acting on one kernel type.

    Parameters
    ----------
    algebra : ClaimSubject
        The semiring, named by the subject its law claims are about; a
        key of `KERNEL_ALGEBRAS`.
    carrier : TypeExpr
        The kernel type of its elements, one of `KERNEL_CARRIERS`.

    Raises
    ------
    didactic.api.ValidationError
        If the subject names no shipped semiring with a scalar carrier,
        the carrier is not a kernel scalar type, or the semiring's zero
        or unit has no exact element of the carrier.
    """

    algebra: ClaimSubject
    carrier: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require a known semiring whose zero and unit the carrier holds.

        Raises
        ------
        ValueError
            If any requirement fails.
        """
        if self.algebra.kind != "algebra" or self.algebra.name not in KERNEL_ALGEBRAS:
            raise ValueError(
                f"{self.algebra.name!r} is not a semiring with a scalar carrier; "
                f"the kernel semirings are {', '.join(sorted(KERNEL_ALGEBRAS))}"
            )
        if self.carrier not in KERNEL_CARRIERS:
            raise ValueError(
                "a kernel semiring's elements are LogWeight, Real, Bool or Int"
            )
        member = KERNEL_ALGEBRAS[self.algebra.name]
        try:
            self.value(torch.tensor(member.zero, dtype=torch.float64), NumberDomain())
            self.value(torch.tensor(member.unit, dtype=torch.float64), NumberDomain())
        except InexactKernelValue as error:
            raise ValueError(
                f"{member.name} has no zero and unit in the carrier: {error}"
            ) from error

    @classmethod
    def of(cls, member: Semiring, carrier: TypeExpr) -> KernelSemiring:
        """The kernel semiring of a shipped member on a carrier.

        Parameters
        ----------
        member : Semiring
            A value of `KERNEL_ALGEBRAS`.
        carrier : TypeExpr
            The kernel type of its elements.

        Returns
        -------
        KernelSemiring
            The record.
        """
        return cls(algebra=member.subject, carrier=carrier)

    @property
    def member(self) -> Semiring:
        """The semiring.

        Returns
        -------
        Semiring
            The shipped member the record names.
        """
        return KERNEL_ALGEBRAS[self.algebra.name]

    @property
    def exact(self) -> bool:
        """Whether the carrier's arithmetic is exact.

        Returns
        -------
        bool
            True for truth values and natural numbers, whose operations
            are exact within `EXACT_COUNT`; false for real and log weights,
            whose operations round.
        """
        return self.carrier in (BOOL, INT)

    @property
    def log_weights(self) -> bool:
        """Whether the elements are log weights, so a learned log weight is one.

        Returns
        -------
        bool
            True when the carrier is ``LogWeight``.
        """
        return self.carrier == LOG_WEIGHT

    def require(self, laws: Sequence[Law], what: str) -> None:
        """Require the semiring to establish the laws a handler relies on.

        Parameters
        ----------
        laws : Sequence of Law
            The laws.
        what : str
            The handler, for the diagnostic.

        Raises
        ------
        MissingLaw
            If a law is not claimed with a proved or decided status.
        """
        member = self.member
        for law in laws:
            if not member.establishes(law):
                status = (
                    member.claim(law).status.value
                    if law in member.laws()
                    else "not claimed"
                )
                raise MissingLaw(
                    f"{what} relies on {law.name!r}, which {member.name} "
                    f"does not establish ({status})"
                )

    def tensor(self, value: torch.Tensor) -> torch.Tensor:
        """An element as the member's operations take it.

        Parameters
        ----------
        value : torch.Tensor
            An element of the carrier, or a tensor of them, as the
            machine holds it.

        Returns
        -------
        torch.Tensor
            The same numbers: a real or log weight in its own dtype, so
            its gradient is kept; a truth value or a count in ``float64``,
            exact below `EXACT_COUNT`.

        Raises
        ------
        InexactKernelValue
            If the value is not a tensor of the carrier's kind, a count
            reaches `EXACT_COUNT`, or an entry is not in the semiring's
            carrier.
        """
        if not isinstance(value, torch.Tensor):
            raise InexactKernelValue(f"{value!r} is not a number of the machine")
        if self.carrier in (BOOL, INT):
            if value.is_floating_point():
                raise InexactKernelValue(f"{value!r} is not a truth value or a count")
            found = value.to(torch.float64)
            if self.carrier == INT:
                demand(
                    found.abs() < EXACT_COUNT,
                    lambda: InexactKernelValue(
                        f"a count reaches {EXACT_COUNT:.0f}, beyond which it is "
                        "not exact"
                    ),
                )
        else:
            if not value.is_floating_point():
                raise InexactKernelValue(f"{value!r} is not a real number")
            found = value
        member = self.member
        demand(
            member.contains(found),
            lambda: InexactKernelValue(f"an entry is not an element of {member.name}"),
        )
        return found

    def value(self, found: torch.Tensor, numbers: NumberDomain) -> torch.Tensor:
        """The element of the carrier a tensor of the member holds.

        Parameters
        ----------
        found : torch.Tensor
            Elements of the semiring.
        numbers : NumberDomain
            The run's numbers.

        Returns
        -------
        torch.Tensor
            The elements in the carrier's dtype: ``bool`` for truth values,
            ``int64`` for counts, and the run's real dtype otherwise, which
            keeps the gradient.

        Raises
        ------
        InexactKernelValue
            If an entry has no exact element of the carrier: a truth value
            other than ``0`` or ``1``, or a number that is not a natural
            number below `EXACT_COUNT`.
        """
        if self.carrier == BOOL:
            demand(
                (found == 0) | (found == 1),
                lambda: InexactKernelValue("an entry is not a truth value"),
            )
            return found != 0
        if self.carrier == INT:
            demand(
                (found == torch.round(found)) & (found.abs() < EXACT_COUNT),
                lambda: InexactKernelValue(
                    f"an entry is not a count below {EXACT_COUNT:.0f}"
                ),
            )
            return found.to(torch.int64)
        return numbers.real_of(found)

    def zero(self) -> KernelValue:
        """The additive identity, as a literal of the carrier.

        Returns
        -------
        KernelValue
            The semiring's zero.
        """
        return self._literal(self.member.zero)

    def unit(self) -> KernelValue:
        """The multiplicative identity, as a literal of the carrier.

        Returns
        -------
        KernelValue
            The semiring's unit.
        """
        return self._literal(self.member.unit)

    def _literal(self, element: float) -> KernelValue:
        """A constant of the member as a literal of the carrier.

        Parameters
        ----------
        element : float
            The constant.

        Returns
        -------
        KernelValue
            The literal.
        """
        found = self.value(torch.tensor(element, dtype=torch.float64), NumberDomain())
        return found.item()

    def plus(
        self, values: Sequence[torch.Tensor], numbers: NumberDomain
    ) -> torch.Tensor:
        """The sum of elements in their order.

        Parameters
        ----------
        values : Sequence of torch.Tensor
            Elements of one shape.
        numbers : NumberDomain
            The run's numbers.

        Returns
        -------
        torch.Tensor
            Their sum, by the member's ``join``; the zero for none.
        """
        if not values:
            zero = machine_value(self.carrier, self.zero(), numbers)
            assert isinstance(zero, torch.Tensor)
            return zero
        stacked = torch.stack([self.tensor(value) for value in values])
        return self.value(self.member.join(stacked, 0), numbers)

    def join(
        self, values: torch.Tensor, dim: int, numbers: NumberDomain
    ) -> torch.Tensor:
        """The sums of elements along one axis.

        Parameters
        ----------
        values : torch.Tensor
            Elements of the carrier.
        dim : int
            The axis, not empty.
        numbers : NumberDomain
            The run's numbers.

        Returns
        -------
        torch.Tensor
            The sums, by the member's ``join``.
        """
        return self.value(self.member.join(self.tensor(values), dim), numbers)

    def times(
        self, left: torch.Tensor, right: torch.Tensor, numbers: NumberDomain
    ) -> torch.Tensor:
        """The product of two elements, entrywise over tensors of them.

        Parameters
        ----------
        left : torch.Tensor
            The left factor; a scalar broadcasts over a tensor.
        right : torch.Tensor
            The right factor.
        numbers : NumberDomain
            The run's numbers.

        Returns
        -------
        torch.Tensor
            ``left * right`` by the member's ``tensor_op``.
        """
        return self.value(
            self.member.tensor_op(self.tensor(left), self.tensor(right)), numbers
        )


SUM_LAWS: tuple[Law, ...] = (PLUS_ASSOCIATIVE, PLUS_COMMUTATIVE, PLUS_UNIT)
"""What a search relies on: the sum over a set of derivations is defined
by commutativity and associativity, whatever the enumeration order and
the nesting of choices, and an empty choice contributes the unit of the
sum."""

PRODUCT_LAWS: tuple[Law, ...] = (TIMES_ASSOCIATIVE, TIMES_UNIT)
"""What a collector relies on: the product of a derivation's weights is
taken in premise order from the unit, so it needs associativity and the
unit and not commutativity."""


class SemiringSum(QiecModel):
    """A search: resume once per alternative and sum what the shots answer.

    The handled computation answers its value with the product a
    collector inside it accumulated; a completed shot answers that
    product with the count one, an empty choice answers the zero with
    the count zero, and a choice answers the sum of its shots' weights
    with the sum of their counts. The answer is thus the semiring sum
    over the completed derivations and their number, the second being
    the counting semiring's sum of ones: a structural count that no
    weight can change.

    Parameters
    ----------
    semiring : KernelSemiring
        The semiring of the sum.
    tag : str
        Always ``"semiring-sum"``.
    """

    semiring: KernelSemiring = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["semiring-sum"] = "semiring-sum"

    @property
    def laws(self) -> tuple[Law, ...]:
        """The laws the handler relies on.

        Returns
        -------
        tuple of Law
            `SUM_LAWS`.
        """
        return SUM_LAWS


class SemiringProduct(QiecModel):
    """A collector: multiply every weight added in the scope, in order.

    Parameters
    ----------
    semiring : KernelSemiring
        The semiring of the product, applied entrywise to tensors of its
        elements.
    forkable : bool
        Whether an unrestricted resumption may capture an installation,
        each shot continuing from its own copy of the product so far;
        a search inside the scope needs it.
    tag : str
        Always ``"semiring-product"``.
    """

    semiring: KernelSemiring = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    forkable: bool = False
    tag: Literal["semiring-product"] = "semiring-product"

    @property
    def laws(self) -> tuple[Law, ...]:
        """The laws the handler relies on.

        Returns
        -------
        tuple of Law
            `PRODUCT_LAWS`.
        """
        return PRODUCT_LAWS


type EnumerationReduction = Literal[
    "logsumexp", "sum", "mean", "table", "log_expectation"
]
"""How an enumeration aggregates its shots."""


class Enumeration(QiecModel):
    """An enumeration of a finite draw: resume once per support value.

    Parameters
    ----------
    grouped : bool
        Whether the handler answers one weight per group position.
    reduction : EnumerationReduction
        ``"logsumexp"`` for the log of the summed weights, ``"sum"`` or
        ``"mean"`` for those of the shots' values, ``"table"`` for the
        shots themselves, one per support value. ``"log_expectation"``
        aggregates scalar log scores, with ``LogWeight`` as both the
        scope's input and output type.
    tag : str
        Always ``"enumeration"``.
    """

    grouped: bool = False
    reduction: EnumerationReduction = "logsumexp"
    tag: Literal["enumeration"] = "enumeration"

    @dx.model_validator()
    def _validate_reduction(self) -> None:
        """Require one scalar answer for a log expectation.

        Raises
        ------
        ValueError
            If a log expectation is configured to preserve group positions.
        """
        if self.reduction == "log_expectation" and self.grouped:
            raise ValueError("log expectation enumeration is ungrouped")


class Settlement(QiecModel):
    """A stop of an iteration: answer its value only when the stop certifies it.

    The handled operation carries the value, whether the stop certifies
    it, and the residual of the last two iterates. A certified stop is
    answered with the value; any other is a stop by a control, which
    the provider refuses or reports as unestablished, as the caller's
    failure policy says.

    Parameters
    ----------
    semiring : KernelSemiring
        The semiring of the value, which fixes its metric.
    tag : str
        Always ``"settlement"``.
    """

    semiring: KernelSemiring = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["settlement"] = "settlement"


DEDUCTION_OUTCOME_KEYS = frozenset({"item", "category", "form"})


class DeductionLinearGoal(QiecModel):
    """Solve the full-span weight of one checked lexical linear system.

    Parameters
    ----------
    presentation
        The nominal span rules. The native adapter admits unary cycles
        and binary rules whose two spans concatenate. Lexical spans
        have width one and the presentation has no other axiom widths.
    lexicon
        The ordered pairs of token and atomic category. Their live log
        weights occupy the first slots of the operation's weight vector.
    parameters
        The distinct nominal rule-weight slots, in their vector order.
    start
        The requested final category, or None to sum all full-span items.
    """

    presentation: QiecModel = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    lexicon: tuple[tuple[str, str], ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameters: tuple[ParameterId, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    start: str | None
    tag: Literal["deduction-linear-goal"] = "deduction-linear-goal"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check the lexical metadata and its exact plan before attachment.

        Raises
        ------
        ValueError
            If the checked recurrence, weight addresses, or lexical inputs
            do not admit the native span plan.
        """
        from quivers.qiec.rules import RulePresentation

        presentation = self.presentation
        if not isinstance(presentation, RulePresentation) or (
            presentation.id != PresentationId.derive(presentation.name)
        ):
            raise ValueError(
                "a linear deduction goal needs its nominal rule presentation"
            )
        if presentation.computed_weight_rules:
            raise ValueError(
                "linear deduction goals cannot execute computed rule weights"
            )
        expected = tuple(
            dict.fromkeys(
                rule.weight
                for rule in presentation.rules
                if isinstance(rule.weight, ParameterId)
            )
        )
        if expected != self.parameters:
            raise ValueError(
                "linear deduction rule-weight addresses do not match its rules"
            )
        prepared = self.plan
        assert prepared.span is not None
        categories = set(prepared.span.categories)
        if (
            not isinstance(self.lexicon, tuple)
            or not self.lexicon
            or any(
                not isinstance(entry, tuple)
                or len(entry) != 2
                or not all(isinstance(field, str) for field in entry)
                or (entry[1],) not in categories
                for entry in self.lexicon
            )
            or (self.start is not None and (self.start,) not in categories)
        ):
            raise ValueError(
                "linear deduction lexical categories do not match its rules"
            )

    @cached_property
    def plan(self) -> Plan:
        """Select the existing exact span executor for the checked recurrence.

        Returns
        -------
        Plan
            The rule and accuracy contract shared by successive runs.

        Raises
        ------
        ValueError
            If the presentation cannot use the checked linear span closure.
        """
        from quivers.qiec.linear_deduction import prepare_linear_goal
        from quivers.qiec.rules import RulePresentation

        assert isinstance(self.presentation, RulePresentation)
        return prepare_linear_goal(self.presentation)


class DeductionOutcomes(QiecModel):
    """A finite lexical LogProb chart returning typed weighted outcomes.

    The operation receives a token tensor, the corresponding lexical
    entries' category and optional form values in lexicon order, the log
    weights of those entries and the listed rule parameters, and the
    structural key and normalization choices. Lexical occurrences have
    positive width one. Ground rules may supply fixed ordered spans, including empty spans.
    Other rules concatenate contiguous spans, and any edge preserving
    width advances in an acyclic graph on category keys. The pair of
    span width and category rank increases strictly along every edge.

    Parameters
    ----------
    presentation
        The checked `RulePresentation`. Its model base in the annotation
        keeps the rule checker's dependency on effects acyclic at import.
    words
        One word per lexical row, preserving distinct occurrences.
    parameters
        Rule parameters supplied after the lexical weights, in order.
    span
        The name of the single lexical judgment and corresponding item
        constructor, whose fields are the endpoints, category, and any form.
    start
        The start category, or ``None`` to accept all full-span items.
    item_type
        The runtime constructor family for the span and its data fields.
    item_constructors
        Term labels and constructor identities, including data fields.
    data_types
        The closed type of each data label. Other labels build items.
    empty, entry
        The constructors of the result family. An entry has a key of
        ``item_type``, its log weight as ``Real``, and the remaining entries.
    """

    presentation: QiecModel = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    words: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    parameters: tuple[ParameterId, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    span: str
    start: str | None = None
    item_type: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    item_constructors: tuple[tuple[str, ConstructorId], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    empty: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    entry: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    data_types: tuple[tuple[str, TypeApplication], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["deduction-outcomes"] = "deduction-outcomes"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Verify that the carried presentation satisfies the finite span contract.

        Raises
        ------
        ValueError
            If the presentation, lexical slot, rule spans or weight address
            mapping fall outside this fragment.
        """
        from quivers.qiec.kinds import NAT, IndexBinder, UserIndexSort
        from quivers.qiec.rules import RulePresentation

        presentation = self.presentation
        if not isinstance(presentation, RulePresentation):
            raise ValueError("deduction outcomes require a checked rule presentation")
        if presentation.equations:
            raise ValueError("deduction outcomes do not interpret proof equations")
        if presentation.conditions:
            from quivers.qiec._deduction_guards import (
                _TermGuard,
                _check_guard_body,
                _matched_arguments,
                check_total_callees,
            )

            used = {
                view.computation for rule in presentation.rules for view in rule.views
            }
            for rule in presentation.rules:
                condition = rule.side_condition
                if condition is None:
                    continue
                guard = presentation.conditions_by_id[condition.computation]
                if condition.arguments != _matched_arguments(rule, guard):
                    fields = (
                        "ordered matched values"
                        if isinstance(guard, _TermGuard)
                        else "ordered matched Int fields"
                    )
                    raise ValueError(f"deduction outcome guards require the {fields}")
                used.add(condition.computation)
            if used != presentation.conditions_by_id.keys():
                raise ValueError("deduction outcomes carry unused rule guard bodies")
            for guard in presentation.conditions:
                if isinstance(guard, _TermGuard):
                    if guard.item_type != self.item_type:
                        raise ValueError(
                            "deduction outcome guard must read the checked item family"
                        )
                else:
                    abstract = {item.id: item for item in presentation.abstract}
                    total = {item.id: item for item in presentation.total}
                    _check_guard_body(guard, abstract=abstract, total=total)
                    check_total_callees(guard, total, abstract=abstract)
        if len(presentation.judgments) != 1 or len(presentation.axioms) != 1:
            raise ValueError("deduction outcomes require one lexical span judgment")
        (form,) = presentation.judgments
        (slot,) = presentation.axioms
        sorts = tuple(
            binder.sort for binder in form.indices if isinstance(binder, IndexBinder)
        )
        if (
            form.name != self.span
            or len(sorts) not in (3, 4)
            or sorts[:2] != (NAT, NAT)
            or not all(isinstance(sort, UserIndexSort) for sort in sorts[2:])
            or slot.judgment.family != form.id
            or tuple(field.type for field in slot.values) != (STRING,)
        ):
            raise ValueError("deduction outcomes require one lexical span judgment")
        bindings = tuple(
            index.name
            for index in slot.judgment.arguments
            if isinstance(index, IndexVariable)
        )
        if len(bindings) != len(sorts) or bindings != tuple(
            binder.name for binder in slot.telescope
        ):
            raise ValueError(
                "deduction outcome axioms must bind ordered span arguments"
            )
        names = dict(self.item_constructors)
        if (
            self.span not in names
            or len(names) != len(self.item_constructors)
            or len(
                {
                    (identity, dict(self.data_types).get(label, self.item_type))
                    for label, identity in self.item_constructors
                }
            )
            != len(names)
            or self.entry == self.empty
        ):
            raise ValueError("deduction outcomes require distinct typed constructors")
        if presentation.computed_weight_rules:
            raise ValueError("deduction outcomes cannot execute computed rule weights")
        parameters = {
            rule.weight
            for rule in presentation.rules
            if isinstance(rule.weight, ParameterId)
        }
        if (
            len(set(self.parameters)) != len(self.parameters)
            or set(self.parameters) != parameters
            or slot.weight is not None
        ):
            raise ValueError(
                "deduction outcomes require exactly the rule weight addresses"
            )
        _ = self.span_order

    @cached_property
    def span_order(self) -> SpanOrder:
        """Certify finite grounding of this presentation.

        Returns
        -------
        SpanOrder
            The strict endpoint-width and category-rank order.
        """
        from quivers.qiec._span_finiteness import certify_span_order
        from quivers.qiec.rules import RulePresentation

        assert isinstance(self.presentation, RulePresentation)
        return certify_span_order(self.presentation)

    @property
    def unary_height(self) -> int:
        """Measure chains using only unary transitions.

        Returns
        -------
        int
            The longest chain in the certified unary category graph.
        """
        return self.span_order.unary_height

    @cached_property
    def _item_outcome_joins(self) -> tuple[RuleJoin, ...]:
        """Describe the indexed forest's join strategy once per descriptor.

        Returns
        -------
        tuple of RuleJoin
            The generic or keyed strategy actually used for each rule.
        """
        from quivers.qiec.rules import RulePresentation
        from quivers.stochastic.planning import rule_joins

        assert isinstance(self.presentation, RulePresentation)
        return rule_joins(self.presentation)


class DeductionProofs(QiecModel):
    """Return supported full-span proofs under one exact proof budget.

    Each result entry binds its proof's indexed family arguments. The
    entry holds that proof, its log weight, and the next entry. The
    operation accepts a structural proof limit and a normalization
    choice. Different derivations keep their own weights. The chart
    evaluates checked guards before recording derivation edges.

    Parameters
    ----------
    chart
        The existing lexical chart descriptor and its result constructors.
        Its lexical span syntax and grammar parameters remain unchanged.
    """

    chart: DeductionOutcomes = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["deduction-proofs"] = "deduction-proofs"

    @cached_property
    def proof_presentation(self) -> RulePresentation:
        """Rename the chart's proof declarations into the calling module.

        Returns
        -------
        RulePresentation
            The same rule, axiom and judgment identities at renamed sorts,
            with proof constructors named by the deduction.
        """
        from quivers.qiec._lexical_proof_types import export_lexical_proofs
        from quivers.qiec.rules import RulePresentation

        presentation = self.chart.presentation
        assert isinstance(presentation, RulePresentation)
        return export_lexical_proofs(presentation, presentation.name)


class _NodeBoundedDeductionProofs(DeductionProofs):
    """A proof query with a separate unfolded structural output limit.

    Parameters
    ----------
    chart
        The same lexical chart descriptor used by the row-only query.
    tag
        The proof query's operation kind. The wire record has its own type tag.
    node_limit
        A positive cap on the total constructor occurrences of all
        structural goal proofs, including zero-weight proofs.
    """

    chart: DeductionOutcomes = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["deduction-proofs"] = "deduction-proofs"
    node_limit: int

    @dx.model_validator()
    def _check_node_limit(self) -> None:
        """Require a positive proof size budget.

        Raises
        ------
        ValueError
            If the cap would not allow a single node.
        """
        if self.node_limit < 1:
            raise ValueError("deduction proof node budgets must be positive")


class DeductionBooleanOutcomes(QiecModel):
    """Push finite lexical proof mass to a Boolean interpretation.

    An input truth table contains one axiom result per distinct lexical word
    in first occurrence order, followed by each rule's truth table in
    presentation order. Each rule table enumerates premise outcomes left to
    right, with false before true. An arity bound of two keeps every rule
    table at most four entries.

    Parameters
    ----------
    chart : DeductionOutcomes
        The shared weighted span presentation and its Boolean result row
        constructors.
    """

    chart: DeductionOutcomes = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["deduction-boolean-outcomes"] = "deduction-boolean-outcomes"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require ordinary nullary, unary or binary proof constructors.

        Raises
        ------
        ValueError
            If an operation needs rule data fields or more than two premises.
        """
        from quivers.qiec.rules import RulePresentation

        chart = self.chart
        if not isinstance(chart, DeductionOutcomes):
            raise ValueError("Boolean proof outcomes require a checked lexical chart")
        presentation = chart.presentation
        assert isinstance(presentation, RulePresentation)
        if presentation.conditions:
            raise ValueError(
                "packed Boolean proof outcomes require unconditional rules"
            )
        if any(rule.arity > 2 or rule.values for rule in presentation.rules):
            raise ValueError(
                "packed Boolean proof outcomes require rules of arity at most "
                "two without value fields"
            )

    @cached_property
    def lexical_words(self) -> tuple[str, ...]:
        """Count one axiom evaluation for every distinct lexical word.

        Returns
        -------
        tuple of str
            The words in first lexical occurrence order.
        """
        return tuple(dict.fromkeys(self.chart.words))

    @cached_property
    def table_size(self) -> int:
        """Count entries of the axiom and ordered rule tables.

        Returns
        -------
        int
            The length of the input truth vector.
        """
        presentation = self.chart.presentation
        from quivers.qiec.rules import RulePresentation

        assert isinstance(presentation, RulePresentation)
        return len(self.lexical_words) + sum(
            1 << rule.arity for rule in presentation.rules
        )


class DeductionChart(QiecModel):
    """The settled chart of a deduction's items, weighted in its semiring.

    The chart holds each derivable item with the sum, over its
    derivations, of the products of their weights. A deduction with a
    lexicon reads its input occurrences off a sentence, and one without
    takes them with their weights. The query answers what `mode` names
    with whether the iteration's stop certifies the value and how far the
    last two iterates are apart.

    Parameters
    ----------
    mode : str
        ``"goal"`` for the sum of the goal items' weights, ``"goals"`` for
        the list of goal items, and ``"items"`` for the list of all items.
    presentation : RulePresentation
        The checked rule presentation. Its model base in the annotation
        keeps the rule checker's dependency on effects acyclic at import;
        `quivers.qiec._weighted_chart.validate_chart` checks its type.
    semiring : KernelSemiring
        The semiring of the weights.
    lexicon : tuple[tuple[str, tuple[LexicalField, ...]], ...] or None
        Each lexical entry's token and the ground fields after the
        endpoints of the span it yields, or ``None`` for a deduction that
        takes its input occurrences.
    entry_weights : tuple[tuple[int, ComputationId], ...]
        The computation of each lexical entry's weight, by the entry's
        index. An entry not listed has the semiring's unit.
    rule_weights : tuple[tuple[str, ComputationId, tuple[str, ...]], ...]
        For each weighted rule, by name, the computation of its weight and
        the rule variables whose values it takes, in order. A rule not
        listed has the semiring's unit.
    productions : int or None
        The length of the table of production weights the query takes and
        hands each weight computation last, or ``None`` when it takes none.
    start : str or None
        The head of a goal item or the atom a goal span has as its
        category; ``None`` when every item is a goal.
    depth : int or None
        The largest constructor depth of a rule conclusion, when bounded.
    tolerance : float or None
        The distance within which two rounded weights agree, when declared.
    item_type : TypeApplication
        The generated runtime item family.
    item_constructors : tuple[tuple[str, ConstructorId], ...]
        The constructor of each label, items and data alike.
    data_types : tuple[tuple[str, TypeApplication], ...]
        The applied family of each data label.
    facts : tuple[ConstructorId, ConstructorId] or None
        The empty and the nonempty constructor of the weighted fact list
        that a listing takes and answers; ``None`` for the goal's weight.

    Raises
    ------
    didactic.api.ValidationError
        If the fact list does not fit the mode, entry weights are given
        without a lexicon or out of its range, or a weight is given twice.
    """

    mode: Literal["goal", "goals", "items"]
    presentation: QiecModel = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    semiring: KernelSemiring = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    lexicon: tuple[tuple[str, tuple[LexicalField, ...]], ...] | None = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    entry_weights: tuple[tuple[int, ComputationId], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    rule_weights: tuple[tuple[str, ComputationId, tuple[str, ...]], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    productions: int | None
    start: str | None
    depth: int | None
    tolerance: float | None
    item_type: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    item_constructors: tuple[tuple[str, ConstructorId], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    data_types: tuple[tuple[str, TypeApplication], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    facts: tuple[ConstructorId, ConstructorId] | None = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["deduction-chart"] = "deduction-chart"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Require the fields to agree with the mode and the lexicon.

        Raises
        ------
        ValueError
            If any requirement fails.
        """
        if (self.facts is None) != (self.mode == "goal"):
            raise ValueError("a chart takes a fact list exactly when it lists items")
        entries = [index for index, _ in self.entry_weights]
        count = 0 if self.lexicon is None else len(self.lexicon)
        if len(set(entries)) != len(entries) or not all(
            0 <= index < count for index in entries
        ):
            raise ValueError("a chart's entry weights do not match its lexicon")
        rules = [name for name, _, _ in self.rule_weights]
        if len(set(rules)) != len(rules):
            raise ValueError("a chart gives a rule's weight twice")

    @property
    def weight_computations(self) -> tuple[ComputationId, ...]:
        """The computations of the entries' and the rules' weights.

        Returns
        -------
        tuple of ComputationId
            Those of the entries, then those of the rules.
        """
        return (
            *(computation for _, computation in self.entry_weights),
            *(computation for _, computation, _ in self.rule_weights),
        )


class DeductionWitness(QiecModel):
    """A finite Boolean proof query or certificate checker.

    Parameters
    ----------
    mode : str
        The witness, certificate replay, or single-step operation.
    presentation : RulePresentation
        The checked ground judgment forms and unit rules.
    lexicon : tuple[tuple[str, tuple[LexicalField, ...]], ...]
        Token labels and ground span fields in lexical occurrence order.
    depth : int or None
        The declared depth limit for derived items, when present.
    item_type : TypeApplication
        The generated runtime item family.
    item_constructors : tuple[tuple[str, ConstructorId], ...]
        The nominal constructor identity of each source label: the item
        family's constructors and the data constructors item slots hold.
    data_types : tuple[tuple[str, TypeApplication], ...]
        The applied family each data label builds; a label not listed
        builds items.
    budgets : tuple[tuple[str, tuple[str, ...]], ...]
        Each rule that counts toward a bound on its uses per derivation
        branch, by presentation name, with the names of the budgets it
        spends one unit of. A query supplies one value per budget name.
    """

    mode: Literal["witness", "check_certificate", "check_step"]
    presentation: QiecModel = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    lexicon: tuple[tuple[str, tuple[LexicalField, ...]], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    depth: int | None
    item_type: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    item_constructors: tuple[tuple[str, ConstructorId], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    data_types: tuple[tuple[str, TypeApplication], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    budgets: tuple[tuple[str, tuple[str, ...]], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["deduction-witness"] = "deduction-witness"

    @property
    def budget_names(self) -> tuple[str, ...]:
        """The budgets a query supplies, in the order of its arguments.

        Returns
        -------
        tuple of str
            Every budget a bounded rule spends, sorted by name.
        """
        return tuple(sorted({name for _, names in self.budgets for name in names}))


class DeductionOutcomeGrouping(QiecModel):
    """Group a typed list of finite log masses by exact structural equality.

    Parameters
    ----------
    key_type
        The checked type of each key. The module verifies that the type
        admits exact structural equality before the reducer can run.
    empty, entry
        The constructors of the typed row list. An entry contains a key,
        its log mass, and the rest of the list.
    """

    key_type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    empty: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    entry: ConstructorId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["deduction-outcome-grouping"] = "deduction-outcome-grouping"


class DeductionOutcomeLaw(QiecModel):
    """Normalize checked deduction outcome rows as one finite sampleable.

    Parameters
    ----------
    layout : DeductionOutcomeGrouping
        The original key type and the two constructors of the weighted rows.
    """

    layout: DeductionOutcomeGrouping = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["deduction-outcome-law"] = "deduction-outcome-law"


class TextRelationQuery(QiecModel):
    """A sparse query over checked words of a source-declared relation.

    The relation is the authored specification: a primitive relation or
    a derived recipe over primitive relations. Its weights are the
    fields of one record, each the live value of an original weight
    identity, and its observations are values of one nominal family per
    tape.

    Parameters
    ----------
    relation : object
        The authored `RationalRelationSpec`, `ComposedRelationSpec`,
        `UnaryRelationTransformSpec`, `BinaryRelationTransformSpec`, or
        `RelationCascadeSpec`.
    alphabets : tuple[tuple[str, ...], ...]
        The symbol names of each tape, in arc label order.
    words : tuple[tuple[ConstructorId, ConstructorId, ConstructorId], ...]
        The text, split, and unobserved constructors of each tape's family.
    fields : tuple[str, ...]
        The labels of the weights record, in canonical order.
    owners : tuple[ParameterId, ...]
        The original weight identity of each field.
    operation : str
        The query evaluated by the handler.
    tape : int or None
        The tape a rendering reads; None for a query.
    tag : str
        The serialization discriminator.
    """

    relation: object = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    alphabets: tuple[tuple[str, ...], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    words: tuple[tuple[ConstructorId, ConstructorId, ConstructorId], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    fields: tuple[str, ...] = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    owners: tuple[ParameterId, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    operation: Literal[
        "weight",
        "log_prob",
        "expected_counts",
        "expected_arc_counts",
        "best",
        "sample",
        "entropy",
        "text",
    ]
    tape: int | None = None
    tag: Literal["text-relation-query"] = "text-relation-query"

    @dx.model_validator()
    def _validate_query(self) -> None:
        """Check the structure of the encoded tape declarations.

        Raises
        ------
        ValueError
            A tape, alphabet, relation, or query is incompatible with the
            request.
        """
        layout = relation_layout(self.relation)
        if (
            len(self.alphabets) != len(layout.tapes)
            or len(self.words) != len(layout.tapes)
            or len({word for tape in self.words for word in tape})
            != 3 * len(self.words)
        ):
            raise ValueError("expected one nominal word family and alphabet per tape")
        if any(
            len(alphabet) != tape.alphabet.cardinality
            or len(set(alphabet)) != len(alphabet)
            for alphabet, tape in zip(self.alphabets, layout.tapes, strict=True)
        ):
            raise ValueError(
                "text relation alphabets need one distinct name per symbol"
            )
        if len(self.fields) != len(self.owners) or tuple(sorted(self.fields)) != (
            self.fields
        ):
            raise ValueError("expected one weight identity per sorted weights field")
        if self.operation == "log_prob" and layout.input_tapes == len(layout.tapes):
            raise ValueError("a conditional log probability requires an output tape")
        if self.operation == "expected_arc_counts" and type(self.relation).__name__ != (
            "RationalRelationSpec"
        ):
            raise ValueError("expected counts by arc require a primitive relation")
        if (self.operation == "text") != (self.tape is not None) or (
            self.tape is not None and not 0 <= self.tape < len(layout.tapes)
        ):
            raise ValueError("a rendering names one tape and a query names none")


class JudgmentQuery(QiecModel):
    """A moded judgment and the complete system its premises can call.

    Parameters
    ----------
    signature, forms, rules
        The checked term signature and the mutually recursive judgments.
    name, operation
        The judgment, and whether its output is computed, a derivation is
        asked for or its absence explained, or a failure is written out.
    sequence, context
        The constructors and applied type of a stated context list.
        Both are absent when the context is empty or the form has none.
    tag
        The wire discriminator.
    """

    signature: Signature = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    forms: tuple[JudgmentForm, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    rules: tuple[JudgmentRule, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    operation: Literal["infer", "check", "explain", "show"]
    sequence: tuple[ConstructorId, ConstructorId] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    context: TypeApplication | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["judgment-query"] = "judgment-query"

    @dx.model_validator()
    def _check_records(self) -> None:
        """Resolve the structural types after the QIEC imports they depend on.

        Raises
        ------
        ValueError
            If the signature, forms or rules have the wrong declaration type.
        """
        from quivers.structural.signature import Signature
        from quivers.structural.theories.judgments import JudgmentForm, JudgmentRule

        if (
            not isinstance(self.signature, Signature)
            or any(not isinstance(x, JudgmentForm) for x in self.forms)
            or any(not isinstance(x, JudgmentRule) for x in self.rules)
        ):
            raise ValueError("expected structural judgment declarations")


class TapeSymbols(QiecModel):
    """A conversion between a tape's words and lists of its symbol names.

    ``symbols`` reads an observed word as the list of its symbols' names;
    ``from_symbols`` reads a list of symbol names as the word that spells
    them, refusing a name outside the alphabet.

    Parameters
    ----------
    relation : str
        The relation the tape belongs to, as a refusal names it.
    tape : int
        The tape.
    alphabet_name : str
        The name of the tape's alphabet.
    alphabet : tuple[str, ...]
        The symbol names of the tape's alphabet, in arc label order.
    words : tuple[ConstructorId, ConstructorId, ConstructorId]
        The text, split, and unobserved constructors of the tape's family.
    word_type : TypeApplication
        The tape's word family.
    sequence : tuple[ConstructorId, ConstructorId]
        The empty and the extending constructor of the list of names.
    sequence_type : TypeApplication
        The type of the list of names.
    operation : str
        ``symbols`` or ``from_symbols``.
    tag : str
        The serialization discriminator.
    """

    relation: str
    tape: int
    alphabet_name: str
    alphabet: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    words: tuple[ConstructorId, ConstructorId, ConstructorId] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    word_type: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    sequence: tuple[ConstructorId, ConstructorId] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    sequence_type: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    operation: Literal["symbols", "from_symbols"]
    tag: Literal["tape-symbols"] = "tape-symbols"

    @dx.model_validator()
    def _validate_conversion(self) -> None:
        """Check the alphabet and the constructors.

        Raises
        ------
        ValueError
            The alphabet repeats or is empty, or a constructor repeats.
        """
        if not self.alphabet or len(set(self.alphabet)) != len(self.alphabet):
            raise ValueError("a tape's alphabet needs one distinct name per symbol")
        if self.tape < 0:
            raise ValueError("a tape is a nonnegative position")
        constructors = (*self.words, *self.sequence)
        if len(set(constructors)) != len(constructors):
            raise ValueError("a tape's word and list constructors must be distinct")


class StringGraphQuery(QiecModel):
    """A query over the observations of a source-declared string graph.

    Each connected component of the graph is one derived relation whose
    tapes are the component's variables, joined factor by factor on the
    one variable each factor shares with the factors before it. A
    variable in no factor belongs to no component. The graph's
    observations are one record over its variables, its weights the
    union of its components' weights, and its answer combines the
    components' answers: the components are independent, so weights
    multiply, and counts and entropies add.

    Parameters
    ----------
    variables : tuple[str, ...]
        The variables, in declaration order.
    alphabet_names : tuple[str, ...]
        The name of each variable's alphabet.
    alphabets : tuple[tuple[str, ...], ...]
        The symbol names of each variable's alphabet, in arc label order.
    words : tuple[tuple[ConstructorId, ConstructorId, ConstructorId], ...]
        The text, split, and unobserved constructors of each variable's
        family.
    word_types : tuple[TypeApplication, ...]
        The observation type of each variable.
    observed : tuple[tuple[int, ...] | None, ...]
        The word a declaration fixes for each variable, or None.
    components : tuple[TextRelationQuery, ...]
        The weight query of each component's relation; its words are the
        constructors of the variables on its tapes.
    placement : tuple[tuple[int, int] | None, ...]
        The component and tape of each variable, or None for a variable in
        no factor.
    fields : tuple[str, ...]
        The labels of the weights record, in canonical order.
    owners : tuple[ParameterId, ...]
        The original weight identity of each field.
    operation : str
        The query evaluated by the handler.
    variable : int or None
        The variable a log probability, ranking, or rendering reads; None
        otherwise.
    ranked : tuple[ConstructorId, ConstructorId] or None
        The empty and the extending constructor of the list a ranking
        returns; None for every other query.
    ranked_list : TypeApplication or None
        The type of that list; None for every other query.
    tag : str
        The serialization discriminator.
    """

    variables: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    alphabet_names: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    alphabets: tuple[tuple[str, ...], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    words: tuple[tuple[ConstructorId, ConstructorId, ConstructorId], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    word_types: tuple[TypeApplication, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    observed: tuple[tuple[int, ...] | None, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    components: tuple[TextRelationQuery, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    placement: tuple[tuple[int, int] | None, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    fields: tuple[str, ...] = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    owners: tuple[ParameterId, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    operation: Literal[
        "weight",
        "log_prob",
        "expected_counts",
        "best",
        "sample",
        "entropy",
        "text",
        "rank",
    ]
    variable: int | None = None
    ranked: tuple[ConstructorId, ConstructorId] | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    ranked_list: TypeApplication | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["string-graph-query"] = "string-graph-query"

    @dx.model_validator()
    def _validate_query(self) -> None:
        """Check that the components cover the variables and the weights.

        Raises
        ------
        ValueError
            A variable, component, placement, or field is inconsistent.
        """
        count = len(self.variables)
        if (
            len(set(self.variables)) != count
            or len(self.alphabet_names) != count
            or len(self.alphabets) != count
            or any(len(set(item)) != len(item) for item in self.alphabets)
            or len(self.words) != count
            or len(self.word_types) != count
            or len(self.observed) != count
            or len(self.placement) != count
            or len({word for item in self.words for word in item}) != 3 * count
        ):
            raise ValueError(
                "expected distinct variables, each with one alphabet, word family, "
                "and placement"
            )
        if any(
            word is not None
            and any(
                type(symbol) is not int or not 0 <= symbol < len(alphabet)
                for symbol in word
            )
            for word, alphabet in zip(self.observed, self.alphabets, strict=True)
        ):
            raise ValueError("a fixed word has a symbol outside its alphabet")
        if not self.components and self.operation != "text":
            # a rendering reads one word and needs no factor
            raise ValueError("a string graph query requires a component")
        placed: dict[tuple[int, int], int] = {}
        for index, place in enumerate(self.placement):
            if place is None:
                continue
            component, tape = place
            if not 0 <= component < len(self.components) or not 0 <= tape < len(
                self.components[component].words
            ):
                raise ValueError(f"variable {self.variables[index]!r} has no tape")
            reader = self.components[component]
            if (
                reader.words[tape] != self.words[index]
                or reader.alphabets[tape] != self.alphabets[index]
            ):
                raise ValueError(
                    f"tape {tape} of component {component} does not read "
                    f"variable {self.variables[index]!r}"
                )
            placed[place] = index
        if len(placed) != sum(len(item.words) for item in self.components):
            raise ValueError("every component tape reads one variable")
        owners: dict[str, ParameterId] = {}
        for component in self.components:
            if component.operation != "weight":
                raise ValueError("a component is described by its weight query")
            for label, owner in zip(component.fields, component.owners, strict=True):
                if owners.setdefault(label, owner) != owner:
                    raise ValueError(f"weight {label!r} names two weight identities")
        if tuple(sorted(owners)) != self.fields or tuple(
            owners[label] for label in self.fields
        ) != (self.owners):
            raise ValueError("the weights record is the union of the components'")
        reads = self.operation in ("log_prob", "text", "rank")
        if reads != (self.variable is not None) or (
            self.variable is not None and not 0 <= self.variable < count
        ):
            raise ValueError(
                "a log probability, ranking, or rendering names one variable and "
                "a query none"
            )
        if not (
            (self.operation == "rank")
            == (self.ranked is not None)
            == (self.ranked_list is not None)
        ):
            raise ValueError("a ranking, and only a ranking, names its list")


class StringGraphBeliefQuery(QiecModel):
    """Approximate beliefs of one variable of a string graph on finite supports.

    The graph's factors are tabulated on each variable's candidate words,
    and the pruned message schedule of `FiniteStringBeliefSchedule` runs
    over the tables, on any graph, cyclic or not. The answer is each
    candidate of the queried variable with its approximate posterior log
    probability, normalized over the candidates.

    Parameters
    ----------
    variables : tuple[str, ...]
        The variables, in declaration order.
    alphabet_names : tuple[str, ...]
        The name of each variable's alphabet.
    alphabets : tuple[tuple[str, ...], ...]
        The symbol names of each variable's alphabet, in arc label order.
    words : tuple[tuple[ConstructorId, ConstructorId, ConstructorId], ...]
        The text, split, and unobserved constructors of each variable's
        family.
    word_types : tuple[TypeApplication, ...]
        The observation type of each variable.
    observed : tuple[tuple[int, ...] | None, ...]
        The word a declaration fixes for each variable, or None.
    factors : tuple[TextRelationQuery, ...]
        The weight query of each factor's relation, in source order; its
        words are the constructors of the variables on its tapes.
    scopes : tuple[tuple[int, ...], ...]
        The variable on each tape of each factor.
    fields : tuple[str, ...]
        The labels of the weights record, in canonical order.
    owners : tuple[ParameterId, ...]
        The original weight identity of each field.
    variable : int
        The variable whose beliefs the query returns.
    ranked : tuple[ConstructorId, ConstructorId]
        The empty and the extending constructor of the returned list.
    ranked_list : TypeApplication
        The type of the returned list.
    tag : str
        The serialization discriminator.
    """

    variables: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    alphabet_names: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    alphabets: tuple[tuple[str, ...], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    words: tuple[tuple[ConstructorId, ConstructorId, ConstructorId], ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    word_types: tuple[TypeApplication, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    observed: tuple[tuple[int, ...] | None, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    factors: tuple[TextRelationQuery, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    scopes: tuple[tuple[int, ...], ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    fields: tuple[str, ...] = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    owners: tuple[ParameterId, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    variable: int
    ranked: tuple[ConstructorId, ConstructorId] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    ranked_list: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["string-graph-belief-query"] = "string-graph-belief-query"

    @property
    def operation(self) -> Literal["beliefs"]:
        """Name the query this descriptor serves.

        Returns
        -------
        Literal["beliefs"]
            The approximate beliefs of one variable.
        """
        return "beliefs"

    @dx.model_validator()
    def _validate_query(self) -> None:
        """Check that the factors read the variables and cover the weights.

        Raises
        ------
        ValueError
            A variable, factor, scope, or field is inconsistent.
        """
        count = len(self.variables)
        if (
            len(set(self.variables)) != count
            or len(self.alphabet_names) != count
            or len(self.alphabets) != count
            or any(len(set(item)) != len(item) for item in self.alphabets)
            or len(self.words) != count
            or len(self.word_types) != count
            or len(self.observed) != count
            or len({word for item in self.words for word in item}) != 3 * count
        ):
            raise ValueError(
                "expected distinct variables, each with one alphabet and word family"
            )
        if any(
            word is not None
            and any(
                type(symbol) is not int or not 0 <= symbol < len(alphabet)
                for symbol in word
            )
            for word, alphabet in zip(self.observed, self.alphabets, strict=True)
        ):
            raise ValueError("a fixed word has a symbol outside its alphabet")
        if not self.factors or len(self.scopes) != len(self.factors):
            raise ValueError("a string graph belief query requires its factors")
        owners: dict[str, ParameterId] = {}
        for index, (factor, scope) in enumerate(
            zip(self.factors, self.scopes, strict=True)
        ):
            if factor.operation != "weight":
                raise ValueError("a factor is described by its weight query")
            if (
                len(scope) != len(factor.words)
                or len(set(scope)) != len(scope)
                or any(not 0 <= item < count for item in scope)
                or any(
                    factor.words[tape] != self.words[item]
                    or factor.alphabets[tape] != self.alphabets[item]
                    for tape, item in enumerate(scope)
                )
            ):
                raise ValueError(f"factor {index} does not read its variables")
            for label, owner in zip(factor.fields, factor.owners, strict=True):
                if owners.setdefault(label, owner) != owner:
                    raise ValueError(f"weight {label!r} names two weight identities")
        if tuple(sorted(owners)) != self.fields or tuple(
            owners[label] for label in self.fields
        ) != (self.owners):
            raise ValueError("the weights record is the union of the factors'")
        if not 0 <= self.variable < count:
            raise ValueError("a belief query names one of its variables")


type ForeignSemantics = (
    SemiringSum
    | SemiringProduct
    | Enumeration
    | Settlement
    | DeductionLinearGoal
    | DeductionOutcomes
    | DeductionProofs
    | DeductionBooleanOutcomes
    | DeductionChart
    | DeductionWitness
    | DeductionOutcomeGrouping
    | DeductionOutcomeLaw
    | TextRelationQuery
    | JudgmentQuery
    | TapeSymbols
    | StringGraphQuery
    | StringGraphBeliefQuery
)
"""What a foreign handler computes."""


__all__ = [
    "JudgmentQuery",
    "TapeSymbols",
    "TextRelationQuery",
    "DeductionChart",
    "DeductionWitness",
    "DeductionBooleanOutcomes",
    "DeductionLinearGoal",
    "DeductionOutcomeGrouping",
    "DeductionOutcomeLaw",
    "DeductionOutcomes",
    "DeductionProofs",
    "EXACT_COUNT",
    "Enumeration",
    "EnumerationReduction",
    "ForeignSemantics",
    "InexactKernelValue",
    "KERNEL_ALGEBRAS",
    "KERNEL_CARRIERS",
    "KernelValue",
    "KernelSemiring",
    "MissingLaw",
    "PRODUCT_LAWS",
    "SUM_LAWS",
    "SemiringProduct",
    "SemiringSum",
    "Settlement",
    "StringGraphBeliefQuery",
    "StringGraphQuery",
]
