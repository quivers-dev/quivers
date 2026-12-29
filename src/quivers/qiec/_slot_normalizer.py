"""Evaluate a deduction's slot normalizers on the ground terms of a run.

A rule presentation holds items as ground terms and names, for each
normalized item constructor, the generated computation that normalizes
each syntax sort its slots reach (`quivers.qiec._slot_normal_forms`).
`TermNormalizer` reads a ground term as the runtime value the computation
takes (`quivers.qiec._deduction_terms.DeductionTerms`), runs the
computation in the module the deduction runs in, and reads the normal
form back. An item nested in an item slot normalizes by its own
constructor's reading, so a term a ``terms=built`` constructor holds stays
as built wherever its item occurs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import MappingProxyType

from quivers._values import HeldValue
from quivers.qiec._deduction_terms import TERM_FORM, DeductionTerms
from quivers.qiec._ground_values import Ground, ground_application
from quivers.qiec._slot_normal_forms import SlotNormalForms, active
from quivers.qiec.evaluator import ClauseContext
from quivers.qiec.identifiers import ComputationId, FamilyId
from quivers.qiec.numbers import NumberDomain
from quivers.qiec.rules import RulePresentation
from quivers.qiec.types import INT, STRING, TypeExpr

#: Runs one named computation of the module on one runtime value.
Runner = Callable[[ComputationId, HeldValue], HeldValue]


class TermNormalizer:
    """Normalize the terms a presentation's normalized slots hold.

    Parameters
    ----------
    presentation : RulePresentation
        The rule presentation, whose ``normal_forms`` is stated.
    terms : DeductionTerms
        The reading of the deduction's ground terms at their types.
    run : Runner
        Runs a normalizer of the module on a runtime value.
    """

    def __init__(
        self, presentation: RulePresentation, terms: DeductionTerms, run: Runner
    ) -> None:
        self.normal_forms: SlotNormalForms = presentation.normal_forms
        self.terms = terms
        self.run = run
        self.numbers = NumberDomain()
        self.labels = MappingProxyType(
            {
                form.id: form.name
                for form in presentation.judgments
                if form.name != TERM_FORM and form.name in terms.by_name
            }
        )
        self.term_form = next(
            (form.id for form in presentation.judgments if form.name == TERM_FORM),
            FamilyId.derive(presentation.id, TERM_FORM),
        )
        self.normalizers = MappingProxyType(dict(self.normal_forms.normalizers))
        self.normalizing = frozenset(self.normal_forms.normalized)
        self.memo: dict[tuple[Ground, TypeExpr], Ground] = {}

    def arguments(
        self, family: FamilyId, arguments: tuple[Ground, ...]
    ) -> tuple[Ground, ...]:
        """An item's arguments with each normalized slot's terms normalized.

        Parameters
        ----------
        family : FamilyId
            The item's judgment form. The form of term items holds the item
            whole, as its one argument.
        arguments : tuple of Ground
            Its ground arguments.

        Returns
        -------
        tuple of Ground
            The arguments with every term in a normalized slot, and in the
            normalized slots of every nested item, replaced by its normal
            form; the arguments themselves for a form no item constructor
            names.
        """
        if family == self.term_form:
            return tuple(self._item(argument) for argument in arguments)
        label = self.labels.get(family)
        if label is None:
            return arguments
        return self._fields(label, arguments)

    def _fields(self, label: str, arguments: tuple[Ground, ...]) -> tuple[Ground, ...]:
        """Normalize an item's fields by its constructor's reading.

        Parameters
        ----------
        label : str
            The item constructor's label.
        arguments : tuple of Ground
            Its fields.

        Returns
        -------
        tuple of Ground
            Nested items normalized by their own readings, and data fields
            normalized when the constructor states ``terms=normalized``.
        """
        normalizing = label in self.normalizing
        return tuple(
            self._item(argument)
            if type_ == self.terms.item_type
            else self._data(argument, type_)
            if normalizing
            else argument
            for argument, type_ in zip(arguments, self.terms.fields(label), strict=True)
        )

    def _item(self, term: Ground) -> Ground:
        """A nested item with its normalized slots normalized.

        Parameters
        ----------
        term : Ground
            The item's ground term.

        Returns
        -------
        Ground
            The item, its fields normalized by its constructor's reading.
        """
        label, arguments = ground_application(term)
        if not arguments:
            return term
        return (label, *self._fields(label, arguments))

    def _data(self, term: Ground, type_: TypeExpr) -> Ground:
        """A data value in a normalized slot, its syntax terms normalized.

        Parameters
        ----------
        term : Ground
            The value.
        type_ : TypeExpr
            Its type.

        Returns
        -------
        Ground
            The value with each syntax term it reaches replaced by its
            normal form; integers and strings as they are.
        """
        if type_ in (INT, STRING):
            return term
        label, arguments = ground_application(term)
        normalizer = self.normalizers.get(self.terms.family_of[label].id)
        if normalizer is not None:
            return self._normal_form(term, type_, normalizer)
        if not arguments:
            return term
        return (
            label,
            *(
                self._data(argument, field)
                for argument, field in zip(
                    arguments, self.terms.fields(label), strict=True
                )
            ),
        )

    def _normal_form(
        self, term: Ground, type_: TypeExpr, normalizer: ComputationId
    ) -> Ground:
        """Run a syntax sort's normalizer on one of its terms.

        Parameters
        ----------
        term : Ground
            A term of the sort.
        type_ : TypeExpr
            The sort's type.
        normalizer : ComputationId
            The sort's generated ``normalize``.

        Returns
        -------
        Ground
            The normal form, which the normalizer leaves as it is.
        """
        key = (term, type_)
        found = self.memo.get(key)
        if found is not None:
            return found
        value = self.run(normalizer, self.terms.write(term, self.numbers))
        normal = self.terms.read(value, type_)
        self.memo[key] = normal
        self.memo[(normal, type_)] = normal
        return normal


@contextmanager
def normalizing(
    presentation: RulePresentation, terms: DeductionTerms, context: ClauseContext
) -> Iterator[None]:
    """Evaluate a presentation's slot normalizers in a handler's module.

    Parameters
    ----------
    presentation : RulePresentation
        The presentation the handler runs.
    terms : DeductionTerms
        The reading of its ground terms.
    context : ClauseContext
        The clause the handler answers, whose module holds the
        normalizers.

    Yields
    ------
    None
        While the handler's run lasts; nothing is made active when no
        item constructor of the presentation normalizes.
    """
    if not presentation.normal_forms:
        yield
        return

    def run(computation: ComputationId, value: HeldValue) -> HeldValue:
        """Run one normalizer in the clause's module.

        Parameters
        ----------
        computation : ComputationId
            The normalizer.
        value : HeldValue
            The term.

        Returns
        -------
        HeldValue
            Its normal form.
        """
        return context.call(computation, (value,))

    with active(TermNormalizer(presentation, terms, run)):
        yield


__all__ = ["Runner", "TermNormalizer", "normalizing"]
