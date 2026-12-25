"""Which item slots of a deduction read their terms by normal form.

An item constructor that states ``[terms=normalized]`` tells its terms apart
by their normal forms under the oriented equations of their syntax. Every
term entering one of its slots, from a fact, a query, or the conclusion of
a rule, is replaced by its normal form, so two terms with one normal form
make one item, and rules match normal forms.

`SlotNormalForms` is the part of a rule presentation that states this: the
labels of the normalizing item constructors and, for each syntax sort a
normalized slot reaches, the generated computation that normalizes its
terms (``Sig.S.normalize``). The computations are the module's own, so a
presentation names them and never copies them. A run evaluates them in the
module it runs in: whatever runs a deduction's engine makes a
`SlotNormalizer` active for the length of the run (`active`), and every
engine reads an item's arguments through
`quivers.qiec.rules.RulePresentation.normal_arguments`, which asks the
active normalizer of its presentation.

The normalizers are total by the syntax's own check: its rules terminate,
by proof or by declaration, and are confluent, so the normal form is
unique and evaluation ends.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._ground_values import Ground
from quivers.qiec._models import QiecModel
from quivers.qiec.identifiers import ComputationId, FamilyId


class SlotNormalForms(QiecModel):
    """The item constructors whose slots hold normal forms, and the normalizers.

    Parameters
    ----------
    normalized : tuple[str, ...]
        The labels of the item constructors that state
        ``terms=normalized``, in declaration order.
    normalizers : tuple[tuple[FamilyId, ComputationId], ...]
        Each syntax sort a normalized slot reaches, by its family, with
        the module's generated computation that normalizes its terms.

    Raises
    ------
    didactic.api.ValidationError
        If a label or a family repeats, or normalized constructors are
        stated with no normalizer to read their slots by.
    """

    normalized: tuple[str, ...] = ()
    normalizers: tuple[tuple[FamilyId, ComputationId], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Reject repeated entries and normalized slots with no normalizer.

        Raises
        ------
        ValueError
            If a label or a family repeats, or labels are stated without a
            normalizer.
        """
        if len(set(self.normalized)) != len(self.normalized):
            raise ValueError("a normalized item constructor is stated twice")
        families = [family for family, _ in self.normalizers]
        if len(set(families)) != len(families):
            raise ValueError("a syntax sort has two slot normalizers")
        if bool(self.normalized) != bool(self.normalizers):
            raise ValueError(
                "normalized item constructors and slot normalizers are stated "
                "together or not at all"
            )

    def __bool__(self) -> bool:
        """Whether any item constructor reads its slots by normal form.

        Returns
        -------
        bool
            ``False`` for a presentation whose slots read terms as built,
            which the wire format omits.
        """
        return bool(self.normalized)


class SlotNormalizer(Protocol):
    """A run's evaluation of a presentation's slot normalizers.

    Attributes
    ----------
    normal_forms : SlotNormalForms
        The presentation part it evaluates.
    """

    normal_forms: SlotNormalForms

    def arguments(
        self, family: FamilyId, arguments: tuple[Ground, ...]
    ) -> tuple[Ground, ...]:
        """An item's arguments with its normalized slots' terms normalized.

        Parameters
        ----------
        family : FamilyId
            The item's judgment form.
        arguments : tuple of Ground
            Its ground arguments.

        Returns
        -------
        tuple of Ground
            The arguments in the form the item is stored in.
        """
        ...


_ACTIVE: ContextVar[tuple[SlotNormalizer, ...]] = ContextVar(
    "quivers_slot_normalizers", default=()
)


class InactiveNormalForms(RuntimeError):
    """A presentation with normalized slots runs where no module evaluates them."""


@contextmanager
def active(normalizer: SlotNormalizer) -> Iterator[None]:
    """Make a slot normalizer the one its presentation reads, for a run.

    Parameters
    ----------
    normalizer : SlotNormalizer
        The run's evaluation of one presentation's normalizers.

    Yields
    ------
    None
        While the run lasts; an inner run of another deduction adds its own
        normalizer and removes it on leaving.
    """
    token = _ACTIVE.set((*_ACTIVE.get(), normalizer))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def active_normalizer(normal_forms: SlotNormalForms) -> SlotNormalizer:
    """The normalizer the current run evaluates a presentation's slots with.

    Parameters
    ----------
    normal_forms : SlotNormalForms
        The presentation's normalized slots.

    Returns
    -------
    SlotNormalizer
        The innermost active normalizer of exactly these slots.

    Raises
    ------
    InactiveNormalForms
        If no run of the module is evaluating them: an engine was handed
        the presentation outside whatever runs it.
    """
    for normalizer in reversed(_ACTIVE.get()):
        if normalizer.normal_forms == normal_forms:
            return normalizer
    raise InactiveNormalForms(
        "a deduction whose item slots read terms by normal form "
        f"({', '.join(normal_forms.normalized)}) runs only inside the module "
        "that generates its normalizers"
    )


__all__ = [
    "InactiveNormalForms",
    "SlotNormalForms",
    "SlotNormalizer",
    "active",
    "active_normalizer",
]
