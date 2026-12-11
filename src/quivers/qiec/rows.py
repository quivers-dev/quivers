"""Row predicates, their entailment, and their evidence.

Records and variants share one notion of row: a finite map from distinct
labels to types, closed or open in a row variable (:class:`TypeRow`). Two
predicates relate rows, following the qualified types of Rose
[Morris and McKinna 2019](https://doi.org/10.1145/3290325):

* *containment* ``ρ₁ ≲ ρ₂``: every label of ``ρ₁`` is a label of ``ρ₂`` at
  the same type;
* *combination* ``ρ₁ ⊙ ρ₂ ~ ρ₃``: ``ρ₁`` and ``ρ₂`` have disjoint labels
  and together are exactly ``ρ₃``;
* *optional containment* ``ρ₁ ≲? ρ₂``: each label of the closed row ``ρ₁``
  that ``ρ₂`` has, ``ρ₂`` has at the same type. A label ``ρ₂`` lacks is
  allowed, which is what lets a record omit a field that has a default.

A computation states the predicates it relies on with its static binders,
and a body may use an operation on rows only when the predicates in scope
entail what the operation needs. This module decides that entailment and,
for closed rows, builds the evidence: the positions a containment maps the
smaller row's labels to, and the partition a combination splits the larger
row into. Because labels are unique, the evidence for a predicate on
closed rows is unique, which is the coherence of the evidence translation:
every derivation of one predicate denotes the same projection, injection,
concatenation, or branching.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.kinds import DATA_ROW
from quivers.qiec.types import (
    RecordType,
    RowField,
    TypeExpr,
    TypeRow,
    TypeVariable,
    VariantType,
    render_row_fields,
)


class RowContainment(QiecModel):
    """The predicate that one row's entries are all entries of another.

    Parameters
    ----------
    smaller
        The row whose every label, at its type, must occur in ``larger``.
    larger
        The containing row.
    tag
        The serialization discriminator; always ``"row_containment"``.
    """

    smaller: TypeRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    larger: TypeRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["row_containment"] = "row_containment"


class RowCombination(QiecModel):
    """The predicate that two disjoint rows make up a third.

    Parameters
    ----------
    left
        The first part.
    right
        The second part, with no label of ``left``.
    result
        The row whose entries are exactly those of ``left`` and ``right``.
    tag
        The serialization discriminator; always ``"row_combination"``.
    """

    left: TypeRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    right: TypeRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result: TypeRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["row_combination"] = "row_combination"


class RowOptional(QiecModel):
    """The predicate that a row has each of some labels at a type, or lacks it.

    Parameters
    ----------
    optional
        A closed row: each of its labels that ``larger`` has must occur in
        ``larger`` at the type given here.
    larger
        The row that may have the labels.
    tag
        The serialization discriminator; always ``"row_optional"``.
    """

    optional: TypeRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    larger: TypeRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["row_optional"] = "row_optional"


type RowPredicate = RowContainment | RowCombination | RowOptional
"""A predicate on rows: a containment, a combination, or an optional containment."""


class ContainmentEvidence(QiecModel):
    """Where each label of a contained closed row sits in its container.

    Parameters
    ----------
    positions
        For each label of the smaller row, in canonical order, its offset
        among the larger row's labels. A record projection reads these
        offsets, and a variant injection selects these alternatives.
    """

    positions: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class CombinationEvidence(QiecModel):
    """How a closed row splits into two disjoint closed parts.

    Parameters
    ----------
    left
        The offset in the combined row of each label of the left part, in
        the left part's canonical order.
    right
        The same for the right part. Together the two tuples enumerate
        every offset of the combined row exactly once, which is what
        makes record concatenation a reordering and variant branching a
        total choice of part.
    """

    left: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    right: tuple[int, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class RowLacks(QiecModel):
    """Labels a row variable is known to lack.

    Parameters
    ----------
    variable
        The row variable's name.
    labels
        Labels no instantiation of the variable may contain, sorted.
    """

    variable: str
    labels: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


class RowTheory(QiecModel):
    """The row predicates and absences in scope in a body.

    Parameters
    ----------
    predicates
        The predicates the enclosing computation states, with every
        static substitution already applied.
    lacks
        For each row variable, the labels the declaration's well-formed
        rows prove it lacks: ``{a : T | r}`` proves that ``r`` has no
        ``a``, and a stated combination proves its two parts disjoint.
    """

    predicates: tuple[RowPredicate, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    lacks: tuple[RowLacks, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    def lacked(self, variable: str) -> frozenset[str]:
        """The labels a row variable is known to lack.

        Parameters
        ----------
        variable : str
            The variable's name.

        Returns
        -------
        frozenset[str]
            The labels, empty when nothing is known.
        """
        return frozenset(
            label
            for entry in self.lacks
            if entry.variable == variable
            for label in entry.labels
        )

    def extended(
        self, predicates: Iterable[RowPredicate], rows: Iterable[TypeRow]
    ) -> RowTheory:
        """This theory with further predicates and the absences rows prove.

        Parameters
        ----------
        predicates : Iterable[RowPredicate]
            Predicates to assume.
        rows : Iterable[TypeRow]
            Well-formed rows whose explicit labels their tails lack.

        Returns
        -------
        RowTheory
            The extended theory. A stated combination of two open parts
            also records each part's explicit labels as absent from the
            other's tail.
        """
        assumed = (*self.predicates, *predicates)
        absent: dict[str, set[str]] = {}
        for entry in self.lacks:
            absent.setdefault(entry.variable, set()).update(entry.labels)

        def note(row: TypeRow) -> None:
            """Record that the tail of a row excludes its explicit labels.

            Parameters
            ----------
            row : TypeRow
                The row whose labels give evidence of absence.
            """
            if row.tail is not None:
                absent.setdefault(row.tail.name, set()).update(row.labels)

        for row in rows:
            note(row)
        for predicate in assumed:
            for row in _predicate_rows(predicate):
                note(row)
            if isinstance(predicate, RowCombination):
                left, right = predicate.left, predicate.right
                if left.tail is not None:
                    absent.setdefault(left.tail.name, set()).update(right.labels)
                if right.tail is not None:
                    absent.setdefault(right.tail.name, set()).update(left.labels)
        unique: list[RowPredicate] = []
        for predicate in assumed:
            if predicate not in unique:
                unique.append(predicate)
        return RowTheory(
            predicates=tuple(unique),
            lacks=tuple(
                RowLacks(variable=name, labels=tuple(sorted(labels)))
                for name, labels in sorted(absent.items())
            ),
        )


EMPTY_ROW_THEORY = RowTheory()
"""The theory of a body that states no row predicate."""


def _predicate_rows(predicate: RowPredicate) -> tuple[TypeRow, ...]:
    """The rows a predicate mentions.

    Parameters
    ----------
    predicate : RowPredicate
        The predicate.

    Returns
    -------
    tuple[TypeRow, ...]
        Its rows, in field order.
    """
    if isinstance(predicate, RowContainment):
        return (predicate.smaller, predicate.larger)
    if isinstance(predicate, RowOptional):
        return (predicate.optional, predicate.larger)
    return (predicate.left, predicate.right, predicate.result)


def row_of(type_: TypeExpr) -> TypeRow | None:
    """The row a record or variant type is built on.

    Parameters
    ----------
    type_ : TypeExpr
        A type.

    Returns
    -------
    TypeRow or None
        The row of a record or variant type, else None.
    """
    if isinstance(type_, RecordType | VariantType):
        return type_.row
    return None


def closed_row(fields: Iterable[tuple[str, TypeExpr]]) -> TypeRow:
    """A closed row of labelled types.

    Parameters
    ----------
    fields : Iterable[tuple[str, TypeExpr]]
        The labels and types, in any order.

    Returns
    -------
    TypeRow
        The closed row.

    Raises
    ------
    ValueError
        If a label repeats.
    """
    return TypeRow(
        fields=tuple(RowField(label=label, type=type_) for label, type_ in fields)
    )


def row_variable(name: str) -> TypeVariable:
    """A declaration variable of the data-row kind.

    Parameters
    ----------
    name : str
        The binder's name.

    Returns
    -------
    TypeVariable
        The variable.
    """
    return TypeVariable(name=name, kind=DATA_ROW)


def without_labels(row: TypeRow, labels: Iterable[str]) -> TypeRow:
    """A row with some explicit labels removed.

    Parameters
    ----------
    row : TypeRow
        The row.
    labels : Iterable[str]
        Explicit labels of the row to remove.

    Returns
    -------
    TypeRow
        The row without those entries, keeping its tail.

    Raises
    ------
    KeyError
        If a label is not an explicit label of the row.
    """
    removed = set(labels)
    missing = removed - set(row.labels)
    if missing:
        raise KeyError(sorted(missing)[0])
    return TypeRow(
        fields=tuple(field for field in row.fields if field.label not in removed),
        tail=row.tail,
    )


def extend_row(row: TypeRow, tail: TypeRow) -> TypeRow:
    """Replace a row's tail by a row of further entries.

    Parameters
    ----------
    row : TypeRow
        A row whose tail is being instantiated.
    tail : TypeRow
        What the tail stands for.

    Returns
    -------
    TypeRow
        The row with the tail's entries added and its tail in place.

    Raises
    ------
    ValueError
        If the instantiation repeats a label the row already names, which
        would contradict the absence the row's well-formedness asserts.
    """
    return TypeRow(fields=(*row.fields, *tail.fields), tail=tail.tail)


def render_type_row(row: TypeRow) -> str:
    """Render a row in braces, as a predicate operand is written.

    Parameters
    ----------
    row : TypeRow
        The row.

    Returns
    -------
    str
        ``{l : T, ... | r}``, or the bare variable for a row that is only
        a tail.
    """
    if not row.fields and row.tail is not None:
        return row.tail.name
    return "{" + render_row_fields(row, ", ") + "}"


def render_predicate(predicate: RowPredicate) -> str:
    """Render a row predicate in source spelling.

    Parameters
    ----------
    predicate : RowPredicate
        The predicate.

    Returns
    -------
    str
        ``ρ₁ <= ρ₂`` for a containment, ``ρ₁ ++ ρ₂ ~ ρ₃`` for a
        combination, and ``ρ₁ <=? ρ₂`` for an optional containment.
    """
    if isinstance(predicate, RowContainment):
        return f"{render_type_row(predicate.smaller)} <= {render_type_row(predicate.larger)}"
    if isinstance(predicate, RowOptional):
        return f"{render_type_row(predicate.optional)} <=? {render_type_row(predicate.larger)}"
    return (
        f"{render_type_row(predicate.left)} ++ {render_type_row(predicate.right)} ~ "
        f"{render_type_row(predicate.result)}"
    )


def _tail_contained(
    smaller: TypeVariable, larger: TypeVariable, theory: RowTheory
) -> bool:
    """Whether one row variable is entailed to be contained in another.

    The relation is the reflexive and transitive closure of the stated
    containments between bare variables and of the parts of each stated
    combination of bare variables.

    Parameters
    ----------
    smaller : TypeVariable
        The variable whose entries must be in ``larger``.
    larger : TypeVariable
        The containing variable.
    theory : RowTheory
        The predicates in scope.

    Returns
    -------
    bool
        True when the closure relates them.
    """
    edges: dict[str, set[str]] = {}
    for predicate in theory.predicates:
        if isinstance(predicate, RowContainment):
            if (
                predicate.smaller.tail is not None
                and predicate.larger.tail is not None
                and set(predicate.smaller.labels) <= set(predicate.larger.labels)
            ):
                edges.setdefault(predicate.smaller.tail.name, set()).add(
                    predicate.larger.tail.name
                )
        elif (
            isinstance(predicate, RowCombination) and predicate.result.tail is not None
        ):
            for part in (predicate.left, predicate.right):
                if part.tail is not None:
                    edges.setdefault(part.tail.name, set()).add(
                        predicate.result.tail.name
                    )
    frontier = [smaller.name]
    seen = {smaller.name}
    while frontier:
        current = frontier.pop()
        if current == larger.name:
            return True
        for following in edges.get(current, ()):
            if following not in seen:
                seen.add(following)
                frontier.append(following)
    return False


def _field_in_tail(field: RowField, tail: TypeVariable, theory: RowTheory) -> bool:
    """Whether the predicates in scope put one entry in a row variable.

    Parameters
    ----------
    field : RowField
        The label and type.
    tail : TypeVariable
        The row variable.
    theory : RowTheory
        The predicates in scope.

    Returns
    -------
    bool
        True when a stated containment places the entry in a row whose
        tail is ``tail``, or is contained in it.
    """
    for predicate in theory.predicates:
        if isinstance(predicate, RowContainment):
            if predicate.smaller.lookup(field.label) != field.type:
                continue
            if predicate.larger.tail is None or predicate.larger.labels:
                continue
            if predicate.larger.tail == tail or _tail_contained(
                predicate.larger.tail, tail, theory
            ):
                return True
    return False


def entails_containment(
    smaller: TypeRow, larger: TypeRow, theory: RowTheory = EMPTY_ROW_THEORY
) -> bool:
    """Decide whether the predicates in scope entail a containment.

    The relation is sound for every instantiation of the row variables
    and complete for closed rows: an explicit entry of ``smaller`` must be
    an explicit entry of ``larger`` or be placed in ``larger``'s tail by a
    stated containment, and ``smaller``'s tail must be ``larger``'s tail
    or be contained in it by the stated predicates.

    Parameters
    ----------
    smaller : TypeRow
        The contained row.
    larger : TypeRow
        The containing row.
    theory : RowTheory
        The predicates in scope.

    Returns
    -------
    bool
        True when the containment holds for every instantiation.
    """
    if RowContainment(smaller=smaller, larger=larger) in theory.predicates:
        return True
    for field in smaller.fields:
        if larger.lookup(field.label) == field.type:
            continue
        if field.label in larger.labels:
            return False
        if larger.tail is None or not _field_in_tail(field, larger.tail, theory):
            return False
    if smaller.tail is None:
        return True
    if larger.tail is None:
        return False
    return smaller.tail == larger.tail or _tail_contained(
        smaller.tail, larger.tail, theory
    )


def _disjoint_from(row: TypeRow, labels: Iterable[str], theory: RowTheory) -> bool:
    """Whether a row has none of some labels, for every instantiation.

    Parameters
    ----------
    row : TypeRow
        The row.
    labels : Iterable[str]
        The labels.
    theory : RowTheory
        The absences in scope.

    Returns
    -------
    bool
        True when no explicit entry has one of the labels and the tail is
        known to lack each of them.
    """
    wanted = set(labels)
    if wanted & set(row.labels):
        return False
    if row.tail is None:
        return True
    return wanted <= theory.lacked(row.tail.name)


def entails_combination(
    left: TypeRow,
    right: TypeRow,
    result: TypeRow,
    theory: RowTheory = EMPTY_ROW_THEORY,
) -> bool:
    """Decide whether the predicates in scope entail a combination.

    Explicit entries are matched first: each explicit entry of a part
    must be an explicit entry of ``result`` and be absent from the other
    part. What remains must be the combination of the two tails into the
    rest of ``result``, which holds outright when one part is closed and
    the other part's tail is ``result``'s tail, and otherwise only when a
    stated combination says so. The relation is sound for every
    instantiation and complete for closed rows.

    Parameters
    ----------
    left : TypeRow
        The first part.
    right : TypeRow
        The second part.
    result : TypeRow
        The combined row.
    theory : RowTheory
        The predicates in scope.

    Returns
    -------
    bool
        True when the combination holds for every instantiation.
    """
    goal = RowCombination(left=left, right=right, result=result)
    if goal in theory.predicates:
        return True
    for part, other in ((left, right), (right, left)):
        for field in part.fields:
            if result.lookup(field.label) != field.type:
                return False
        if not _disjoint_from(other, part.labels, theory):
            return False
    residual = without_labels(result, (*left.labels, *right.labels))
    left_tail, right_tail = left.tail, right.tail
    if left_tail is None and right_tail is None:
        return residual.closed and not residual.fields
    if left_tail is None or right_tail is None:
        tail = left_tail or right_tail
        return not residual.fields and residual.tail == tail
    for predicate in theory.predicates:
        if not isinstance(predicate, RowCombination):
            continue
        for first, second in (
            (predicate.left, predicate.right),
            (predicate.right, predicate.left),
        ):
            if (
                first.tail == left_tail
                and second.tail == right_tail
                and not first.fields
                and not second.fields
                and predicate.result == residual
            ):
                return True
    return False


def entails_optional(
    optional: TypeRow, larger: TypeRow, theory: RowTheory = EMPTY_ROW_THEORY
) -> bool:
    """Decide whether the predicates in scope entail an optional containment.

    Each label of ``optional`` must be absent from ``larger`` or present
    there at its type: an explicit entry of ``larger`` decides it, and a
    label in ``larger``'s tail is decided by an absence the theory knows, a
    stated containment placing the entry in the tail, or a stated optional
    containment over the same tail. The relation is sound for every
    instantiation and complete for closed rows.

    Parameters
    ----------
    optional : TypeRow
        The closed row of labels that may be present.
    larger : TypeRow
        The row that may have them.
    theory : RowTheory
        The predicates in scope.

    Returns
    -------
    bool
        True when the optional containment holds for every instantiation.
    """
    if not optional.closed:
        return False
    if RowOptional(optional=optional, larger=larger) in theory.predicates:
        return True
    for field in optional.fields:
        present = larger.lookup(field.label)
        if present is not None:
            if present != field.type:
                return False
            continue
        if larger.tail is None or field.label in theory.lacked(larger.tail.name):
            continue
        if _field_in_tail(field, larger.tail, theory):
            continue
        if not any(
            isinstance(predicate, RowOptional)
            and predicate.optional.lookup(field.label) == field.type
            and predicate.larger.tail is not None
            and not predicate.larger.fields
            and (
                predicate.larger.tail == larger.tail
                or _tail_contained(larger.tail, predicate.larger.tail, theory)
            )
            for predicate in theory.predicates
        ):
            return False
    return True


def entails(predicate: RowPredicate, theory: RowTheory = EMPTY_ROW_THEORY) -> bool:
    """Decide whether the predicates in scope entail one predicate.

    Parameters
    ----------
    predicate : RowPredicate
        The goal.
    theory : RowTheory
        The predicates in scope.

    Returns
    -------
    bool
        Whether the goal holds for every instantiation of the variables.
    """
    if isinstance(predicate, RowContainment):
        return entails_containment(predicate.smaller, predicate.larger, theory)
    if isinstance(predicate, RowOptional):
        return entails_optional(predicate.optional, predicate.larger, theory)
    return entails_combination(
        predicate.left, predicate.right, predicate.result, theory
    )


def _require_closed(*rows: TypeRow) -> None:
    """Reject an open row where evidence is wanted.

    Parameters
    ----------
    *rows : TypeRow
        The rows.

    Raises
    ------
    ValueError
        If a row has a tail, whose labels and so whose offsets are not
        known until it is specialized.
    """
    for row in rows:
        if not row.closed:
            raise ValueError(
                f"evidence needs closed rows; {render_type_row(row)} is open until "
                "it is specialized"
            )


def containment_evidence(smaller: TypeRow, larger: TypeRow) -> ContainmentEvidence:
    """The evidence of a containment between closed rows.

    Parameters
    ----------
    smaller : TypeRow
        The contained row.
    larger : TypeRow
        The containing row.

    Returns
    -------
    ContainmentEvidence
        The offset in ``larger`` of each label of ``smaller``.

    Raises
    ------
    ValueError
        If a row is open or the containment does not hold.
    """
    _require_closed(smaller, larger)
    if not entails_containment(smaller, larger):
        raise ValueError(
            f"{render_type_row(smaller)} is not contained in {render_type_row(larger)}"
        )
    return ContainmentEvidence(
        positions=tuple(larger.position(label) for label in smaller.labels)
    )


def combination_evidence(
    left: TypeRow, right: TypeRow, result: TypeRow
) -> CombinationEvidence:
    """The evidence of a combination of closed rows.

    Parameters
    ----------
    left : TypeRow
        The first part.
    right : TypeRow
        The second part.
    result : TypeRow
        The combined row.

    Returns
    -------
    CombinationEvidence
        The offsets of each part's labels in ``result``.

    Raises
    ------
    ValueError
        If a row is open or the combination does not hold.
    """
    _require_closed(left, right, result)
    if not entails_combination(left, right, result):
        raise ValueError(
            f"{render_type_row(left)} and {render_type_row(right)} do not combine into "
            f"{render_type_row(result)}"
        )
    return CombinationEvidence(
        left=tuple(result.position(label) for label in left.labels),
        right=tuple(result.position(label) for label in right.labels),
    )


def overlapping_labels(left: TypeRow, right: TypeRow) -> tuple[str, ...]:
    """The explicit labels two rows share.

    Parameters
    ----------
    left : TypeRow
        One row.
    right : TypeRow
        Another row.

    Returns
    -------
    tuple[str, ...]
        The shared labels, sorted, which a combination of the two rows
        would repeat.
    """
    return tuple(sorted(set(left.labels) & set(right.labels)))


def concatenated(
    left: TypeRow, right: TypeRow, theory: RowTheory = EMPTY_ROW_THEORY
) -> TypeRow | None:
    """The row two rows combine into, when it is determined.

    Parameters
    ----------
    left : TypeRow
        The first part.
    right : TypeRow
        The second part.
    theory : RowTheory
        The predicates in scope, which may name the result of combining
        two open rows.

    Returns
    -------
    TypeRow or None
        The union of the explicit entries over the one tail when at most
        one part is open, or the stated result of combining the two tails;
        None when the parts overlap or the result is not determined.
    """
    if overlapping_labels(left, right):
        return None
    if left.tail is not None and right.tail is not None:
        for predicate in theory.predicates:
            if not isinstance(predicate, RowCombination):
                continue
            for first, second in (
                (predicate.left, predicate.right),
                (predicate.right, predicate.left),
            ):
                if (
                    first.tail == left.tail
                    and second.tail == right.tail
                    and not first.fields
                    and not second.fields
                ):
                    combined = TypeRow(
                        fields=(
                            *left.fields,
                            *right.fields,
                            *predicate.result.fields,
                        ),
                        tail=predicate.result.tail,
                    )
                    if entails_combination(left, right, combined, theory):
                        return combined
        return None
    combined = TypeRow(
        fields=(*left.fields, *right.fields), tail=left.tail or right.tail
    )
    if not entails_combination(left, right, combined, theory):
        return None
    return combined


__all__ = [
    "CombinationEvidence",
    "ContainmentEvidence",
    "EMPTY_ROW_THEORY",
    "RowCombination",
    "RowContainment",
    "RowLacks",
    "RowOptional",
    "RowPredicate",
    "RowTheory",
    "closed_row",
    "combination_evidence",
    "concatenated",
    "containment_evidence",
    "entails",
    "entails_combination",
    "entails_containment",
    "entails_optional",
    "extend_row",
    "overlapping_labels",
    "render_predicate",
    "render_type_row",
    "row_of",
    "row_variable",
    "without_labels",
]
