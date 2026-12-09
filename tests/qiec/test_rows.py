"""Row predicates, their evidence, and the checker's row and function rules.

Containment, combination, and optional containment are decided on closed rows and entailed on
open ones by the predicates a computation states; each test of a rule is
paired with the inputs the rule must reject, so a checker that accepts
everything fails here.
"""

from __future__ import annotations

import didactic.api as dx
import pytest

from quivers.qiec import (
    EMPTY_ROW,
    INT,
    REAL,
    UNIT,
    CheckContext,
    KernelRegistry,
)
from quivers.qiec.checking import KernelError, infer_computation, infer_value
from quivers.qiec.identifiers import ComputationId, SourceOrigin
from quivers.qiec.rows import (
    CombinationEvidence,
    ContainmentEvidence,
    RowCombination,
    RowContainment,
    RowOptional,
    RowTheory,
    closed_row,
    combination_evidence,
    concatenated,
    containment_evidence,
    entails,
    entails_combination,
    entails_containment,
    entails_optional,
    row_variable,
)
from quivers.qiec.terms import (
    Apply,
    FieldProjection,
    Lambda,
    LetRec,
    LiteralValue,
    Local,
    RecordConcat,
    RecordDefaults,
    RecordFieldValue,
    RecordRestriction,
    RecordValue,
    RecursiveBinding,
    Return,
    Var,
    VariantBranch,
    VariantCase,
    VariantEmbed,
    VariantInjection,
)
from quivers.qiec.types import (
    FunctionType,
    RecordType,
    RowField,
    TypeExpr,
    TypeRow,
    TypeVariable,
    VariantType,
)

_ORIGIN = SourceOrigin(
    module="tests",
    structural_path=("rows",),
    role="function",
    source_protocol="qvr-source/v0.22",
)
_R = row_variable("r")
_S = row_variable("s")
_T = row_variable("t")


def _row(*fields: tuple[str, TypeExpr], tail: TypeVariable | None = None) -> TypeRow:
    """A row of labelled types over an optional tail."""
    return TypeRow(
        fields=tuple(RowField(label=label, type=type_) for label, type_ in fields),
        tail=tail,
    )


# ---------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------


def test_a_row_is_its_set_of_labels_in_canonical_order() -> None:
    written = _row(("b", INT), ("a", REAL))
    assert written.labels == ("a", "b")
    assert written == _row(("a", REAL), ("b", INT))
    assert written.position("b") == 1


def test_a_row_rejects_a_repeated_label() -> None:
    with pytest.raises(dx.ValidationError, match="repeats"):
        _row(("a", INT), ("a", REAL))


def test_a_row_tail_must_be_a_row_variable() -> None:
    with pytest.raises(dx.ValidationError, match="kind Row"):
        _row(("a", INT), tail=TypeVariable(name="A"))


# ---------------------------------------------------------------------------
# entailment on closed rows: a decision procedure
# ---------------------------------------------------------------------------


def test_containment_of_closed_rows_is_decided_by_labels_and_types() -> None:
    small = closed_row([("b", INT)])
    big = closed_row([("a", REAL), ("b", INT)])
    assert entails_containment(small, big)
    assert not entails_containment(big, small)
    assert not entails_containment(closed_row([("b", REAL)]), big)


def test_combination_of_closed_rows_needs_disjoint_parts_that_cover() -> None:
    left = closed_row([("a", REAL)])
    right = closed_row([("b", INT)])
    whole = closed_row([("a", REAL), ("b", INT)])
    assert entails_combination(left, right, whole)
    assert not entails_combination(left, left, closed_row([("a", REAL)]))
    assert not entails_combination(left, right, closed_row([("a", REAL)]))
    assert not entails_combination(
        left, right, closed_row([("a", REAL), ("b", INT), ("c", UNIT)])
    )


def test_evidence_is_the_offsets_of_the_labels() -> None:
    whole = closed_row([("a", REAL), ("b", INT), ("c", UNIT)])
    assert containment_evidence(closed_row([("c", UNIT), ("a", REAL)]), whole) == (
        ContainmentEvidence(positions=(0, 2))
    )
    assert combination_evidence(
        closed_row([("b", INT)]), closed_row([("a", REAL), ("c", UNIT)]), whole
    ) == CombinationEvidence(left=(1,), right=(0, 2))


def test_evidence_is_coherent_for_every_order_a_row_is_written_in() -> None:
    whole = closed_row([("a", REAL), ("b", INT), ("c", UNIT)])
    shuffled = closed_row([("c", UNIT), ("a", REAL), ("b", INT)])
    left = closed_row([("c", UNIT), ("a", REAL)])
    assert containment_evidence(left, whole) == containment_evidence(left, shuffled)
    assert combination_evidence(
        left, closed_row([("b", INT)]), whole
    ) == combination_evidence(left, closed_row([("b", INT)]), shuffled)


def test_evidence_is_refused_for_a_predicate_that_does_not_hold() -> None:
    with pytest.raises(ValueError, match="not contained"):
        containment_evidence(closed_row([("z", INT)]), closed_row([("a", INT)]))
    with pytest.raises(ValueError, match="do not combine"):
        combination_evidence(
            closed_row([("a", INT)]), closed_row([("a", INT)]), closed_row([("a", INT)])
        )


def test_evidence_needs_closed_rows() -> None:
    with pytest.raises(ValueError, match="open until"):
        containment_evidence(_row(("a", INT), tail=_R), _row(("a", INT), tail=_R))


# ---------------------------------------------------------------------------
# entailment on open rows: sound, from stated predicates and absences
# ---------------------------------------------------------------------------


def test_an_explicit_field_is_contained_whatever_the_tail() -> None:
    assert entails_containment(closed_row([("a", INT)]), _row(("a", INT), tail=_R))
    assert not entails_containment(closed_row([("b", INT)]), _row(("a", INT), tail=_R))


def test_a_stated_combination_is_entailed_and_an_unstated_one_is_not() -> None:
    goal = RowCombination(left=_row(tail=_R), right=_row(tail=_S), result=_row(tail=_T))
    assert not entails(goal)
    assert entails(goal, RowTheory().extended([goal], []))


def test_a_stated_combination_makes_its_parts_contained_in_the_result() -> None:
    theory = RowTheory().extended(
        [RowCombination(left=_row(tail=_R), right=_row(tail=_S), result=_row(tail=_T))],
        [],
    )
    assert entails(RowContainment(smaller=_row(tail=_R), larger=_row(tail=_T)), theory)
    assert not entails(
        RowContainment(smaller=_row(tail=_T), larger=_row(tail=_R)), theory
    )


def test_extending_an_open_row_needs_its_tail_to_lack_the_new_label() -> None:
    added = closed_row([("w", REAL)])
    assert concatenated(added, _row(tail=_R)) is None
    theory = RowTheory().extended([], [_row(("w", REAL), tail=_R)])
    assert concatenated(added, _row(tail=_R), theory) == _row(("w", REAL), tail=_R)


def test_two_open_rows_combine_only_through_a_stated_predicate() -> None:
    assert concatenated(_row(tail=_R), _row(tail=_S)) is None
    stated = RowCombination(
        left=_row(tail=_R), right=_row(tail=_S), result=_row(tail=_T)
    )
    theory = RowTheory().extended([stated], [])
    assert concatenated(_row(tail=_R), _row(tail=_S), theory) == _row(tail=_T)


# ---------------------------------------------------------------------------
# the checker's rules, and what each rejects
# ---------------------------------------------------------------------------


def _record(**fields: float | int) -> RecordValue:
    """A record of literals."""
    values = tuple(
        RecordFieldValue(
            label=label,
            value=LiteralValue(
                value=value, type=REAL if isinstance(value, float) else INT
            ),
        )
        for label, value in fields.items()
    )
    return RecordValue(
        fields=values,
        result_type=RecordType(
            row=closed_row(
                [
                    (label, REAL if isinstance(value, float) else INT)
                    for label, value in fields.items()
                ]
            )
        ),
    )


def test_a_record_and_its_projection_check() -> None:
    record = _record(prior=0.5, count=2)
    assert infer_value(record, KernelRegistry()) == record.result_type
    read = FieldProjection(record=record, label="prior", result_type=REAL)
    assert infer_value(read, KernelRegistry()) == REAL


def test_projection_of_a_missing_field_is_rejected() -> None:
    with pytest.raises(KernelError, match="has no field 'weight'"):
        infer_value(
            FieldProjection(
                record=_record(prior=0.5), label="weight", result_type=REAL
            ),
            KernelRegistry(),
        )


def test_projection_at_the_wrong_type_is_rejected() -> None:
    with pytest.raises(KernelError, match="needs"):
        infer_value(
            FieldProjection(record=_record(prior=0.5), label="prior", result_type=INT),
            KernelRegistry(),
        )


def test_concatenation_of_overlapping_rows_names_the_shared_labels() -> None:
    left = _record(a=1, b=2)
    right = _record(b=3, c=4)
    combined = RecordType(row=closed_row([("a", INT), ("b", INT), ("c", INT)]))
    with pytest.raises(KernelError, match="both have the label") as raised:
        infer_value(
            RecordConcat(left=left, right=right, result_type=combined), KernelRegistry()
        )
    assert raised.value.code == "qiec-row-overlap"
    assert "b" in str(raised.value)


def test_concatenation_of_disjoint_rows_checks() -> None:
    combined = RecordType(row=closed_row([("a", INT), ("c", INT)]))
    concat = RecordConcat(left=_record(a=1), right=_record(c=4), result_type=combined)
    assert infer_value(concat, KernelRegistry()) == combined


def test_restriction_to_a_row_that_is_not_contained_is_rejected() -> None:
    record = _record(a=1, b=2)
    assert infer_value(
        RecordRestriction(
            record=record, result_type=RecordType(row=closed_row([("a", INT)]))
        ),
        KernelRegistry(),
    ) == RecordType(row=closed_row([("a", INT)]))
    with pytest.raises(KernelError, match="needs"):
        infer_value(
            RecordRestriction(
                record=record, result_type=RecordType(row=closed_row([("z", INT)]))
            ),
            KernelRegistry(),
        )


def test_injection_needs_the_label_at_the_payload_type() -> None:
    variant = VariantType(row=closed_row([("event", UNIT), ("slider", REAL)]))
    good = VariantInjection(
        label="slider", payload=LiteralValue(value=0.5, type=REAL), result_type=variant
    )
    assert infer_value(good, KernelRegistry()) == variant
    with pytest.raises(KernelError, match="no alternative 'graded'"):
        infer_value(good.with_(label="graded"), KernelRegistry())
    with pytest.raises(KernelError, match="needs"):
        infer_value(
            good.with_(payload=LiteralValue(value=1, type=INT)), KernelRegistry()
        )


def test_embedding_needs_a_containing_row() -> None:
    narrow = VariantType(row=closed_row([("event", UNIT)]))
    wide = VariantType(row=closed_row([("event", UNIT), ("slider", REAL)]))
    event = VariantInjection(
        label="event", payload=LiteralValue(value=None, type=UNIT), result_type=narrow
    )
    assert (
        infer_value(VariantEmbed(variant=event, result_type=wide), KernelRegistry())
        == wide
    )
    with pytest.raises(KernelError, match="needs"):
        infer_value(
            VariantEmbed(
                variant=event,
                result_type=VariantType(row=closed_row([("slider", REAL)])),
            ),
            KernelRegistry(),
        )


def _case(labels: tuple[str, ...]) -> VariantCase:
    """A variant case over ``<event, slider : Real>`` with the given branches."""
    variant = VariantType(row=closed_row([("event", UNIT), ("slider", REAL)]))
    scrutinee = Local(name="v", type=variant)
    payloads = {"event": UNIT, "slider": REAL}
    return VariantCase(
        scrutinee=Var(local=scrutinee),
        branches=tuple(
            VariantBranch(
                label=label,
                binder=Local(
                    name=f"p_{label}_{position}", type=payloads.get(label, REAL)
                ),
                body=Return(value=LiteralValue(value=1.0, type=REAL)),
            )
            for position, label in enumerate(labels)
        ),
        result_type=REAL,
    )


def _in_scope() -> CheckContext:
    """A context binding ``v : <event, slider : Real>``."""
    variant = VariantType(row=closed_row([("event", UNIT), ("slider", REAL)]))
    return CheckContext().extend(Local(name="v", type=variant))


def test_a_covering_variant_case_checks() -> None:
    inferred = infer_computation(
        _case(("event", "slider")), KernelRegistry(), _in_scope()
    )
    assert inferred.result == REAL and inferred.effects == EMPTY_ROW


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        (("event",), "missing slider"),
        (("event", "slider", "slider"), "repeats the alternative"),
        (("event", "slider", "graded"), "does not have"),
    ],
)
def test_a_variant_case_rejects_a_missing_repeated_or_unknown_branch(
    labels: tuple[str, ...], message: str
) -> None:
    with pytest.raises(KernelError, match=message):
        infer_computation(_case(labels), KernelRegistry(), _in_scope())


def _identity(name: str, body_type: object = REAL) -> Lambda:
    """``x -> x`` over ``Real``, or a body of another type."""
    parameter = Local(name=f"{name}_x", type=REAL)
    body = (
        Return(value=Var(local=parameter))
        if body_type == REAL
        else Return(value=LiteralValue(value=1, type=INT))
    )
    return Lambda(
        code=ComputationId.derive("tests", name),
        name=name,
        parameter=parameter,
        body=body,
        result_type=FunctionType(parameter=REAL, result=REAL, effects=EMPTY_ROW),
        origin=_ORIGIN,
    )


def test_a_function_value_and_its_application_check() -> None:
    function = _identity("id")
    assert infer_value(function, KernelRegistry()) == function.result_type
    apply = Apply(
        function=function,
        argument=LiteralValue(value=2.0, type=REAL),
        result_type=REAL,
        effects=EMPTY_ROW,
        origin=_ORIGIN,
    )
    assert infer_computation(apply, KernelRegistry()).result == REAL


def test_a_function_whose_body_returns_another_type_is_rejected() -> None:
    with pytest.raises(KernelError, match="returns Int"):
        infer_value(_identity("wrong", INT), KernelRegistry())


def test_an_application_to_an_argument_of_another_type_is_rejected() -> None:
    with pytest.raises(KernelError, match="applied to a value of type Int"):
        infer_computation(
            Apply(
                function=_identity("id"),
                argument=LiteralValue(value=2, type=INT),
                result_type=REAL,
                effects=EMPTY_ROW,
                origin=_ORIGIN,
            ),
            KernelRegistry(),
        )


def test_local_recursion_sees_its_own_group() -> None:
    loop_type = FunctionType(parameter=REAL, result=REAL, effects=EMPTY_ROW)
    loop = Local(name="loop", type=loop_type)
    parameter = Local(name="n", type=REAL)
    body = Apply(
        function=Var(local=loop),
        argument=Var(local=parameter),
        result_type=REAL,
        effects=EMPTY_ROW,
        origin=_ORIGIN,
    )
    group = LetRec(
        bindings=(
            RecursiveBinding(
                binder=loop,
                function=Lambda(
                    code=ComputationId.derive("tests", "loop"),
                    name="loop",
                    parameter=parameter,
                    body=body,
                    result_type=loop_type,
                    origin=_ORIGIN,
                ),
            ),
        ),
        body=Return(value=Var(local=loop)),
    )
    assert infer_computation(group, KernelRegistry()).result == loop_type
    unbound = group.with_(body=Return(value=Var(local=loop.with_(name="other"))))
    with pytest.raises(KernelError, match="unbound"):
        infer_computation(unbound, KernelRegistry())


# ---------------------------------------------------------------------------
# optional containment and records completed with defaults
# ---------------------------------------------------------------------------

_SOLVE = closed_row([("iterations", INT), ("tolerance", REAL)])
_BOUNDS = closed_row([("closure", INT), ("states", INT)])
_FULL = RecordType(
    row=closed_row(
        [("closure", INT), ("iterations", INT), ("states", INT), ("tolerance", REAL)]
    )
)


def test_optional_containment_of_closed_rows_allows_absence_but_not_another_type() -> (
    None
):
    assert entails_optional(_SOLVE, _BOUNDS)
    assert entails_optional(_SOLVE, closed_row([("states", INT), ("tolerance", REAL)]))
    assert not entails_optional(
        _SOLVE, closed_row([("states", INT), ("tolerance", INT)])
    )
    assert not entails_optional(_row(tail=_R), _BOUNDS)


def test_optional_containment_in_a_tail_needs_an_absence_or_a_statement() -> None:
    open_row = _row(("states", INT), tail=_R)
    assert not entails_optional(_SOLVE, open_row)
    stated = RowOptional(optional=_SOLVE, larger=_row(tail=_R))
    assert entails(stated, RowTheory().extended([stated], []))
    assert entails_optional(_SOLVE, open_row, RowTheory().extended([stated], []))
    lacking = RowTheory().extended(
        [], [_row(("iterations", INT), ("tolerance", REAL), tail=_R)]
    )
    assert entails_optional(_SOLVE, _row(tail=_R), lacking)
    placed = RowContainment(smaller=_SOLVE, larger=_row(tail=_R))
    assert entails_optional(_SOLVE, _row(tail=_R), RowTheory().extended([placed], []))
    elsewhere = RowOptional(optional=_SOLVE, larger=_row(tail=_S))
    assert not entails_optional(
        _SOLVE, _row(tail=_R), RowTheory().extended([elsewhere], [])
    )


def _defaults() -> RecordValue:
    return _record(iterations=100000, tolerance=1e-13)


def test_a_record_lacking_defaulted_fields_is_completed() -> None:
    completed = RecordDefaults(
        record=_record(states=10, closure=2),
        defaults=_defaults(),
        result_type=_FULL,
    )
    assert infer_value(completed, KernelRegistry()) == _FULL
    given = RecordDefaults(
        record=_record(states=10, closure=2, tolerance=0.5, extra=1),
        defaults=_defaults(),
        result_type=_FULL,
    )
    assert infer_value(given, KernelRegistry()) == _FULL


def test_completion_refuses_a_missing_required_field_or_a_mistyped_default() -> None:
    with pytest.raises(KernelError, match="needs .*<= "):
        infer_value(
            RecordDefaults(
                record=_record(states=10), defaults=_defaults(), result_type=_FULL
            ),
            KernelRegistry(),
        )
    with pytest.raises(KernelError, match="<=\\?"):
        infer_value(
            RecordDefaults(
                record=_record(states=10, closure=2, tolerance=1),
                defaults=_defaults(),
                result_type=_FULL,
            ),
            KernelRegistry(),
        )
    with pytest.raises(KernelError, match="not a field of"):
        infer_value(
            RecordDefaults(
                record=_record(states=10, closure=2),
                defaults=_record(iterations=1, tolerance=1e-13, other=1),
                result_type=_FULL,
            ),
            KernelRegistry(),
        )


def test_completion_of_an_open_record_needs_the_stated_predicates() -> None:
    open_type = RecordType(row=_row(tail=_R))
    local = Local(name="limits", type=open_type)
    completed = RecordDefaults(
        record=Var(local=local), defaults=_defaults(), result_type=_FULL
    )
    bare = CheckContext().extend(local)
    with pytest.raises(KernelError, match="needs"):
        infer_value(completed, KernelRegistry(), bare)
    only_required = bare.with_rows(
        RowTheory().extended(
            [RowContainment(smaller=_BOUNDS, larger=_row(tail=_R))], []
        )
    )
    with pytest.raises(KernelError, match="<=\\?"):
        infer_value(completed, KernelRegistry(), only_required)
    stated = bare.with_rows(
        RowTheory().extended(
            [
                RowContainment(smaller=_BOUNDS, larger=_row(tail=_R)),
                RowOptional(optional=_SOLVE, larger=_row(tail=_R)),
            ],
            [],
        )
    )
    assert infer_value(completed, KernelRegistry(), stated) == _FULL
