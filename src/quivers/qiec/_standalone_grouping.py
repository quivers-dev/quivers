"""Report exact grouping of rows whose keys have already been supplied."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from quivers.core.algebras import LOG_PROB
from quivers.qiec._lexical_outcome_plan import normalized_row_complexity
from quivers.qiec.contracts import (
    WORD_RAM_EXPECTED_HASHING,
    ComplexityBound,
    ComplexityClaim,
    ComplexityParameter,
    GroupingRecord,
    Phase,
    PhaseInapplicable,
    Unresolved,
)

if TYPE_CHECKING:
    from quivers.qiec.effects import HandlerDef
    from quivers.qiec.evaluator import RuntimeRequest
    from quivers.qiec.foreign import DeductionOutcomeGrouping


_RESOURCES: tuple[Literal["time"], Literal["space"]] = ("time", "space")
_WORK = ComplexityClaim(
    query="raw log mass per positive supplied key",
    model=WORD_RAM_EXPECTED_HASHING,
    parameters=(
        ComplexityParameter(name="N", meaning="supplied rows including zero weights"),
        ComplexityParameter(
            name="D", meaning="distinct supplied keys including zero mass"
        ),
        ComplexityParameter(
            name="S",
            meaning="total words of supplied key values expanded by structural occurrence",
        ),
    ),
    bounds=tuple(
        ComplexityBound(
            phase=phase,
            resource=resource,
            expression=expression,
            status=Unresolved(
                obligation="no matching lower bound for the complete phase"
            ),
        )
        for phase, time, space in (
            (Phase.EXECUTION, "1 + N + S", "1 + N + D + S"),
            (Phase.DIFFERENTIATION, "1 + N + D", "1 + N + D"),
            (Phase.REFIT, "1 + N + S + D", "1 + N + D + S"),
        )
        for resource, expression in zip(_RESOURCES, (time, space), strict=True)
    ),
    inapplicable=(
        PhaseInapplicable(
            phase=Phase.CONSTRUCTION,
            reason="the reducer receives an existing checked row list",
        ),
    ),
    conditions=(
        "key equality uses nominal constructor identities and ordered fields, with exact discrete scalar equality",
        "S charges cold hashing and repeated structural words even for a shared runtime key graph",
        "one comparison to a representative is bounded by the queried key's expanded size",
        "expected bounded probes per lookup give linear key work; adversarial collisions "
        "can cost O((D + 1) (N + S))",
        "forward space includes weight lists, key hash summaries and the largest traversal stack",
        "one reverse pass covers grouping at fixed keys and support; scalar operations have fixed precision",
        "the reverse bound is for the additional adjoints given the scalar tape; "
        "the refit space bound includes forward retention",
        "input validation and key preparation precede this stage; optional trace metadata, "
        "device scheduling and caller-held data are excluded",
    ),
)
_NORMALIZED_WORK = normalized_row_complexity(
    _WORK, "normalized log mass per positive supplied key"
)


def grouping_record_trace(
    definition: HandlerDef,
    grouping: DeductionOutcomeGrouping,
    request: RuntimeRequest,
    normalized: bool,
    input_rows: int,
    distinct_keys: int,
    positive_rows: int,
) -> dict[str, object]:
    """Record the checked reducer without a certified producer of the input rows.

    Parameters
    ----------
    definition, grouping
        The installed handler and checked input and output row layout.
    request
        The operation that grouped exactly those supplied rows.
    normalized
        Whether the successful result shares a finite common log normalizer.
    input_rows, distinct_keys, positive_rows
        The actual row count, distinct keys before support filtering, and
        positive rows returned by the reducer.

    Returns
    -------
    dict of str to object
        The operation address and its portable reducer-local record.
    """
    from quivers.qiec.serialization import dumps

    record = GroupingRecord(
        handler=definition.id,
        operation=request.operation,
        row_type=definition.output_type,
        key_type=grouping.key_type,
        empty=grouping.empty,
        entry=grouping.entry,
        normalized=normalized,
        input_rows=input_rows,
        distinct_keys=distinct_keys,
        positive_rows=positive_rows,
        algebra=LOG_PROB.subject,
        claims=LOG_PROB.claims(),
        complexity=_NORMALIZED_WORK if normalized else _WORK,
    )
    return {
        "instance": str(request.instance),
        "address": request.address,
        "record": dumps(record),
    }


__all__: list[str] = []
