"""Requirements of the fixed checked lexical item and proof queries."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from quivers.core.algebras import LOG_PROB
from quivers.qiec.canonical import tensor_type
from quivers.qiec.contracts import (
    WORD_RAM_EXPECTED_HASHING,
    AbsoluteLogError,
    AccuracyContract,
    Acyclic,
    ComplexityBound,
    ComplexityClaim,
    ComplexityParameter,
    Control,
    DerivativeSemantics,
    InterpretationId,
    NoRetention,
    NormalizedWeightRows,
    Numerics,
    Phase,
    ProjectedWeightRows,
    QuerySpec,
    Rational,
    Target,
    Unresolved,
    Weight,
    WeightedProofRows,
)
from quivers.qiec.kinds import NAT, IndexBinder
from quivers.qiec.rules import RulePresentation
from quivers.qiec.types import BOOL, INT, REAL, STRING, IndexLiteral, TypeApplication
from quivers.stochastic.planning import Alternative, PlanRecord

if TYPE_CHECKING:
    import torch

    from quivers.qiec.effects import HandlerDef
    from quivers.qiec.foreign import DeductionOutcomes, DeductionProofs
    from quivers.qiec.identifiers import OperationId


OUTCOME_ALGORITHM = "indexed-packed-forest-topological-fold"
"""The schedule run by the checked lexical outcome provider."""

PROOF_ALGORITHM = "indexed-packed-forest-budgeted-enumeration"
"""The schedule run by the checked lexical proof provider."""

NORMALIZATION_ASSUMPTION = (
    "the common log normalizer is finite, so its mathematical mass is positive; "
    "a zero or nonfinite total is refused"
)
"""The runtime gate every successful normalized-row report has passed."""

_SETUP = "(m + 1)^3 P^2 + S (T + 1) + B^3 + W + n + J + V + E + R"
_CHART_SPACE = "(m + 1)^2 P + S + T + B^2 + W + n + I + V + E + R"
_FOLD = "V + A + S + K"
_REVERSE = "(A + 1) (W + 1) + V"
_PHASES = (
    (Phase.CONSTRUCTION, _SETUP, _CHART_SPACE),
    (Phase.EXECUTION, _FOLD, f"{_CHART_SPACE} + K"),
    (Phase.DIFFERENTIATION, _REVERSE, _REVERSE),
    (
        Phase.REFIT,
        f"{_SETUP} + {_FOLD} + {_REVERSE}",
        f"{_CHART_SPACE} + K + {_REVERSE}",
    ),
)

_RESOURCES: tuple[Literal["time"], Literal["space"]] = ("time", "space")

_GROUNDING_PARAMETERS = tuple(
    ComplexityParameter(name=name, meaning=meaning)
    for name, meaning in (
        ("P", "presentation and index-pattern nodes and binders"),
        ("m", "maximum number of premise positions in a rule"),
        ("S", "constructor symbols of the closed index sort"),
        ("T", "nodes in all lexical category and form payloads"),
        ("B", "maximum bit width of integers used by the exact range check"),
        ("W", "scalar entries in the supplied log-weight tensor"),
        ("n", "length of the input sentence"),
        (
            "J",
            "word and term visits in lexical lookup, building indexes, matching "
            "candidates, instantiating conclusions, and hashing and comparing keys",
        ),
        ("I", "words held by chart indexes, grounded terms and bindings"),
        ("V", "ground items in the constructed forest"),
        ("E", "input or grounded rule edges in that forest"),
        ("R", "ordered premise references in that forest"),
        ("A", "edges and ordered premise references among goal ancestors"),
    )
)

_GROUNDING_CONDITIONS = (
    "fixed dtype, constant work per scalar log semiring operation",
    "table access has expected constant overhead after charging key visits",
    "preparing keyed fallback trigger orders considers at most m + 1 "
    "triggers and m rounds of at most m patterns per rule",
    "lexical decoding checks private constructor membership and arity "
    "at every node, each with at most S names to scan",
    "the range check charges exact integer and rational work, including "
    "nullable proof size, with a conservative cubic bound in operand bits",
)

_WORK = ComplexityClaim(
    query="raw log mass of each distinct full-span item",
    model=WORD_RAM_EXPECTED_HASHING,
    parameters=(
        *_GROUNDING_PARAMETERS,
        ComplexityParameter(
            name="K",
            meaning="word and term visits to hash and compare output keys and reify rows",
        ),
    ),
    bounds=tuple(
        ComplexityBound(
            phase=phase,
            resource=resource,
            expression=expression,
            status=Unresolved(obligation="no matching lower bound for this phase"),
        )
        for phase, time, space in _PHASES
        for resource, expression in zip(_RESOURCES, (time, space), strict=True)
    ),
    conditions=(
        *_GROUNDING_CONDITIONS,
        "the fold scans the original item order, but evaluates only goal ancestors",
        "fixed support and a single reverse pass from the returned weights",
        "there are at most A live weight selections and each reverse from "
        "a tensor selection may allocate a dense W-entry adjoint",
        "one refit rebuilds the lexical chart and its live autograd graph",
        "the bounds concern provider work, including output reification, "
        "excluding optional trace metadata and the caller's program",
    ),
)


def _row_reduction_complexity(
    work: ComplexityClaim,
    quantity: str,
    count: ComplexityParameter,
    condition: str,
) -> ComplexityClaim:
    """Extend the running and storage costs by a linear row reduction.

    Parameters
    ----------
    work
        The cost bounds before the reduction.
    quantity
        The quantity the complete stage computes.
    count
        The operation's row count parameter.
    condition
        The reason the added work and saved values are linear in that count.

    Returns
    -------
    ComplexityClaim
        The same construction bounds and the extended execution, reverse,
        and refit bounds.
    """
    return work.with_(
        query=quantity,
        parameters=(*work.parameters, count),
        bounds=tuple(
            bound
            if bound.phase == Phase.CONSTRUCTION
            else bound.with_(expression=f"{bound.expression} + {count.name}")
            for bound in work.bounds
        ),
        conditions=(*work.conditions, condition),
    )


def normalized_row_complexity(work: ComplexityClaim, quantity: str) -> ComplexityClaim:
    """Add one finite log normalizer, its broadcast subtraction, and their reverse.

    Parameters
    ----------
    work
        The executed raw row fold's time and space claims.
    quantity
        The quantity to which the additional normalization applies.

    Returns
    -------
    ComplexityClaim
        The same construction bound, with one linear pass in the positive
        row count added to work and live storage for the other phases.
    """
    return _row_reduction_complexity(
        work,
        quantity,
        ComplexityParameter(
            name="H", meaning="positive rows sharing one log normalizer"
        ),
        "stacking, summing, checking, subtracting and differentiating the common "
        "log normalizer each visit at most H positive rows",
    )


def _guarded_complexity(work: ComplexityClaim) -> ComplexityClaim:
    """Charge all guard decisions and the largest temporary guard invocation.

    Parameters
    ----------
    work
        The same packed query's bounds before charging its checked guards.

    Returns
    -------
    ComplexityClaim
        The construction and refit bounds including checked guard work.
    """
    extra = {
        "time": "D (1 + Q_g) + L_g + P_g X_g + S_g U_g",
        "space": "Q_g + M_g",
    }
    return work.with_(
        parameters=(
            *work.parameters,
            *(
                ComplexityParameter(name=name, meaning=meaning)
                for name, meaning in (
                    ("D", "actual checked guard decisions on completed matches"),
                    ("Q_g", "maximum guard body size in syntax and operand words"),
                    ("L_g", "all matched arguments across guard invocations"),
                    ("X_g", "term-valued matched arguments across guard invocations"),
                    ("P_g", "maximum words scanned in a matched rule's telescope"),
                    ("U_g", "constructor occurrences reified across guard invocations"),
                    ("S_g", "maximum vocabulary word visits per constructor check"),
                    (
                        "M_g",
                        "largest invocation's combined argument and reified node count",
                    ),
                )
            ),
        ),
        bounds=tuple(
            bound.with_(expression=f"{bound.expression} + {extra[bound.resource]}")
            if bound.phase in (Phase.CONSTRUCTION, Phase.REFIT)
            else bound
            for bound in work.bounds
        ),
        conditions=(
            *work.conditions,
            "each successful guard is a closed, call-free Int and Bool body, "
            "optionally with case over the deduction's owned item family",
            "guard evaluation visits each executed syntax occurrence once; "
            "body size includes branch search and binding fields",
            "term arguments use a telescope lookup and reify and check every "
            "constructor occurrence, including children a guard does not inspect",
            "a guard runs before recording an edge; guards are sequential and "
            "their work saves no values for the weight derivative",
            "D is measured; the other guard parameters describe work or space "
            "that this trace does not measure",
        ),
    )


def _guard_trace(presentation: RulePresentation, decisions: int) -> dict[str, object]:
    """Record the actual guard bindings and checked bodies of this presentation.

    Parameters
    ----------
    presentation
        The exact checked presentation used by the indexed forest.
    decisions
        All guard calls, including the calls that did not admit an edge.

    Returns
    -------
    dict of str to object
        The count and a portable pair of ordered rule bindings and shared
        bodies: the conditions, then the recursive computations they call,
        and the views of the rules when any has one.
    """
    from quivers.qiec.serialization import dumps

    bindings = tuple(
        (
            rule.id,
            guard,
            tuple(
                binder for binder in rule.telescope if binder.name in guard.arguments
            ),
        )
        for rule in presentation.rules
        if (guard := rule.side_condition) is not None
    )
    views = tuple((rule.id, rule.views) for rule in presentation.rules if rule.views)
    return {
        "checked_rule_guards": decisions,
        "guard_bindings": dumps(
            (
                bindings,
                (*presentation.conditions, *presentation.total),
                *((views,) if views else ()),
            )
        ),
    }


def lexical_outcome_plan_trace(
    descriptor: DeductionOutcomes,
    definition: HandlerDef,
    operation: OperationId,
    tokens: int,
    terms: int,
    weights: torch.Tensor,
    selector: str,
    projection: int | None,
    normalized: bool,
    guard_decisions: int,
) -> dict[str, object]:
    """Describe the checked lexical operation that just returned its outcome rows.

    Parameters
    ----------
    descriptor
        The original checked lexical declaration.
    definition, operation
        The installed handler and its executed operation identity.
    tokens, terms
        The actual sentence and lexical payload extents.
    weights
        The actual unbatched log-weight input.
    selector, projection
        The requested built-in key and the actual judgment index used for
        it. None denotes the entire item.
    normalized
        Whether the returned positive rows share a finite log normalizer.
    guard_decisions
        The indexed chart's actual number of checked guard calls.

    Returns
    -------
    dict of str to object
        The checked plan record and the concrete request and result identities.
    """
    from quivers.qiec.numbers import NumberDomain
    from quivers.qiec.serialization import dumps

    presentation = descriptor.presentation
    assert isinstance(presentation, RulePresentation)
    numerics = NumberDomain.of(weights)
    retention = NoRetention()
    source: Weight | ProjectedWeightRows = Weight()
    work = _WORK
    item = "full-span item"
    key_assumption = (
        "full item identity is the key; distinct lexical occurrence weights sum"
    )
    if projection is not None:
        (judgment,) = presentation.judgments
        field = judgment.indices[projection]
        assert isinstance(field, IndexBinder)
        source = ProjectedWeightRows(
            judgment=judgment.id,
            position=projection,
            field=field,
        )
        item = f"{selector} of a full-span item"
        key_assumption = (
            "one checked judgment index determines the key; every full-span "
            "item contributes its own proof weight to the sum for that key"
        )
        work = _row_reduction_complexity(
            work,
            f"raw log mass per positive {item}",
            ComplexityParameter(
                name="G",
                meaning="full-span item weights before grouping by the checked index",
            ),
            "G counts grouping inputs even when several items have the same projected key; "
            "stacking, reducing, storing and differentiating their weights use O(G) work and space",
        )
    mass = "normalized" if normalized else "raw"
    quantity = f"{mass} log mass per positive {item}"
    guarded = bool(presentation.conditions)
    if guarded:
        work = _guarded_complexity(work)
    record = PlanRecord(
        query=QuerySpec(
            presentation=presentation.id,
            interpretation=InterpretationId.derive(presentation.id, "weight"),
            observable=NormalizedWeightRows(source=source) if normalized else source,
            input_types=(
                *_lexical_input_types(descriptor, tokens, terms, weights),
                STRING,
                BOOL,
            ),
            retention=retention,
        ),
        recursion=Acyclic(),
        accuracy=AccuracyContract(
            numerics=Numerics(dtype=numerics.real, domain="log"),
            target=Target(quantity=quantity, metric=AbsoluteLogError()),
        ),
        retention=retention,
        algebra=LOG_PROB.subject,
        claims=LOG_PROB.claims(),
        algorithm=OUTCOME_ALGORITHM,
        assumptions=(
            "finite contiguous span presentation with acyclic equal-width dependencies",
            key_assumption,
            "the declared span range check applies to each finite log weight; "
            "negative infinity denotes structural zero",
            "the result holds typed rows only; occurrence edges and ordered premise "
            "references are retained inside the provider until the fold returns",
            "the host fold has no compute or memory cap; QIEC step fuel does not "
            "charge each chart or reification operation",
            *(
                (
                    "guards use the trace's checked rule bindings and bodies; a guarded "
                    "match contributes edges and weight only when its guard returns true",
                )
                if guarded
                else ()
            ),
            *((NORMALIZATION_ASSUMPTION,) if normalized else ()),
        ),
        structure=presentation.analysis,
        complexity=normalized_row_complexity(work, quantity) if normalized else work,
        alternatives=(
            Alternative(
                algorithm="proof enumeration",
                reason="it preserves the finite mass but requires work in the "
                "unfolded proof sizes and an explicit proof budget",
            ),
            Alternative(
                algorithm="two-pass weight evaluation",
                reason="eligible acyclic weight runs may avoid keeping grounded "
                "edges; this operation uses the checked lexical forest schedule",
            ),
        ),
        backward="autograd",
        joins=descriptor._item_outcome_joins,
    )
    return {
        "handler": str(definition.id),
        "operation": str(operation),
        "presentation": str(presentation.id),
        "output_type": dumps(definition.output_type),
        "selector": selector,
        "normalized": normalized,
        **({"positive_total_mass": True} if normalized else {}),
        "sentence_length": tokens,
        "start": descriptor.start,
        "device": numerics.device,
        "span_order": (
            ("equal_width_height", descriptor.span_order.height),
            ("maximum_arity", descriptor.span_order.maximum_arity),
            ("nullable", descriptor.span_order.nullable),
        ),
        "temporary_provenance": "packed-forest",
        "derivative": dumps(DerivativeSemantics()),
        "derivative_inputs": "ordered finite log weights at fixed support",
        **(_guard_trace(presentation, guard_decisions) if guarded else {}),
        "plan": dumps(record),
    }


_PROOF_EXECUTION = "P + V + A C^2 + (m + 1) Q + U + G"
_PROOF_SPACE = f"{_CHART_SPACE} + V C + (m + 1) Q + U + G"
_PROOF_REVERSE = f"Q + {_REVERSE}"
_PROOF_PHASES = (
    (Phase.CONSTRUCTION, _SETUP, _CHART_SPACE),
    (Phase.EXECUTION, _PROOF_EXECUTION, _PROOF_SPACE),
    (Phase.DIFFERENTIATION, _PROOF_REVERSE, _PROOF_REVERSE),
    (
        Phase.REFIT,
        f"{_SETUP} + {_PROOF_EXECUTION} + {_PROOF_REVERSE}",
        f"{_PROOF_SPACE} + {_PROOF_REVERSE}",
    ),
)
_PROOF_WORK = ComplexityClaim(
    query="positive-weight structural proof rows of all requested full-span items",
    model=WORD_RAM_EXPECTED_HASHING,
    parameters=(
        *_GROUNDING_PARAMETERS,
        ComplexityParameter(
            name="C",
            meaning="maximum bit width of proof caps and sums of saturated root counts",
        ),
        ComplexityParameter(
            name="Q",
            meaning="unfolded structural proof nodes across all full-span root derivations",
        ),
        ComplexityParameter(name="U", meaning="words in the materialized typed rows"),
        ComplexityParameter(
            name="G",
            meaning="word and index visits in proof-value lifting, certification and reification",
        ),
    ),
    bounds=tuple(
        ComplexityBound(
            phase=phase,
            resource=resource,
            expression=expression,
            status=Unresolved(obligation="no matching lower bound for this phase"),
        )
        for phase, time, space in _PROOF_PHASES
        for resource, expression in zip(_RESOURCES, (time, space), strict=True)
    ),
    conditions=(
        *_GROUNDING_CONDITIONS,
        "saturated counts per goal ancestor, computed "
        "with constant many C-bit operations per edge or premise reference",
        "a successful preflight makes each useful subderivation extend to a "
        "distinct node position in a requested complete proof for some fixed "
        "enclosing context of that item",
        "ordered Cartesian prefixes can copy their premises up to m times; "
        "the derivation list is linear in Q at fixed maximum arity",
        "only positive-weight rows reach typed constructor reification; "
        "the structural cap check precedes proof enumeration and edge weight assignment",
        "fixed support and a single reverse pass from the returned weights",
        "indexed lexical reads may each produce a dense W-entry adjoint",
        "one refit regrounds, rechecks the caps, reifies proof values, and rebuilds "
        "the autograd tape",
        "the bounds exclude optional trace metadata and the caller's program",
    ),
)


def _lexical_input_types(
    descriptor: DeductionOutcomes, tokens: int, terms: int, weights: torch.Tensor
) -> tuple[TypeApplication, ...]:
    """Give the canonical types at the actual extents of one checked request.

    Parameters
    ----------
    descriptor
        The checked lexical declaration.
    tokens, terms
        The actual sentence and lexical payload extents.
    weights
        The actual unbatched log-weight input.

    Returns
    -------
    tuple of TypeApplication
        The sentence, lexical values, and weights tensor types, in that order.
    """
    return (
        tensor_type(STRING, (IndexLiteral(value=tokens, sort=NAT),)),
        tensor_type(descriptor.item_type, (IndexLiteral(value=terms, sort=NAT),)),
        tensor_type(REAL, (IndexLiteral(value=weights.numel(), sort=NAT),)),
    )


def proof_rows_plan_trace(
    descriptor: DeductionProofs,
    definition: HandlerDef,
    operation: OperationId,
    tokens: int,
    terms: int,
    weights: torch.Tensor,
    max_proofs: int,
    max_nodes: int | None,
    normalized: bool,
    guard_decisions: int,
) -> dict[str, object]:
    """Describe the checked lexical proof enumeration that produced the rows.

    Parameters
    ----------
    descriptor
        The original checked lexical and proof declarations.
    definition, operation
        The installed handler and its executed operation identity.
    tokens, terms
        The actual sentence and lexical payload extents.
    weights
        The actual unbatched log-weight input.
    max_proofs, max_nodes
        The structural preflight caps. A missing node cap permits any
        unfolded size at the declared row count.
    normalized
        Whether the returned weights share a positive normalizer.
    guard_decisions
        The indexed chart's actual number of checked guard calls.

    Returns
    -------
    dict of str to object
        The checked plan record and the concrete request and result identities.
    """
    from quivers.qiec.numbers import NumberDomain
    from quivers.qiec.serialization import dumps

    chart = descriptor.chart
    presentation = chart.presentation
    assert isinstance(presentation, RulePresentation)
    numerics = NumberDomain.of(weights)
    retention = NoRetention()
    guarded = bool(presentation.conditions)
    controls = (Control(name="max_proofs", value=Rational(numerator=max_proofs)),)
    if max_nodes is not None:
        controls += (Control(name="proof_nodes", value=Rational(numerator=max_nodes)),)
    record = PlanRecord(
        query=QuerySpec(
            presentation=presentation.id,
            interpretation=InterpretationId.derive(presentation.id, "weight"),
            observable=WeightedProofRows(normalized=normalized),
            input_types=(
                *_lexical_input_types(chart, tokens, terms, weights),
                INT,
                BOOL,
            ),
            retention=retention,
        ),
        recursion=Acyclic(),
        accuracy=AccuracyContract(
            numerics=Numerics(dtype=numerics.real, domain="log"),
            target=Target(
                quantity=(
                    "normalized log mass per positive full-span derivation"
                    if normalized
                    else "raw log mass per positive full-span derivation"
                ),
                metric=AbsoluteLogError(),
            ),
            controls=controls,
        ),
        retention=retention,
        algebra=LOG_PROB.subject,
        claims=LOG_PROB.claims(),
        algorithm=PROOF_ALGORITHM,
        assumptions=(
            "finite contiguous span presentation with acyclic equal-width dependencies",
            "typed proof rows preserve each occurrence and the original premise order",
            "caps count structural root derivations and unfolded nodes across distinct "
            "full-span goals before any weight-dependent omission",
            "exceeding either cap refuses the entire request before proof enumeration",
            "normalization requires positive total mass",
            "the host fold has no general compute or memory budget; its controls cap "
            "the structural proof list and, when requested, its unfolded nodes",
            *(
                (
                    "guards use the trace's checked rule bindings and bodies; "
                    "only guard-admitted derivations count toward either cap",
                )
                if guarded
                else ()
            ),
        ),
        structure=presentation.analysis,
        complexity=_guarded_complexity(_PROOF_WORK) if guarded else _PROOF_WORK,
        alternatives=(
            Alternative(
                algorithm=OUTCOME_ALGORITHM,
                reason="one total per item merges the distinct derivations required "
                "by the observable",
            ),
            Alternative(
                algorithm="return the packed forest",
                reason="the forest supports later unfolding, while this request "
                "returns the checked weighted proof values themselves",
            ),
        ),
        backward="autograd",
        joins=chart._item_outcome_joins,
    )
    return {
        "handler": str(definition.id),
        "operation": str(operation),
        "presentation": str(presentation.id),
        "proof_presentation": str(descriptor.proof_presentation.id),
        "output_type": dumps(definition.output_type),
        "normalized": normalized,
        "sentence_length": tokens,
        "start": chart.start,
        "device": numerics.device,
        "span_order": (
            ("equal_width_height", chart.span_order.height),
            ("maximum_arity", chart.span_order.maximum_arity),
            ("nullable", chart.span_order.nullable),
        ),
        "temporary_provenance": "packed-forest-and-shared-derivations",
        "derivative": dumps(DerivativeSemantics()),
        "derivative_inputs": "ordered finite log weights at fixed support",
        **(_guard_trace(presentation, guard_decisions) if guarded else {}),
        "plan": dumps(record),
    }


__all__: list[str] = []
