"""Calls into panproto's theory engine, returning typed records.

Each function here makes one request of panproto's generalized algebraic
theory engine and returns the answer as records from
[`quivers.gat.records`][quivers.gat.records]:

- composition: `compose_diagram` computes the
  [colimit](https://ncatlab.org/nlab/show/colimit) of a diagram of
  theories, with the helpers `compose_span`, `compose_by_name`,
  `compose_discrete`, and `extend_theory`;
- views: `check_view` checks that a proposed
  [theory morphism](https://ncatlab.org/nlab/show/morphism+of+theories)
  is one, and reports each domain equation as a discharged, derivable,
  assumed, or refused obligation;
- rewriting: `rewrite_system_report` and `normalize`;
- models: `verify_model`, `reduct_model` (the
  [reduct](https://ncatlab.org/nlab/show/reduct) along a morphism),
  `sigma_model` (its left adjoint, the free extension), and `pi_model`
  (its right adjoint, where it exists);
- change: `classify_change` compares two versions of a theory.

Refusals are raised as [`quivers.gat.errors`][quivers.gat.errors]
exceptions with typed detail.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Mapping, Sequence

import panproto

from quivers.gat.errors import CompositionRefused, ModelRefused, ViewRefused
from quivers.gat.records import (
    SYMBOL_KINDS,
    AddedEquation,
    Assumed,
    BoolValue,
    Carrier,
    CheckOutcome,
    CheckRecord,
    CHANGE_KINDS,
    ChangeClassification,
    CheckStatus,
    CheckSubject,
    ClashPolicy,
    CoconeSubject,
    ComposedTheory,
    CompositionConflict,
    CompositionMode,
    CompositionReport,
    ConstructorValue,
    CriticalPair,
    Derivable,
    DiagramEdge,
    DiagramSubject,
    Discharged,
    DuplicateNodeLabel,
    EdgeSubject,
    EquationViolation,
    Failed,
    FiniteModel,
    Freshening,
    IllTypedResult,
    IllTypedTransport,
    Inapplicable,
    Incomplete,
    IntValue,
    InvalidLeg,
    InvalidNode,
    InvalidNodeLabel,
    ListValue,
    MapEntry,
    MapValue,
    ModelVerification,
    MorphismRecord,
    NameClash,
    NameConflict,
    NodeInclusion,
    NodeSubject,
    NormalForm,
    NotACocone,
    NullValue,
    Obligation,
    OperationTable,
    OpSignatureMismatch,
    Passed,
    PassedByEquation,
    Provenance,
    ProvenanceEntry,
    QuotientNotRepresentable,
    Refused,
    RewriteSystemReport,
    RuleViolation,
    SigmaExtension,
    SignatureDefect,
    SortSignatureMismatch,
    StrValue,
    SymbolKind,
    SymbolRef,
    TableEntry,
    TheoryChange,
    TheoryChangeReport,
    UnitPair,
    UnknownNodeLabel,
    Value,
    ViewCheck,
    Witness,
    WitnessKind,
)

type Json = str | int | float | bool | None | list[Json] | dict[str, Json]
"""A JSON value as panproto's serde shapes arrive in Python."""

type PyValue = (
    bool | int | str | None | list[PyValue] | dict[str, PyValue] | panproto.Constructor
)
"""A model value as panproto's Python surface represents it."""


# ---------------------------------------------------------------------------
# Serde helpers
# ---------------------------------------------------------------------------


def _variant(value: Json, what: str) -> tuple[str, Json]:
    """Split an externally tagged serde enum value into its tag and payload.

    Parameters
    ----------
    value : Json
        A bare string (a unit variant) or a one-key mapping.
    what : str
        What is being read, named in the diagnostic.

    Returns
    -------
    tuple of str and Json
        The variant's tag and its payload (``None`` for a unit variant).

    Raises
    ------
    ValueError
        If the value is neither a string nor a one-key mapping.
    """
    if isinstance(value, str):
        return value, None
    if isinstance(value, dict) and len(value) == 1:
        ((tag, payload),) = value.items()
        return tag, payload
    raise ValueError(f"{what} is not an externally tagged variant: {value!r}")


def _field(payload: Json, key: str, what: str) -> Json:
    """Read one field of a serde struct payload.

    Parameters
    ----------
    payload : Json
        The payload, which must be a mapping.
    key : str
        The field.
    what : str
        What is being read, named in the diagnostic.

    Returns
    -------
    Json
        The field's value.

    Raises
    ------
    ValueError
        If the payload is not a mapping or lacks the field.
    """
    if not isinstance(payload, dict) or key not in payload:
        raise ValueError(f"{what} has no field {key!r}: {payload!r}")
    return payload[key]


def _str(value: Json, what: str) -> str:
    """Require a JSON string.

    Parameters
    ----------
    value : Json
        The value.
    what : str
        What it is, named in the diagnostic.

    Returns
    -------
    str
        The string.

    Raises
    ------
    ValueError
        If the value is not a string.
    """
    if not isinstance(value, str):
        raise ValueError(f"{what} is not a string: {value!r}")
    return value


def _int(value: Json, what: str) -> int:
    """Require a JSON integer.

    Parameters
    ----------
    value : Json
        The value.
    what : str
        What it is, named in the diagnostic.

    Returns
    -------
    int
        The integer.

    Raises
    ------
    ValueError
        If the value is not an integer.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} is not an integer: {value!r}")
    return value


def _bool(value: Json, what: str) -> bool:
    """Require a JSON boolean.

    Parameters
    ----------
    value : Json
        The value.
    what : str
        What it is, named in the diagnostic.

    Returns
    -------
    bool
        The boolean.

    Raises
    ------
    ValueError
        If the value is not a boolean.
    """
    if not isinstance(value, bool):
        raise ValueError(f"{what} is not a boolean: {value!r}")
    return value


def _list(value: Json, what: str) -> list[Json]:
    """Require a JSON array.

    Parameters
    ----------
    value : Json
        The value.
    what : str
        What it is, named in the diagnostic.

    Returns
    -------
    list of Json
        The array.

    Raises
    ------
    ValueError
        If the value is not an array.
    """
    if not isinstance(value, list):
        raise ValueError(f"{what} is not an array: {value!r}")
    return value


def _choose[T: str](value: Json, options: tuple[T, ...], what: str) -> T:
    """Read one of a fixed set of names.

    Parameters
    ----------
    value : Json
        The serialized name.
    options : tuple of str
        The names allowed.
    what : str
        What is being read, named in the diagnostic.

    Returns
    -------
    str
        The name, typed as one of ``options``.

    Raises
    ------
    ValueError
        If the value is not one of ``options``.
    """
    for option in options:
        if value == option:
            return option
    raise ValueError(f"not a {what}: {value!r}")


def _symbol_kind(value: Json) -> SymbolKind:
    """Read a symbol kind.

    Parameters
    ----------
    value : Json
        The serialized kind.

    Returns
    -------
    SymbolKind
        The kind.

    Raises
    ------
    ValueError
        If the value is not a symbol kind.
    """
    return _choose(value, SYMBOL_KINDS, "symbol kind")


def _symbol(value: Json) -> SymbolRef:
    """Read a ``{"node", "name"}`` symbol reference.

    Parameters
    ----------
    value : Json
        The serialized reference.

    Returns
    -------
    SymbolRef
        The reference.
    """
    return SymbolRef(
        node=_str(_field(value, "node", "symbol"), "symbol node"),
        name=_str(_field(value, "name", "symbol"), "symbol name"),
    )


def _canonical(value: Json) -> str:
    """Render a JSON value canonically.

    Parameters
    ----------
    value : Json
        The value.

    Returns
    -------
    str
        Its JSON text with sorted keys.
    """
    return json.dumps(value, sort_keys=True)


def _kind(
    error: panproto.CompositionError | panproto.MorphismError | panproto.ModelError,
) -> str:
    """The variant name of a structured panproto refusal.

    Parameters
    ----------
    error : panproto.CompositionError or panproto.MorphismError or panproto.ModelError
        The refusal.

    Returns
    -------
    str
        Its snake_case variant name.

    Raises
    ------
    ValueError
        If panproto raised the refusal without a variant name, so that it
        cannot be typed.
    """
    if error.kind is None:
        raise ValueError(
            f"panproto raised {type(error).__name__} without a variant: {error}"
        )
    return error.kind


def render_term(term: Json) -> str:
    """Render a serialized GAT term in the theory-DSL term syntax.

    Parameters
    ----------
    term : Json
        A term in panproto's serde shape (``{"Var": ...}``,
        ``{"App": {"op", "args"}}``, ``{"Hole": {"name"}}``,
        ``{"Let": {"name", "bound", "body"}}``, or
        ``{"Case": {"scrutinee", "branches"}}``).

    Returns
    -------
    str
        The term's text, as panproto renders it.

    Raises
    ------
    ValueError
        If the value is not a serialized term.
    """
    tag, payload = _variant(term, "term")
    if tag == "Var":
        return _str(payload, "variable")
    if tag == "App":
        op = _str(_field(payload, "op", "application"), "operation")
        args = _list(_field(payload, "args", "application"), "arguments")
        return f"{op}({', '.join(render_term(arg) for arg in args)})"
    if tag == "Hole":
        name = _field(payload, "name", "hole")
        return "?" if name is None else f"?{_str(name, 'hole name')}"
    if tag == "Let":
        name = _str(_field(payload, "name", "let"), "let binder")
        bound = render_term(_field(payload, "bound", "let"))
        body = render_term(_field(payload, "body", "let"))
        return f"let {name} = {bound} in {body}"
    if tag == "Case":
        scrutinee = render_term(_field(payload, "scrutinee", "case"))
        branches = []
        for branch in _list(_field(payload, "branches", "case"), "branches"):
            constructor = _str(_field(branch, "constructor", "branch"), "constructor")
            binders = [
                _str(b, "binder")
                for b in _list(_field(branch, "binders", "branch"), "binders")
            ]
            body = render_term(_field(branch, "body", "branch"))
            branches.append(f"{constructor}({', '.join(binders)}) => {body}")
        return f"case {scrutinee} of {' | '.join(branches)} end"
    raise ValueError(f"not a term variant: {tag!r}")


# ---------------------------------------------------------------------------
# Morphisms
# ---------------------------------------------------------------------------


def morphism_to_panproto(record: MorphismRecord) -> panproto.TheoryMorphism:
    """Build panproto's morphism from a record.

    Parameters
    ----------
    record : MorphismRecord
        The morphism.

    Returns
    -------
    panproto.TheoryMorphism
        The native morphism.
    """
    return panproto.TheoryMorphism(
        record.name,
        record.domain,
        record.codomain,
        record.sort_map,
        op_map=record.op_renames,
        term_map=record.derived_terms,
    )


def morphism_record(morphism: panproto.TheoryMorphism) -> MorphismRecord:
    """Read panproto's morphism into a record.

    Parameters
    ----------
    morphism : panproto.TheoryMorphism
        The native morphism.

    Returns
    -------
    MorphismRecord
        The record.
    """
    return MorphismRecord(
        name=morphism.name,
        domain=morphism.domain,
        codomain=morphism.codomain,
        sort_map=dict(morphism.sort_map),
        op_renames=dict(morphism.op_map),
        derived_terms=dict(morphism.term_map),
    )


def inclusion_by_names(
    source: panproto.Theory, target_name: str, name: str
) -> MorphismRecord:
    """The morphism sending every sort and operation of ``source`` to itself.

    This is the inclusion of a theory into one that was built to
    contain its signature, such as a local extension built on top of
    it. It states an identity of origin, not a coincidence of names:
    call it only for a target constructed from ``source``.

    Parameters
    ----------
    source : panproto.Theory
        The included theory.
    target_name : str
        The name of the including theory.
    name : str
        The morphism's name.

    Returns
    -------
    MorphismRecord
        The inclusion.
    """
    sorts = {_str(_field(s, "name", "sort"), "sort name") for s in source.sorts}
    ops = {_str(_field(o, "name", "op"), "op name") for o in source.ops}
    return MorphismRecord(
        name=name,
        domain=source.name,
        codomain=target_name,
        sort_map={s: s for s in sorts},
        op_renames={o: o for o in ops},
    )


def witness_record(witness: panproto.EqWitness) -> Witness:
    """Read panproto's equality witness into a record.

    Parameters
    ----------
    witness : panproto.EqWitness
        The native witness.

    Returns
    -------
    Witness
        The record, with its premises read recursively.
    """
    return Witness(
        lhs=witness.lhs,
        rhs=witness.rhs,
        witness_kind=_witness_kind(witness.kind),
        axiom=witness.axiom,
        op=witness.op,
        description=witness.description,
        premises=tuple(witness_record(p) for p in witness.premises),
    )


def _witness_kind(kind: str) -> WitnessKind:
    """Read a witness kind.

    Parameters
    ----------
    kind : str
        The native kind.

    Returns
    -------
    WitnessKind
        The kind.

    Raises
    ------
    ValueError
        If the kind is not a witness kind.
    """
    kinds: tuple[WitnessKind, ...] = (
        "reflexivity",
        "axiom",
        "symmetry",
        "transitivity",
        "congruence",
        "runtime_checked",
    )
    return _choose(kind, kinds, "witness kind")


def _without_equations(theory: panproto.Theory) -> panproto.Theory:
    """The theory with its equations removed and everything else kept.

    Parameters
    ----------
    theory : panproto.Theory
        The theory.

    Returns
    -------
    panproto.Theory
        Its signature, directed equations, and policies.
    """
    spec = theory.to_dict()
    spec["eqs"] = []
    return panproto.create_theory(spec)


def _with_one_equation(theory: panproto.Theory, equation: Json) -> panproto.Theory:
    """The theory with exactly one of its equations kept.

    Parameters
    ----------
    theory : panproto.Theory
        The theory.
    equation : Json
        One of its serialized equations.

    Returns
    -------
    panproto.Theory
        The theory whose only equation is ``equation``.
    """
    spec = theory.to_dict()
    spec["eqs"] = [equation]
    return panproto.create_theory(spec)


def check_view(
    view: MorphismRecord, domain: panproto.Theory, codomain: panproto.Theory
) -> ViewCheck:
    """Check a view and report each domain equation as an obligation.

    The view's signature is checked first: every sort and operation
    mapped, every image of the right sort, every derived term well
    typed, every directed equation preserved. Each domain equation is
    then checked on its own, so that one undecided equation does not
    hide the status of the others. An equation is ``Discharged`` when
    panproto derives its image from the codomain's axioms, ``Derivable``
    when the derivation uses a trusted congruence-closure step,
    ``Assumed`` when the check was inconclusive, and ``Refused`` when the
    image does not hold.

    Parameters
    ----------
    view : MorphismRecord
        The proposed morphism from ``domain`` to ``codomain``.
    domain : panproto.Theory
        The domain theory.
    codomain : panproto.Theory
        The codomain theory.

    Returns
    -------
    ViewCheck
        The view and one obligation per domain equation, in declaration
        order.

    Raises
    ------
    ViewRefused
        If the view's signature is not a theory morphism.
    """
    native = morphism_to_panproto(view)
    try:
        panproto.check_morphism(native, _without_equations(domain), codomain)
    except panproto.MorphismError as error:
        raise ViewRefused(_kind(error), str(error)) from error
    obligations: list[Obligation] = []
    for equation in domain.eqs:
        obligations.append(_obligation(native, domain, codomain, equation))
    return ViewCheck(morphism=view, obligations=tuple(obligations))


def _obligation(
    native: panproto.TheoryMorphism,
    domain: panproto.Theory,
    codomain: panproto.Theory,
    equation: Json,
) -> Obligation:
    """Check one domain equation's image under a view.

    Parameters
    ----------
    native : panproto.TheoryMorphism
        The view, whose signature has been checked.
    domain : panproto.Theory
        The domain theory.
    codomain : panproto.Theory
        The codomain theory.
    equation : Json
        One serialized domain equation.

    Returns
    -------
    Obligation
        Its status.

    Raises
    ------
    ViewRefused
        If the check fails for a reason other than the equation.
    """
    name = _str(_field(equation, "name", "equation"), "equation name")
    lhs = render_term(_field(equation, "lhs", "equation"))
    rhs = render_term(_field(equation, "rhs", "equation"))
    image_lhs = native.apply_to_term(lhs, domain)
    image_rhs = native.apply_to_term(rhs, domain)
    try:
        witnesses = panproto.check_morphism_with_witnesses(
            native, _with_one_equation(domain, equation), codomain
        )
    except panproto.MorphismError as error:
        if _kind(error) == "equation_preservation_unknown":
            return Assumed(
                equation=name,
                lhs=lhs,
                rhs=rhs,
                image_lhs=image_lhs,
                image_rhs=image_rhs,
                reason=str(error),
            )
        if _kind(error) == "equation_not_preserved":
            return Refused(
                equation=name,
                lhs=lhs,
                rhs=rhs,
                image_lhs=image_lhs,
                image_rhs=image_rhs,
                reason=str(error),
            )
        raise ViewRefused(_kind(error), str(error)) from error
    (witness,) = witnesses
    record = witness_record(witness)
    if record.is_certified:
        return Discharged(
            equation=name,
            lhs=lhs,
            rhs=rhs,
            image_lhs=image_lhs,
            image_rhs=image_rhs,
            witness=record,
        )
    return Derivable(
        equation=name,
        lhs=lhs,
        rhs=rhs,
        image_lhs=image_lhs,
        image_rhs=image_rhs,
        witness=record,
    )


def compose_morphisms(
    first: MorphismRecord, second: MorphismRecord, middle: panproto.Theory
) -> MorphismRecord:
    """The composite ``second . first`` of two morphisms.

    Parameters
    ----------
    first : MorphismRecord
        A morphism ``A -> B``.
    second : MorphismRecord
        A morphism ``B -> C``.
    middle : panproto.Theory
        The theory ``B``.

    Returns
    -------
    MorphismRecord
        The composite ``A -> C``.

    Raises
    ------
    ViewRefused
        If the morphisms do not compose.
    """
    try:
        composite = morphism_to_panproto(first).compose(
            morphism_to_panproto(second), middle
        )
    except panproto.MorphismError as error:
        raise ViewRefused(_kind(error), str(error)) from error
    return morphism_record(composite)


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def _subject(value: Json) -> CheckSubject:
    """Read a check subject.

    Parameters
    ----------
    value : Json
        The serialized subject.

    Returns
    -------
    CheckSubject
        The subject.

    Raises
    ------
    ValueError
        If the value is not a check subject.
    """
    tag, payload = _variant(value, "check subject")
    if tag == "diagram":
        return DiagramSubject()
    if tag == "node":
        return NodeSubject(label=_str(payload, "node label"))
    if tag == "edge":
        return EdgeSubject(index=_int(payload, "edge index"))
    if tag == "cocone":
        return CoconeSubject(index=_int(payload, "cocone index"))
    raise ValueError(f"not a check subject: {tag!r}")


def _outcome(value: Json) -> CheckOutcome:
    """Read a check outcome.

    Parameters
    ----------
    value : Json
        The serialized outcome.

    Returns
    -------
    CheckOutcome
        The outcome.

    Raises
    ------
    ValueError
        If the value is not a check outcome.
    """
    tag, payload = _variant(value, "check outcome")
    if tag == "passed":
        return Passed()
    if tag == "passed_by_equation":
        return PassedByEquation(
            equation=_str(_field(payload, "equation", tag), "equation")
        )
    if tag == "failed":
        return Failed(detail=_str(_field(payload, "detail", tag), "detail"))
    if tag == "inapplicable":
        reason, body = _variant(_field(payload, "reason", tag), "inapplicable reason")
        if reason == "open_theory":
            missing = _list(_field(body, "missing_sorts", reason), "missing sorts")
            return Inapplicable(
                reason="open_theory",
                missing_sorts=tuple(_str(s, "sort") for s in missing),
            )
        if reason == "no_equations":
            return Inapplicable(reason="no_equations")
        raise ValueError(f"not an inapplicable reason: {reason!r}")
    if tag == "incomplete":
        reason, body = _variant(_field(payload, "reason", tag), "incomplete reason")
        if reason == "rewrite_budget_exhausted":
            return Incomplete(
                reason="rewrite_budget_exhausted",
                equation=_str(_field(body, "equation", reason), "equation"),
                steps=_int(_field(body, "steps", reason), "steps"),
            )
        if reason == "no_terminating_rewrite_system":
            return Incomplete(reason="no_terminating_rewrite_system")
        raise ValueError(f"not an incomplete reason: {reason!r}")
    raise ValueError(f"not a check outcome: {tag!r}")


def _check_status(value: str) -> CheckStatus:
    """Read a check status.

    Parameters
    ----------
    value : str
        The native status.

    Returns
    -------
    CheckStatus
        The status.

    Raises
    ------
    ValueError
        If the value is not a status.
    """
    statuses: tuple[CheckStatus, ...] = ("passed", "failed", "incomplete")
    return _choose(value, statuses, "check status")


def _mode(value: str) -> CompositionMode:
    """Read a composition mode.

    Parameters
    ----------
    value : str
        The native mode.

    Returns
    -------
    CompositionMode
        The mode.

    Raises
    ------
    ValueError
        If the value is not a mode.
    """
    modes: tuple[CompositionMode, ...] = ("explicit_identity", "amalgamate")
    return _choose(value, modes, "composition mode")


def report_record(report: panproto.CompositionReport) -> CompositionReport:
    """Read panproto's composition report into a record.

    Parameters
    ----------
    report : panproto.CompositionReport
        The native report.

    Returns
    -------
    CompositionReport
        The record.
    """
    checks = tuple(
        CheckRecord(
            check=_str(_field(record, "check", "check record"), "check"),
            subject=_subject(_field(record, "subject", "check record")),
            outcome=_outcome(_field(record, "outcome", "check record")),
        )
        for record in report.checks
    )
    freshened = tuple(
        Freshening(
            symbol_kind=_symbol_kind(_field(entry, "kind", "freshening")),
            members=tuple(
                _symbol(m)
                for m in _list(_field(entry, "members", "freshening"), "members")
            ),
            candidate=_str(_field(entry, "candidate", "freshening"), "candidate"),
            result=_str(_field(entry, "result", "freshening"), "result"),
        )
        for entry in report.freshened
    )
    return CompositionReport(
        mode=_mode(report.mode),
        status=_check_status(report.status),
        name_clash_free=report.name_clash_free,
        checks=checks,
        freshened=freshened,
    )


def provenance_record(provenance: panproto.Provenance) -> Provenance:
    """Read panproto's provenance into a record.

    Parameters
    ----------
    provenance : panproto.Provenance
        The native provenance.

    Returns
    -------
    Provenance
        The record, entries ascending by kind, node, name.
    """
    entries = tuple(
        ProvenanceEntry(
            symbol_kind=kind, source=SymbolRef(node=node, name=name), image=image
        )
        for kind in SYMBOL_KINDS
        for node, name, image in provenance.entries(kind)
    )
    added = tuple(
        AddedEquation(name=name, edge=edge, op=SymbolRef(node=node, name=op))
        for name, (edge, node, op) in sorted(provenance.added_equations.items())
    )
    return Provenance(entries=entries, added_equations=added)


def _names(entries: list[dict[str, Json]]) -> tuple[str, ...]:
    """The ascending names of a theory's serialized declarations.

    Parameters
    ----------
    entries : list of dict
        Serialized sorts, operations, or equations.

    Returns
    -------
    tuple of str
        Their names, ascending.
    """
    return tuple(
        sorted(_str(_field(e, "name", "declaration"), "name") for e in entries)
    )


def composed_record(
    composition: panproto.Composition, labels: Sequence[str]
) -> ComposedTheory:
    """Read panproto's composition into a record.

    Parameters
    ----------
    composition : panproto.Composition
        The native composition.
    labels : sequence of str
        The diagram's node labels, in node order.

    Returns
    -------
    ComposedTheory
        The record.
    """
    theory = composition.theory
    return ComposedTheory(
        name=theory.name,
        theory_json=theory.to_json(),
        inclusions=tuple(
            NodeInclusion(label=label, morphism=morphism_record(inclusion))
            for label, inclusion in zip(labels, composition.inclusions, strict=True)
        ),
        provenance=provenance_record(composition.provenance),
        report=report_record(composition.report),
        sort_names=_names(theory.sorts),
        op_names=_names(theory.ops),
        equation_names=_names(theory.eqs),
    )


def composed_theory(composed: ComposedTheory) -> panproto.Theory:
    """The composed theory of a composition record, as panproto's theory.

    Parameters
    ----------
    composed : ComposedTheory
        The composition.

    Returns
    -------
    panproto.Theory
        Its theory.
    """
    return panproto.Theory.from_dict_json(composed.theory_json)


def _defects(value: Json) -> tuple[SignatureDefect, ...]:
    """Read serialized signature defects.

    Parameters
    ----------
    value : Json
        An array of externally tagged defects.

    Returns
    -------
    tuple of SignatureDefect
        The defects.
    """
    defects: list[SignatureDefect] = []
    for item in _list(value, "defects"):
        tag, payload = _variant(item, "signature defect")
        if not isinstance(payload, dict):
            raise ValueError(f"signature defect {tag!r} has no fields: {payload!r}")
        site_tag, site_payload = _variant(
            _field(payload, "site", tag), "signature site"
        )
        site_parts = [site_tag]
        if isinstance(site_payload, dict):
            site_parts.extend(str(site_payload[k]) for k in sorted(site_payload))
        sort = payload.get("sort")
        rest = {k: v for k, v in payload.items() if k not in ("site", "sort")}
        defects.append(
            SignatureDefect(
                defect=tag,
                site=" ".join(site_parts),
                sort=None if sort is None else _str(sort, "defect sort"),
                payload=_canonical(rest),
            )
        )
    return tuple(defects)


def conflict_record(kind: str, detail: Json) -> CompositionConflict:
    """Read one of panproto's composition refusals into a typed conflict.

    Parameters
    ----------
    kind : str
        The refusal's variant name.
    detail : Json
        The variant's fields.

    Returns
    -------
    CompositionConflict
        The conflict.

    Raises
    ------
    ValueError
        If the variant is not a composition refusal.
    """
    if kind == "duplicate_node_label":
        return DuplicateNodeLabel(label=_str(_field(detail, "label", kind), "label"))
    if kind == "invalid_node_label":
        return InvalidNodeLabel(label=_str(_field(detail, "label", kind), "label"))
    if kind == "unknown_node_label":
        return UnknownNodeLabel(label=_str(_field(detail, "label", kind), "label"))
    if kind == "invalid_node":
        return InvalidNode(
            label=_str(_field(detail, "label", kind), "label"),
            defects=_defects(_field(detail, "defects", kind)),
        )
    if kind == "invalid_leg":
        return InvalidLeg(
            edge=_int(_field(detail, "edge", kind), "edge"),
            detail=_str(_field(detail, "detail", kind), "detail"),
        )
    if kind == "sort_signature_mismatch":
        mismatch, body = _variant(_field(detail, "detail", kind), "sort mismatch")
        return SortSignatureMismatch(
            first=_symbol(_field(detail, "first", kind)),
            second=_symbol(_field(detail, "second", kind)),
            mismatch=mismatch,
            detail=_canonical(body if body is not None else {}),
        )
    if kind == "op_signature_mismatch":
        return OpSignatureMismatch(
            first=_symbol(_field(detail, "first", kind)),
            second=_symbol(_field(detail, "second", kind)),
        )
    if kind == "quotient_not_representable":
        reason, _ = _variant(_field(detail, "reason", kind), "representability reason")
        return QuotientNotRepresentable(
            first=_symbol(_field(detail, "first", kind)),
            second=_symbol(_field(detail, "second", kind)),
            reason=reason,
        )
    if kind == "name_conflict":
        return NameConflict(
            symbol_kind=_symbol_kind(_field(detail, "kind", kind)),
            name=_str(_field(detail, "name", kind), "name"),
            first=_symbol(_field(detail, "first", kind)),
            second=_symbol(_field(detail, "second", kind)),
        )
    if kind == "name_clash":
        classes = _list(_field(detail, "classes", kind), "classes")
        return NameClash(
            symbol_kind=_symbol_kind(_field(detail, "kind", kind)),
            name=_str(_field(detail, "name", kind), "name"),
            classes=tuple(
                tuple(_symbol(m) for m in _list(c, "class")) for c in classes
            ),
        )
    if kind == "ill_typed_transport":
        return IllTypedTransport(
            source=_symbol(_field(detail, "source", kind)),
            detail=_str(_field(detail, "detail", kind), "detail"),
        )
    if kind == "ill_typed_result":
        return IllTypedResult(defects=_defects(_field(detail, "defects", kind)))
    if kind == "not_a_cocone":
        members = _list(_field(detail, "class", kind), "class")
        return NotACocone(members=tuple(_symbol(m) for m in members))
    raise ValueError(f"not a composition refusal: {kind!r}")


def _diagram(
    nodes: Mapping[str, panproto.Theory], edges: Sequence[DiagramEdge]
) -> panproto.TheoryDiagram:
    """Build panproto's diagram.

    Parameters
    ----------
    nodes : mapping of str to panproto.Theory
        The nodes by label, in node order.
    edges : sequence of DiagramEdge
        The edges.

    Returns
    -------
    panproto.TheoryDiagram
        The native diagram.
    """
    return panproto.TheoryDiagram(
        dict(nodes),
        [(e.source, e.target, morphism_to_panproto(e.morphism)) for e in edges],
    )


def _compose(
    diagram: panproto.TheoryDiagram,
    *,
    result_name: str,
    mode: CompositionMode,
    clash: ClashPolicy,
    rewrite_budget: int,
) -> ComposedTheory:
    """Compose a native diagram and read the result.

    Parameters
    ----------
    diagram : panproto.TheoryDiagram
        The diagram.
    result_name : str
        The composed theory's name.
    mode : CompositionMode
        Which symbols to identify.
    clash : ClashPolicy
        What to do when two classes would share a name.
    rewrite_budget : int
        The rewrite steps one equality check may spend.

    Returns
    -------
    ComposedTheory
        The colimit with its cocone, provenance, and report.

    Raises
    ------
    CompositionRefused
        If panproto refuses the diagram.
    """
    try:
        composition = panproto.compose(
            diagram,
            result_name=result_name,
            mode=mode,
            clash=clash,
            rewrite_budget=rewrite_budget,
        )
    except panproto.CompositionError as error:
        raise CompositionRefused(
            conflict_record(_kind(error), error.detail), str(error)
        ) from error
    return composed_record(composition, diagram.labels)


def compose_diagram(
    nodes: Mapping[str, panproto.Theory],
    edges: Sequence[DiagramEdge] = (),
    *,
    result_name: str,
    mode: CompositionMode = "explicit_identity",
    clash: ClashPolicy = "reject",
    rewrite_budget: int = 512,
) -> ComposedTheory:
    """Compute the colimit of a diagram of theories.

    In ``"explicit_identity"`` mode exactly the symbols the edges relate
    are identified; same-name symbols the edges do not relate stay
    distinct and are named by ``clash``. In ``"amalgamate"`` mode
    same-name symbols are identified as well.

    Parameters
    ----------
    nodes : mapping of str to panproto.Theory
        The nodes by label. Labels are non-empty and contain neither
        ``.`` nor ``#``.
    edges : sequence of DiagramEdge
        Theory morphisms between nodes.
    result_name : str
        The composed theory's name.
    mode : CompositionMode
        Which symbols to identify.
    clash : ClashPolicy
        What to do when two classes would share a name.
    rewrite_budget : int
        The rewrite steps one equality check may spend.

    Returns
    -------
    ComposedTheory
        The colimit with its cocone, provenance, and report.

    Raises
    ------
    CompositionRefused
        If panproto refuses the diagram; the conflict names both sources.
    """
    return _compose(
        _diagram(nodes, edges),
        result_name=result_name,
        mode=mode,
        clash=clash,
        rewrite_budget=rewrite_budget,
    )


def compose_span(
    shared: tuple[str, panproto.Theory],
    left: tuple[str, panproto.Theory],
    right: tuple[str, panproto.Theory],
    i1: MorphismRecord,
    i2: MorphismRecord,
    *,
    result_name: str,
    mode: CompositionMode = "explicit_identity",
    clash: ClashPolicy = "reject",
    rewrite_budget: int = 512,
) -> ComposedTheory:
    """Compute the pushout of a span ``left <- shared -> right``.

    Parameters
    ----------
    shared : tuple of str and panproto.Theory
        The apex, labeled.
    left : tuple of str and panproto.Theory
        The left theory, labeled.
    right : tuple of str and panproto.Theory
        The right theory, labeled.
    i1 : MorphismRecord
        The leg ``shared -> left``.
    i2 : MorphismRecord
        The leg ``shared -> right``.
    result_name : str
        The composed theory's name.
    mode : CompositionMode
        Which symbols to identify.
    clash : ClashPolicy
        What to do when two classes would share a name.
    rewrite_budget : int
        The rewrite steps one equality check may spend.

    Returns
    -------
    ComposedTheory
        The pushout.

    Raises
    ------
    CompositionRefused
        If panproto refuses the span.
    """
    return _compose(
        panproto.TheoryDiagram.span(
            shared, left, right, morphism_to_panproto(i1), morphism_to_panproto(i2)
        ),
        result_name=result_name,
        mode=mode,
        clash=clash,
        rewrite_budget=rewrite_budget,
    )


def compose_by_name(
    shared: tuple[str, panproto.Theory],
    left: tuple[str, panproto.Theory],
    right: tuple[str, panproto.Theory],
    *,
    result_name: str,
    mode: CompositionMode = "explicit_identity",
    clash: ClashPolicy = "reject",
    rewrite_budget: int = 512,
) -> ComposedTheory:
    """Compute the pushout of a span whose legs send shared symbols to their namesakes.

    The legs relate exactly the symbols ``shared`` declares; other
    same-name symbols of ``left`` and ``right`` are not related, and in
    ``"explicit_identity"`` mode they clash.

    Parameters
    ----------
    shared : tuple of str and panproto.Theory
        The apex, labeled.
    left : tuple of str and panproto.Theory
        The left theory, labeled.
    right : tuple of str and panproto.Theory
        The right theory, labeled.
    result_name : str
        The composed theory's name.
    mode : CompositionMode
        Which symbols to identify.
    clash : ClashPolicy
        What to do when two classes would share a name.
    rewrite_budget : int
        The rewrite steps one equality check may spend.

    Returns
    -------
    ComposedTheory
        The pushout.

    Raises
    ------
    CompositionRefused
        If panproto refuses the span.
    ViewRefused
        If a symbol of ``shared`` is missing from either side.
    """
    try:
        diagram = panproto.TheoryDiagram.by_name(shared, left, right)
    except panproto.GatError as error:
        raise ViewRefused("missing_mapping", str(error)) from error
    return _compose(
        diagram,
        result_name=result_name,
        mode=mode,
        clash=clash,
        rewrite_budget=rewrite_budget,
    )


def compose_discrete(
    nodes: Mapping[str, panproto.Theory],
    *,
    result_name: str,
    mode: CompositionMode = "explicit_identity",
    clash: ClashPolicy = "reject",
    rewrite_budget: int = 512,
) -> ComposedTheory:
    """Compute the coproduct of theories.

    Parameters
    ----------
    nodes : mapping of str to panproto.Theory
        The theories by label.
    result_name : str
        The composed theory's name.
    mode : CompositionMode
        Which symbols to identify.
    clash : ClashPolicy
        What to do when two classes would share a name.
    rewrite_budget : int
        The rewrite steps one equality check may spend.

    Returns
    -------
    ComposedTheory
        The coproduct.

    Raises
    ------
    CompositionRefused
        If panproto refuses the diagram.
    """
    return _compose(
        panproto.TheoryDiagram.discrete(dict(nodes)),
        result_name=result_name,
        mode=mode,
        clash=clash,
        rewrite_budget=rewrite_budget,
    )


def extend_theory(
    parent: tuple[str, panproto.Theory],
    local: tuple[str, panproto.Theory],
    *,
    result_name: str,
    rewrite_budget: int = 512,
) -> ComposedTheory:
    """Extend a theory by local declarations, keeping the parent's identity of origin.

    ``local`` must be built on the parent's signature: it declares every
    sort and operation of the parent (under the same names) together
    with its own sorts, operations, and equations, and none of the
    parent's equations. The extension is the colimit of the single edge
    ``parent -> local``, so the result carries the parent's equations
    and the local ones, and its provenance records which node each
    symbol and law came from.

    Parameters
    ----------
    parent : tuple of str and panproto.Theory
        The parent theory, labeled.
    local : tuple of str and panproto.Theory
        The local declarations over the parent's signature, labeled.
    result_name : str
        The extended theory's name.
    rewrite_budget : int
        The rewrite steps one equality check may spend.

    Returns
    -------
    ComposedTheory
        The extension.

    Raises
    ------
    CompositionRefused
        If panproto refuses the extension, for instance because a local
        declaration redeclares a parent symbol with another signature.
    """
    parent_label, parent_theory = parent
    local_label, local_theory = local
    inclusion = inclusion_by_names(
        parent_theory, local_theory.name, f"incl_{parent_label}_{local_label}"
    )
    return compose_diagram(
        {parent_label: parent_theory, local_label: local_theory},
        (DiagramEdge(source=parent_label, target=local_label, morphism=inclusion),),
        result_name=result_name,
        mode="explicit_identity",
        clash="reject",
        rewrite_budget=rewrite_budget,
    )


# ---------------------------------------------------------------------------
# Rewriting
# ---------------------------------------------------------------------------


def rewrite_system_report(theory: panproto.Theory) -> RewriteSystemReport:
    """Check local confluence and LPO termination of a theory's directed equations.

    Parameters
    ----------
    theory : panproto.Theory
        The theory.

    Returns
    -------
    RewriteSystemReport
        Every critical pair and every termination violation.
    """
    report = panproto.validate_rewrite_system(theory)
    return RewriteSystemReport(
        critical_pairs=tuple(
            CriticalPair(
                rule_a=p.rule_a,
                rule_b=p.rule_b,
                left=p.left,
                right=p.right,
                joins=p.joins,
            )
            for p in report.critical_pairs
        ),
        termination_violations=tuple(
            RuleViolation(rule=v.rule, reason=v.reason)
            for v in report.termination_violations
        ),
        warnings=tuple(report.warnings),
    )


def normalize(theory: panproto.Theory, term: str, max_steps: int = 512) -> NormalForm:
    """Rewrite a term by a theory's directed equations.

    Parameters
    ----------
    theory : panproto.Theory
        The theory whose directed equations rewrite.
    term : str
        The term, in the theory-DSL term syntax.
    max_steps : int
        The rewrite step budget.

    Returns
    -------
    NormalForm
        The term reached and whether the budget ran out.
    """
    reached, exhausted = panproto.normalize_term(theory, term, max_steps)
    return NormalForm(term=reached, exhausted=exhausted)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def value_record(value: PyValue) -> Value:
    """Read a panproto model value into a record.

    Parameters
    ----------
    value : PyValue
        The value.

    Returns
    -------
    Value
        The record.
    """
    if isinstance(value, bool):
        return BoolValue(value=value)
    if isinstance(value, int):
        return IntValue(value=value)
    if isinstance(value, str):
        return StrValue(value=value)
    if value is None:
        return NullValue()
    if isinstance(value, list):
        return ListValue(items=tuple(value_record(v) for v in value))
    if isinstance(value, dict):
        return MapValue(
            entries=tuple(
                MapEntry(key=k, value=value_record(value[k])) for k in sorted(value)
            )
        )
    return ConstructorValue(
        tag=value.tag, args=tuple(value_record(a) for a in value.args)
    )


def value_native(value: Value) -> PyValue:
    """Write a value record as a panproto model value.

    Parameters
    ----------
    value : Value
        The record.

    Returns
    -------
    PyValue
        The native value.

    Raises
    ------
    TypeError
        If the record is not a value variant.
    """
    if isinstance(value, BoolValue | IntValue | StrValue):
        return value.value
    if isinstance(value, NullValue):
        return None
    if isinstance(value, ListValue):
        return [value_native(v) for v in value.items]
    if isinstance(value, MapValue):
        return {entry.key: value_native(entry.value) for entry in value.entries}
    if isinstance(value, ConstructorValue):
        return panproto.Constructor(value.tag, [value_native(a) for a in value.args])
    raise TypeError(f"not a model value: {value!r}")


def _table_function(table: OperationTable) -> Callable[..., PyValue]:
    """An operation interpretation that looks arguments up in a finite table.

    Parameters
    ----------
    table : OperationTable
        The table.

    Returns
    -------
    Callable
        A callable taking the arguments positionally.
    """
    rows = {entry.args: entry.result for entry in table.entries}

    def interpret(*args: PyValue) -> PyValue:
        """Look the arguments up.

        Parameters
        ----------
        *args : PyValue
            The arguments.

        Returns
        -------
        PyValue
            The table's value.

        Raises
        ------
        KeyError
            If the table has no row for the arguments.
        """
        key = tuple(value_record(a) for a in args)
        if key not in rows:
            raise KeyError(f"operation {table.op!r} has no row for {key!r}")
        return value_native(rows[key])

    return interpret


def model_native(model: FiniteModel) -> panproto.Model:
    """Build panproto's model from a finite model record.

    Parameters
    ----------
    model : FiniteModel
        The model.

    Returns
    -------
    panproto.Model
        The native model, its operations interpreted by table lookup.
    """
    return panproto.Model(
        model.theory,
        {c.sort: [value_native(v) for v in c.elements] for c in model.carriers},
        {t.op: _table_function(t) for t in model.tables},
    )


def _input_sort_head(entry: Json) -> str:
    """The head sort of one serialized operation input.

    Parameters
    ----------
    entry : Json
        An input as panproto serializes it: ``[name, sort, implicit]``.

    Returns
    -------
    str
        The input sort's head, which names its carrier.

    Raises
    ------
    ValueError
        If the entry is not a serialized input.
    """
    if not isinstance(entry, list | tuple) or len(entry) != 3:
        raise ValueError(f"not an operation input: {entry!r}")
    return _str(entry[1], "input sort").split("(", 1)[0].strip()


def model_record(model: panproto.Model, theory: panproto.Theory) -> FiniteModel:
    """Read panproto's model into a finite model record.

    Parameters
    ----------
    model : panproto.Model
        The native model.
    theory : panproto.Theory
        The theory it interprets, which gives each operation's input sorts.

    Returns
    -------
    FiniteModel
        Its carriers and the tables of its operations over the product of
        their input carriers, carriers and tables ascending by name.

    Raises
    ------
    ModelRefused
        If evaluating an operation fails.
    ValueError
        If the model interprets an operation the theory does not declare.
    """
    carriers = model.carriers
    tables: list[OperationTable] = []
    signatures = {
        _str(_field(op, "name", "op"), "op name"): _list(
            _field(op, "inputs", "op"), "inputs"
        )
        for op in theory.ops
    }
    try:
        for op in sorted(model.op_names):
            if op not in signatures:
                raise ValueError(
                    f"model interprets {op!r}, which theory {theory.name!r} lacks"
                )
            domains = [carriers[_input_sort_head(i)] for i in signatures[op]]
            entries = tuple(
                TableEntry(
                    args=tuple(value_record(a) for a in args),
                    result=value_record(model.eval(op, list(args))),
                )
                for args in itertools.product(*domains)
            )
            tables.append(OperationTable(op=op, entries=entries))
    except panproto.ModelError as error:
        raise ModelRefused(_kind(error), str(error)) from error
    return FiniteModel(
        theory=model.theory_name,
        carriers=tuple(
            Carrier(sort=sort, elements=tuple(value_record(v) for v in carriers[sort]))
            for sort in sorted(carriers)
        ),
        tables=tuple(tables),
    )


def verify_model(
    model: FiniteModel, theory: panproto.Theory, max_assignments: int = 1_000_000
) -> ModelVerification:
    """Check every equation of a theory in a finite model.

    Parameters
    ----------
    model : FiniteModel
        The model.
    theory : panproto.Theory
        The theory.
    max_assignments : int
        The largest number of variable assignments to enumerate before
        the check stops as incomplete.

    Returns
    -------
    ModelVerification
        ``"passed"`` only when every equation was checked exhaustively;
        each counterexample found otherwise.
    """
    result = panproto.verify_model(model_native(model), theory, max_assignments)
    return ModelVerification(
        status=_check_status(result.status),
        violations=tuple(
            EquationViolation(
                equation=v.equation,
                assignment=tuple(
                    MapEntry(key=k, value=value_record(v.assignment[k]))
                    for k in sorted(v.assignment)
                ),
                lhs_value=value_record(v.lhs_value),
                rhs_value=value_record(v.rhs_value),
            )
            for v in result.violations
        ),
        incomplete=result.incomplete,
    )


def reduct_model(
    morphism: MorphismRecord, domain: panproto.Theory, model: FiniteModel
) -> FiniteModel:
    """The reduct of a codomain model along a morphism.

    Each domain sort is interpreted by the carrier of its image, each
    domain operation by its image, a derived term evaluated in the
    model.

    Parameters
    ----------
    morphism : MorphismRecord
        A morphism from ``domain`` to the theory ``model`` interprets.
    domain : panproto.Theory
        The domain theory.
    model : FiniteModel
        A model of the codomain.

    Returns
    -------
    FiniteModel
        The reduct, a model of ``domain``.

    Raises
    ------
    ModelRefused
        If a carrier or interpretation the reduct needs is missing.
    """
    try:
        reduct = panproto.reduct_model(
            morphism_to_panproto(morphism), domain, model_native(model)
        )
    except panproto.ModelError as error:
        raise ModelRefused(_kind(error), str(error)) from error
    return model_record(reduct, domain)


def sigma_model(
    morphism: MorphismRecord,
    domain: panproto.Theory,
    codomain: panproto.Theory,
    model: FiniteModel,
    max_elements: int = 10_000,
) -> SigmaExtension:
    """The free extension of a domain model along a morphism.

    The left adjoint of the reduct: the codomain model generated by the
    elements of ``model``, subject to the codomain's equations and to the
    relations ``model``'s operations impose.

    Parameters
    ----------
    morphism : MorphismRecord
        A morphism from ``domain`` to ``codomain``.
    domain : panproto.Theory
        The domain theory.
    codomain : panproto.Theory
        The codomain theory.
    model : FiniteModel
        A model of the domain.
    max_elements : int
        The largest number of elements the construction may build before
        it stops.

    Returns
    -------
    SigmaExtension
        The free extension and its unit.

    Raises
    ------
    ModelRefused
        With reason ``"model_budget_exhausted"`` when the construction does
        not close within ``max_elements``, or
        ``"model_construction_unsupported"`` when a
        theory has dependent sorts or terms the construction cannot
        evaluate.
    """
    try:
        result = panproto.sigma_model(
            morphism_to_panproto(morphism),
            domain,
            codomain,
            model_native(model),
            max_elements,
        )
    except panproto.ModelError as error:
        raise ModelRefused(_kind(error), str(error)) from error
    return SigmaExtension(
        model=model_record(result.model, codomain),
        unit=tuple(
            UnitPair(
                sort=sort, element=value_record(element), image=value_record(image)
            )
            for sort in sorted(result.unit)
            for element, image in result.unit[sort]
        ),
    )


def pi_model(
    morphism: MorphismRecord,
    domain: panproto.Theory,
    codomain: panproto.Theory,
    model: FiniteModel,
    max_elements: int = 10_000,
) -> FiniteModel:
    """The right adjoint of the reduct, applied to a domain model.

    Defined when every operation of both theories is unary, so that
    models are copresheaves and the right adjoint is the right Kan
    extension.

    Parameters
    ----------
    morphism : MorphismRecord
        A morphism from ``domain`` to ``codomain``.
    domain : panproto.Theory
        The domain theory.
    codomain : panproto.Theory
        The codomain theory.
    model : FiniteModel
        A model of the domain.
    max_elements : int
        The largest number of elements the construction may build.

    Returns
    -------
    FiniteModel
        The model of ``codomain``.

    Raises
    ------
    ModelRefused
        With reason ``"model_construction_unsupported"`` naming a
        non-unary operation, or ``"model_budget_exhausted"``.
    """
    try:
        result = panproto.pi_model(
            morphism_to_panproto(morphism),
            domain,
            codomain,
            model_native(model),
            max_elements,
        )
    except panproto.ModelError as error:
        raise ModelRefused(_kind(error), str(error)) from error
    return model_record(result, codomain)


# ---------------------------------------------------------------------------
# Theory change
# ---------------------------------------------------------------------------


def classify_change(old: panproto.Theory, new: panproto.Theory) -> TheoryChangeReport:
    """Classify the change from one version of a theory to the next.

    Parameters
    ----------
    old : panproto.Theory
        The old version.
    new : panproto.Theory
        The new version.

    Returns
    -------
    TheoryChangeReport
        The classification, the two inclusion checks, and every change.
    """
    report = panproto.classify_theory_change(old, new)
    classifications: tuple[ChangeClassification, ...] = (
        "fully-compatible",
        "backward-compatible",
        "breaking",
    )
    return TheoryChangeReport(
        classification=_choose(
            report.classification, classifications, "change classification"
        ),
        clients=_check_status(report.clients),
        models=_check_status(report.models),
        changes=tuple(
            TheoryChange(
                change=_choose(
                    _field(c, "kind", "change"), CHANGE_KINDS, "change kind"
                ),
                name=_str(_field(c, "name", "change"), "change name"),
                breaks_clients=_bool(
                    _field(c, "breaks_clients", "change"), "breaks_clients"
                ),
                breaks_models=_bool(
                    _field(c, "breaks_models", "change"), "breaks_models"
                ),
            )
            for c in report.changes
        ),
        client_error=report.client_error,
        model_error=report.model_error,
    )


__all__ = [
    "Json",
    "PyValue",
    "check_view",
    "classify_change",
    "compose_by_name",
    "compose_diagram",
    "compose_discrete",
    "compose_morphisms",
    "compose_span",
    "composed_record",
    "composed_theory",
    "conflict_record",
    "extend_theory",
    "inclusion_by_names",
    "model_native",
    "model_record",
    "morphism_record",
    "morphism_to_panproto",
    "normalize",
    "pi_model",
    "provenance_record",
    "reduct_model",
    "render_term",
    "report_record",
    "rewrite_system_report",
    "sigma_model",
    "value_native",
    "value_record",
    "verify_model",
    "witness_record",
]
