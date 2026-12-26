"""Models of theories: interpreted by QIEC, or constructed along views.

``model M of T`` interprets each sort of ``T`` by a finite QIEC type and
each operation by a pure computation of the module. The checker lists
each carrier, runs every computation on every tuple of arguments on the
reference machine, and asks panproto to check every law of ``T`` in the
resulting finite model.

``model N = reduct M along v`` is the reduct of a model of the codomain
of ``v`` (Δ along ``v``): each sort and operation of the domain is
interpreted by its image, a derived term evaluated in ``M``. ``model N =
free M along v`` is the free extension of a model of the domain (Σ along
``v``, the left adjoint of Δ). panproto computes both.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import product

import panproto

from quivers.gat import (
    Carrier,
    EquationViolation,
    FiniteModel,
    ModelRefused,
    ModelVerification,
    OperationTable,
    TableEntry,
    Value,
    reduct_model,
    sigma_model,
    verify_model,
)
from quivers.dsl.ast_nodes import ModelDecl
from quivers.dsl.theories.carriers import (
    CarrierError,
    HostValue,
    ResultValue,
    finite_values,
    named_type,
    render_value,
    _result_value,
    value_record,
)
from quivers.dsl.theories.presentation import (
    is_dependent,
    operations_of,
    sort_parameters,
    sorts_of,
)
from quivers.dsl.theories.values import (
    CheckedModel,
    CheckedView,
    SymbolInterpretation,
    TheoryError,
    TheoryValue,
)
from quivers.qiec.program_runtime import computation_runtime
from quivers.qiec.execution import ExecutionFailure, run_named
from quivers.qiec.module import NamedComputation, QiecModule
from quivers.qiec.types import TypeExpr

MODEL_FUEL = 100_000
"""The machine steps one operation of a model may take on one argument tuple."""

MAX_ASSIGNMENTS = 1_000_000
"""The most variable assignments a law is checked at in one model."""

MAX_ELEMENTS = 10_000
"""The most elements a free extension may build."""


def laws_as_equations(theory: panproto.Theory) -> panproto.Theory:
    """A theory whose rules are also stated as equations.

    A model satisfies a rule ``l ~> r`` when it satisfies ``l = r``, so a
    model is checked against this theory.

    Parameters
    ----------
    theory : panproto.Theory
        The theory.

    Returns
    -------
    panproto.Theory
        The theory with every rule added as an equation of the same name.
    """
    spec = theory.to_dict()
    eqs = list(theory.eqs)
    for rule in theory.directed_eqs:
        if isinstance(rule, dict):
            eqs.append({"name": rule["name"], "lhs": rule["lhs"], "rhs": rule["rhs"]})
    spec["eqs"] = eqs
    spec["directed_eqs"] = []
    return panproto.create_theory(spec)


def _computation(module: QiecModule, name: str) -> NamedComputation | None:
    """The computation of a module with a given name.

    Parameters
    ----------
    module : QiecModule
        The checked module.
    name : str
        The name.

    Returns
    -------
    NamedComputation or None
        The computation, or ``None``.
    """
    for computation in module.computations:
        if computation.name == name:
            return computation
    return None


def _key(value: Value) -> str:
    """A key comparing value records structurally.

    Parameters
    ----------
    value : Value
        A value record.

    Returns
    -------
    str
        Its canonical serialization.
    """
    return value.model_dump_json()


def refuse_dependent(where: str, value: TheoryValue, line: int, col: int) -> None:
    """Refuse a model of a theory with dependent sorts or implicit inputs.

    Parameters
    ----------
    where : str
        The model, for the refusal.
    value : TheoryValue
        Its theory.
    line, col : int
        Where the model is declared.

    Raises
    ------
    TheoryError
        If a sort of the theory takes parameters or an operation has an
        implicit input: checking a finite model of such a theory needs
        equations with variable contexts and models whose elements carry
        their sort arguments, which panproto does not provide yet.
    """
    if not is_dependent(value.theory):
        return
    dependent = [s for s, params in sort_parameters(value.theory).items() if params]
    raise TheoryError(
        f"{where}: theory {value.name!r} has dependent sorts "
        f"({', '.join(dependent) or 'implicit inputs'}); a finite model of a "
        "dependent theory needs equations with variable contexts "
        "(panproto/panproto#438) and fibered models (panproto/panproto#439), "
        "which panproto does not provide yet",
        line,
        col,
    )


def interpreted_model(
    decl: ModelDecl, value: TheoryValue, module: QiecModule | None
) -> CheckedModel:
    """Build and check a model given by QIEC types and computations.

    Parameters
    ----------
    decl : ModelDecl
        The declaration, with its interpretations.
    value : TheoryValue
        The theory it interprets.
    module : QiecModule or None
        The checked module whose types and computations interpret it, or
        ``None`` when the module declares none.

    Returns
    -------
    CheckedModel
        The model.

    Raises
    ------
    TheoryError
        If a symbol is interpreted twice, not at all, or by something that
        does not fit its signature; a carrier is not finite; a computation
        is effectful, fails, or returns a value outside its carrier; or a
        law of the theory fails in the model, with the assignment.
    """
    where = f"model {decl.name!r} of {value.name!r}"
    refuse_dependent(where, value, decl.line, decl.col)
    sorts = list(sorts_of(value.theory))
    ops = operations_of(value.theory)
    given: dict[str, tuple[str, int, int]] = {}
    for interpretation in decl.interpretations:
        if interpretation.symbol in given:
            raise TheoryError(
                f"{where} interprets {interpretation.symbol!r} twice",
                interpretation.line,
                interpretation.col,
            )
        if interpretation.symbol not in sorts and interpretation.symbol not in ops:
            raise TheoryError(
                f"{where}: {interpretation.symbol!r} is not a sort or operation of "
                f"{value.name!r}",
                interpretation.line,
                interpretation.col,
            )
        given[interpretation.symbol] = (
            interpretation.value,
            interpretation.line,
            interpretation.col,
        )
    for symbol in (*sorts, *ops):
        if symbol not in given:
            kind = "sort" if symbol in sorts else "operation"
            raise TheoryError(
                f"{where} does not interpret the {kind} {symbol!r}",
                decl.line,
                decl.col,
            )
    if module is None:
        raise TheoryError(
            f"{where}: the module declares no QIEC types or computations to "
            "interpret it by",
            decl.line,
            decl.col,
        )
    carriers: dict[str, tuple[HostValue, ...]] = {}
    carrier_types: dict[str, TypeExpr] = {}
    for sort in sorts:
        type_name, s_line, s_col = given[sort]
        try:
            carrier_types[sort] = named_type(type_name, module)
            carriers[sort] = finite_values(carrier_types[sort], module)
        except CarrierError as error:
            raise TheoryError(
                f"{where}: sort {sort!r} is interpreted by {type_name!r}, which is not "
                f"a finite carrier: {error}",
                s_line,
                s_col,
            ) from error
    model = _tabulated(
        where,
        value,
        carrier_types,
        carriers,
        {op: given[op] for op in ops},
        module,
    )
    check_laws_hold(where, model, value, decl.line, decl.col)
    return CheckedModel(
        name=decl.name,
        theory=value.name,
        model=model,
        interpretations=tuple(
            SymbolInterpretation(symbol=s, value=given[s][0]) for s in (*sorts, *ops)
        ),
        line=decl.line,
        col=decl.col,
    )


def typed_model(
    where: str,
    value: TheoryValue,
    carrier_types: Mapping[str, TypeExpr],
    computations: Mapping[str, str],
    module: QiecModule,
    *,
    line: int = 0,
    col: int = 0,
) -> FiniteModel:
    """Build and check a model whose sorts are given as QIEC types.

    Parameters
    ----------
    where : str
        The model, for refusals.
    value : TheoryValue
        The theory it interprets.
    carrier_types : Mapping[str, TypeExpr]
        Each sort's carrier type.
    computations : Mapping[str, str]
        Each operation's computation in ``module``.
    module : QiecModule
        The checked module the types and computations belong to.
    line, col : int
        Where the model is required.

    Returns
    -------
    FiniteModel
        The model, every law of the theory checked at every assignment.

    Raises
    ------
    TheoryError
        If a sort or an operation is not interpreted, a carrier is not
        finite, a computation does not fit its operation, fails, or returns
        a value outside its carrier, or a law fails, with the assignment.
    """
    refuse_dependent(where, value, line, col)
    sorts = sorts_of(value.theory)
    ops = operations_of(value.theory)
    for kind, symbols, given in (
        ("sort", sorts, carrier_types),
        ("operation", tuple(ops), computations),
    ):
        for symbol in symbols:
            if symbol not in given:
                raise TheoryError(
                    f"{where} does not interpret the {kind} {symbol!r}", line, col
                )
    carriers: dict[str, tuple[HostValue, ...]] = {}
    for sort in sorts:
        try:
            carriers[sort] = finite_values(carrier_types[sort], module)
        except CarrierError as error:
            raise TheoryError(
                f"{where}: sort {sort!r} is not a finite carrier: {error}", line, col
            ) from error
    model = _tabulated(
        where,
        value,
        {sort: carrier_types[sort] for sort in sorts},
        carriers,
        {op: (computations[op], line, col) for op in ops},
        module,
    )
    check_laws_hold(where, model, value, line, col)
    return model


def _tabulated(
    where: str,
    value: TheoryValue,
    carrier_types: Mapping[str, TypeExpr],
    carriers: Mapping[str, tuple[HostValue, ...]],
    computations: Mapping[str, tuple[str, int, int]],
    module: QiecModule,
) -> FiniteModel:
    """Tabulate every operation of a theory on its listed carriers.

    Parameters
    ----------
    where : str
        The model, for refusals.
    value : TheoryValue
        The theory.
    carrier_types : Mapping[str, TypeExpr]
        Each sort's carrier type.
    carriers : Mapping[str, tuple[HostValue, ...]]
        Each sort's values.
    computations : Mapping[str, tuple[str, int, int]]
        Each operation's computation and where its interpretation is
        written.
    module : QiecModule
        The checked module.

    Returns
    -------
    FiniteModel
        The carriers and every operation's table, laws not yet checked.

    Raises
    ------
    TheoryError
        If a computation is missing, does not fit its operation, fails, or
        returns a value outside its carrier.
    """
    sorts = sorts_of(value.theory)
    ops = operations_of(value.theory)
    records = {
        sort: tuple(value_record(v, module) for v in values)
        for sort, values in carriers.items()
    }
    tables: list[OperationTable] = []
    for op, (_, inputs, output) in ops.items():
        computation_name, o_line, o_col = computations[op]
        computation = _computation(module, computation_name)
        if computation is None:
            raise TheoryError(
                f"{where}: operation {op!r} is interpreted by {computation_name!r}, "
                "which is not a computation of the module",
                o_line,
                o_col,
            )
        _check_signature(
            where,
            op,
            computation,
            [carrier_types[s] for s in inputs],
            carrier_types[output],
            o_line,
            o_col,
        )
        allowed = {_key(r) for r in records[output]}
        entries: list[TableEntry] = []
        for arguments in product(*(carriers[s] for s in inputs)):
            result = _run(where, op, module, computation, arguments, o_line, o_col)
            try:
                record = value_record(result, module)
            except CarrierError as error:
                raise TheoryError(
                    f"{where}: operation {op!r} returns {result!r}: {error}",
                    o_line,
                    o_col,
                ) from error
            if _key(record) not in allowed:
                raise TheoryError(
                    f"{where}: operation {op!r} returns {render_value(record)}, which "
                    f"is not in the carrier of {output!r}",
                    o_line,
                    o_col,
                )
            entries.append(
                TableEntry(
                    args=tuple(value_record(a, module) for a in arguments),
                    result=record,
                )
            )
        tables.append(OperationTable(op=op, entries=tuple(entries)))
    return FiniteModel(
        theory=value.theory.name,
        carriers=tuple(Carrier(sort=s, elements=records[s]) for s in sorts),
        tables=tuple(tables),
    )


def _check_signature(
    where: str,
    op: str,
    computation: NamedComputation,
    inputs: Sequence[TypeExpr],
    output: TypeExpr,
    line: int,
    col: int,
) -> None:
    """Require a computation to fit an operation's signature.

    Parameters
    ----------
    where : str
        The model, for refusals.
    op : str
        The operation.
    computation : NamedComputation
        The computation interpreting it.
    inputs : sequence of TypeExpr
        The carrier type of each input sort.
    output : TypeExpr
        The carrier type of the output sort.
    line, col : int
        Where the interpretation is written.

    Raises
    ------
    TheoryError
        If the computation is generic, effectful, or has other parameter or
        result types.
    """
    if computation.telescope:
        raise TheoryError(
            f"{where}: {computation.name!r} is generic; an operation is "
            "interpreted by a computation without static parameters",
            line,
            col,
        )
    effects = computation.type.effects
    if effects.entries or effects.tail is not None:
        raise TheoryError(
            f"{where}: {computation.name!r} performs effects; an operation is "
            "interpreted by a pure computation, `!{}`",
            line,
            col,
        )
    parameter_types = [p.type for p in computation.parameters]
    if parameter_types != list(inputs) or computation.type.result != output:
        raise TheoryError(
            f"{where}: {computation.name!r} does not have the signature of "
            f"operation {op!r}: it takes {len(parameter_types)} arguments where "
            f"{op!r} takes {len(inputs)}, or their types differ from the carriers",
            line,
            col,
        )


def _run(
    where: str,
    op: str,
    module: QiecModule,
    computation: NamedComputation,
    arguments: tuple[HostValue, ...],
    line: int,
    col: int,
) -> ResultValue:
    """Run an operation's computation on one tuple of arguments.

    Parameters
    ----------
    where : str
        The model, for refusals.
    op : str
        The operation.
    module : QiecModule
        The checked module.
    computation : NamedComputation
        The computation.
    arguments : tuple of HostValue
        The arguments.
    line, col : int
        Where the interpretation is written.

    Returns
    -------
    ResultValue
        The result.

    Raises
    ------
    TheoryError
        If the run fails.
    """
    try:
        result = run_named(
            module,
            computation.name,
            arguments,
            runtime=computation_runtime(module, computation.name),
            record_trace=False,
            fuel=MODEL_FUEL,
        )
    except ExecutionFailure as failure:
        raise TheoryError(
            f"{where}: operation {op!r} fails: {failure.diagnostic.message}",
            line,
            col,
        ) from failure
    try:
        return _result_value(result.value)
    except CarrierError as error:
        raise TheoryError(
            f"{where}: operation {op!r} returns {result.value!r}: {error}", line, col
        ) from error


def _counterexample(verdict: ModelVerification) -> EquationViolation:
    """Select a reproducible witness to the first refuted equation.

    Panproto enumerates assignments in the iteration order of a hash
    table of variables. That order can differ on wasm32. The GAT adapter
    already orders the bindings by name, so compare their QVR spellings.

    Parameters
    ----------
    verdict : ModelVerification
        A verdict with at least one violation.

    Returns
    -------
    EquationViolation
        The first equation's least assignment in that order.
    """
    first = verdict.violations[0].equation
    return min(
        (v for v in verdict.violations if v.equation == first),
        key=lambda v: tuple((e.key, render_value(e.value)) for e in v.assignment),
    )


def check_laws_hold(
    where: str, model: FiniteModel, value: TheoryValue, line: int, col: int
) -> ModelVerification:
    """Require every law of a theory to hold in a finite model.

    Parameters
    ----------
    where : str
        The model, for refusals.
    model : FiniteModel
        The model.
    value : TheoryValue
        Its theory.
    line, col : int
        Where the model is declared.

    Returns
    -------
    ModelVerification
        panproto's verdict, ``"passed"``.

    Raises
    ------
    TheoryError
        If a law fails, with the assignment and the values of both sides,
        or the check is not exhaustive within `MAX_ASSIGNMENTS`.
    """
    verdict = verify_model(model, laws_as_equations(value.theory), MAX_ASSIGNMENTS)
    if verdict.violations:
        violation = _counterexample(verdict)
        member = value.member("eq", violation.equation) or value.member(
            "rule", violation.equation
        )
        local = member.local if member is not None else violation.equation
        origin = (
            f" of {member.origin!r}" if member and member.origin != value.name else ""
        )
        assignment = ", ".join(
            f"{entry.key} = {render_value(entry.value)}"
            for entry in violation.assignment
        )
        raise TheoryError(
            f"{where} violates the law {local!r}{origin} at {assignment}: the left "
            f"side is {render_value(violation.lhs_value)} and the right side is "
            f"{render_value(violation.rhs_value)}",
            line,
            col,
        )
    if verdict.status != "passed":
        raise TheoryError(
            f"{where}: its laws could not be checked exhaustively "
            f"({verdict.incomplete}); use smaller carriers",
            line,
            col,
        )
    return verdict


def constructed_model(
    decl: ModelDecl,
    source: CheckedModel,
    view: CheckedView,
    registry: Mapping[str, TheoryValue],
) -> CheckedModel:
    """The reduct or free extension of a model along a view.

    Parameters
    ----------
    decl : ModelDecl
        The declaration, ``reduct`` or ``free``.
    source : CheckedModel
        The model it starts from.
    view : CheckedView
        The view.
    registry : mapping of str to TheoryValue
        Every theory by origin.

    Returns
    -------
    CheckedModel
        A model of the view's domain (reduct) or codomain (free extension),
        checked against its theory.

    Raises
    ------
    TheoryError
        If the source is not a model of the theory the construction starts
        from, or panproto refuses the construction.
    """
    domain = registry[view.domain]
    codomain = registry[view.codomain]
    where = f"model {decl.name!r}"
    refuse_dependent(where, domain, decl.line, decl.col)
    refuse_dependent(where, codomain, decl.line, decl.col)
    if decl.construction == "reduct":
        if source.theory != codomain.name:
            raise TheoryError(
                f"{where}: the reduct along {view.name!r} starts from a model of "
                f"{codomain.name!r}, and {source.name!r} is a model of {source.theory!r}",
                decl.line,
                decl.col,
            )
        try:
            model = reduct_model(view.morphism, domain.theory, source.model)
        except ModelRefused as error:
            raise TheoryError(
                f"{where}: panproto refuses the reduct: {error.message}",
                decl.line,
                decl.col,
            ) from error
        model = model.with_(theory=domain.theory.name)
        check_laws_hold(where, model, domain, decl.line, decl.col)
        return CheckedModel(
            name=decl.name,
            theory=domain.name,
            model=model,
            construction="reduct",
            source=source.name,
            view=view.name,
            line=decl.line,
            col=decl.col,
        )
    if source.theory != domain.name:
        raise TheoryError(
            f"{where}: the free extension along {view.name!r} starts from a model of "
            f"{domain.name!r}, and {source.name!r} is a model of {source.theory!r}",
            decl.line,
            decl.col,
        )
    try:
        extension = sigma_model(
            view.morphism, domain.theory, codomain.theory, source.model, MAX_ELEMENTS
        )
    except ModelRefused as error:
        raise TheoryError(
            f"{where}: panproto refuses the free extension: {error.message}",
            decl.line,
            decl.col,
        ) from error
    model = extension.model.with_(theory=codomain.theory.name)
    check_laws_hold(where, model, codomain, decl.line, decl.col)
    return CheckedModel(
        name=decl.name,
        theory=codomain.name,
        model=model,
        construction="free",
        source=source.name,
        view=view.name,
        unit=extension.unit,
        line=decl.line,
        col=decl.col,
    )


__all__ = [
    "refuse_dependent",
    "MAX_ASSIGNMENTS",
    "MAX_ELEMENTS",
    "MODEL_FUEL",
    "check_laws_hold",
    "constructed_model",
    "interpreted_model",
    "laws_as_equations",
    "typed_model",
]
