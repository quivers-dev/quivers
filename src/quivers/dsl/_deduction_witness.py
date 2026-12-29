"""Generate typed finite proof queries for Boolean deductions that request them.

A deduction ``D`` provides its finite witness surface, the families
``D.Certificate``, ``D.CertificatePath``, ``D.SearchOrder``,
``D.StructuralPosition``, ``D.StructuralSubstitution`` and ``D.WitnessResult`` with the constructors and
computations below them, only when the program names one of those members.
Every member lies below one of these family names, so no
atom or constructor of ``D``, whose name is a single segment, can coincide
with a generated name, and a deduction whose surface no one names elaborates
to the checked core it has without the surface.

A Boolean deduction can also declare its weighted fact list when a module
uses that list without issuing a certificate query.
"""

from __future__ import annotations

from collections.abc import Callable, Container, Iterable
from typing import TYPE_CHECKING, NoReturn

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.core.algebras import BOOLEAN
from quivers.dsl._deduction_chart import declare_chart
from quivers.dsl.deduction_interface import admits_witnesses, fact_list_names
from quivers.dsl._deduction_outcomes import _register_query_handler
from quivers.qiec._deduction_witness import (
    CERTIFICATE,
    QUERY_MEMBERS,
    WITNESS_FAMILIES,
    WITNESS_MODES,
    budget_refusal,
    weighted_items_family,
    witness_layout,
    witness_refusal,
)
from quivers.qiec._models import QiecModel
from quivers.qiec.checking import ComputationSignature, KernelError
from quivers.qiec.effects import (
    ArgumentDef,
    EffectRef,
    EffectRow,
    HandlerDef,
    OperationDef,
)
from quivers.qiec.foreign import DeductionWitness, LexicalField
from quivers.qiec.identifiers import EffectId, OperationId
from quivers.qiec.kinds import NAT, IndexBinder
from quivers.qiec.module import NamedEffectInstance
from quivers.qiec.names import MEMBER_SEPARATOR, member_name
from quivers.qiec.terms import Handle, Local, Var
from quivers.qiec.types import IndexVariable, TypeExpr

if TYPE_CHECKING:
    from quivers.dsl.deduction_elaboration import _Context, _System
    from quivers.dsl.qiec_lowering import _Elaborator
    from quivers.qiec.module import NamedComputation


WITNESS_CODE = "qiec-program"
"""The diagnostic code of a finite witness surface that cannot be provided."""


class Query(QiecModel):
    """One generated finite witness operation and the handler answering it.

    Parameters
    ----------
    operation : OperationDef
        The operation of the query's private effect.
    instance : NamedEffectInstance
        The lexical instance the generated computation requests.
    handler : HandlerDef
        The foreign handler that answers the request.
    """

    operation: OperationDef = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    instance: NamedEffectInstance = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler: HandlerDef = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def demanded_witness_members(elaborator: _Elaborator, system: _System) -> list[str]:
    """List the names of the deduction's witness surface that the program uses.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder, whose demanded members include every dotted name
        the program writes and every member requested from outside it.
    system : _System
        The deduction.

    Returns
    -------
    list[str]
        The demanded names, sorted, that are one of the witness families or
        lie below one of them; an interpretation of the deduction's
        certificates demands the certificate family. A family whose name is
        also a vocabulary symbol of the deduction is a value where the
        program writes the name alone, so it is demanded by a type that
        names it, a member below it, or a request from outside.
    """
    roots = {
        member_name(system.decl.name, family): family for family in WITNESS_FAMILIES
    }
    interpreted = (
        (member_name(system.decl.name, CERTIFICATE),)
        if system.decl.name in elaborator._certificate_interpretations
        else ()
    )

    def demands(name: str) -> bool:
        """Whether a demanded name is the witness surface's or below it."""
        if any(name.startswith(root + MEMBER_SEPARATOR) for root in roots):
            return True
        family = roots.get(name)
        if family is None:
            return False
        return (
            family not in system.symbols
            or name in elaborator.demanded_types
            or name in elaborator.source.members
        )

    return sorted(
        {
            *interpreted,
            *(name for name in elaborator.demanded_members if demands(name)),
        }
    )


def first_reference(elaborator: _Elaborator, names: Iterable[str]) -> dx.Model | None:
    """Find the first source node that writes one of the given names.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder holding the source syntax.
    names : Iterable[str]
        The names to look for.

    Returns
    -------
    didactic.api.Model or None
        The innermost located syntax node holding one of the names as a
        string field, or None when only a request from outside the source
        names them.
    """
    wanted = frozenset(names)
    pending: list[tuple[dx.Model | tuple[dx.Model, ...], dx.Model | None]] = [
        (elaborator.source.syntax, None)
    ]
    while pending:
        value, located = pending.pop()
        if isinstance(value, tuple):
            pending.extend(
                (item, located)
                for item in reversed(value)
                if isinstance(item, dx.Model | tuple)
            )
            continue
        if getattr(value, "line", 0):
            located = value
        for field in reversed(tuple(type(value).__field_specs__)):
            child = getattr(value, field)
            if isinstance(child, str) and child in wanted and located is not None:
                return located
            if isinstance(child, dx.Model | tuple):
                pending.append((child, located))
    return None


def _occupied_names(elaborator: _Elaborator) -> set[str]:
    """The source names a generated family or member cannot replace.

    Parameters
    ----------
    elaborator : _Elaborator
        The declarations already registered in the module.

    Returns
    -------
    set[str]
        Names already occupied by a declaration.
    """
    return {
        *elaborator.families,
        *elaborator.constructors,
        *elaborator.effects,
        *elaborator.instances,
        *elaborator.handlers,
        *elaborator.computation_signatures,
    }


def _declare_requested_facts(elaborator: _Elaborator, system: _System) -> None:
    """Declare the fact list of a Boolean deduction used without a query.

    Parameters
    ----------
    elaborator : _Elaborator
        The module requesting the generated members.
    system : _System
        The deduction whose item type labels each entry.

    Raises
    ------
    QiecDiagnosticError
        If a generated member would replace a declaration of the same name,
        located at the first use of the fact list.
    """
    family = system.name("WeightedItems")
    if system.semiring.algebra != BOOLEAN.subject or family in elaborator.families:
        return
    members = fact_list_names(system.decl.name)
    requested = tuple(
        name
        for name in members
        if name in elaborator.demanded_members and name not in elaborator.constructors
    )
    if not requested:
        return
    taken = sorted(set(members) & _occupied_names(elaborator))
    if taken:
        node = first_reference(elaborator, requested)
        elaborator._fail(
            system.decl if node is None else node,
            f"deduction {system.decl.name!r} cannot provide its weighted fact list: "
            f"its generated declaration {taken[0]!r} would replace a declaration of the same name",
            code=WITNESS_CODE,
        )
    declare_chart(elaborator, system, facts_only=True)


def witness_queries(
    elaborator: _Elaborator,
    system: _System,
    lexicon: tuple[tuple[str, tuple[LexicalField, ...]], ...],
) -> tuple[Query, ...]:
    """Declare the finite witness surface of a deduction whose program uses it.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder and declaration registry.
    system : _System
        The deduction, with its checked rule presentation.
    lexicon : tuple[tuple[str, tuple[LexicalField, ...]], ...]
        Each lexicon entry's token and ground span fields, in entry order.

    Returns
    -------
    tuple[Query, ...]
        The search, certificate replay, and rule-step queries in that order,
        or no queries when the program names no member of the surface.

    Raises
    ------
    QiecDiagnosticError
        If the program names a member of the surface and the deduction
        cannot provide it: the deduction is not Boolean, its terms embed
        numerals or binder levels, its rules are not ordinary unit rules, or
        a generated declaration would replace a declaration of the same name.
    """
    demanded = demanded_witness_members(elaborator, system)
    if not demanded:
        _declare_requested_facts(elaborator, system)
        return ()

    def refuse(reason: str, code: str = WITNESS_CODE) -> NoReturn:
        """Report the demanded surface and why the deduction cannot provide it.

        Parameters
        ----------
        reason : str
            What about the deduction rules the surface out.
        code : str
            The diagnostic code: the witnesses' own, or the one the kernel
            refused the deduction under.

        Raises
        ------
        QiecDiagnosticError
            Always, located at the first source reference to the surface.
        """
        node = first_reference(elaborator, demanded)
        if node is None:
            node = elaborator._certificate_interpretations.get(system.decl.name)
        elaborator._fail(
            system.decl if node is None else node,
            f"deduction {system.decl.name!r} cannot provide "
            f"{', '.join(map(repr, demanded))}: {reason}",
            code=code,
        )

    presented = system.presentation_cell[0]
    if presented is None:
        refuse("finite witnesses require a checked rule presentation")
    if not admits_witnesses(system.semiring):
        refuse(
            "finite witnesses require the Boolean semiring, but the deduction "
            f"is weighted in {system.semiring.algebra!r}"
        )
    numeral = next(
        (name for name, form in presented.forms.items() if form.kind == "numeral"),
        None,
    )
    if numeral is not None:
        refuse(
            f"the rules embed the numeral or binder level {numeral!r} in a term, "
            "which the checked rules hold as a symbol and the item family as an Int"
        )
    refusal = witness_refusal(presented.presentation)
    if refusal is not None:
        refuse(f"finite witnesses require ordinary unit rules, but {refusal}")
    module = elaborator.source.module_name
    adapter = DeductionWitness(
        mode="witness",
        presentation=presented.presentation,
        lexicon=lexicon,
        depth=system.depth_cell[0],
        item_type=system.item,
        item_constructors=system.term_labels,
        data_types=system.data_label_types,
        budgets=presented.budgets,
    )
    budgets = budget_refusal(adapter)
    if budgets is not None:
        refuse(budgets)
    try:
        layout = witness_layout(
            adapter,
            module,
            elaborator.registry.constructors,
            elaborator.registry.families,
        )
    except KernelError as error:
        refuse(str(error), error.code)
    facts = weighted_items_family(module, system.decl.name)
    existing = elaborator.families.get(facts.name)
    new_facts = existing is None
    if existing is not None and existing != facts:
        refuse(f"{facts.name!r} is declared with other constructors")
    # Each generated declaration takes a name in its own namespace: a family
    # beside the families, a constructor or computation beside the values,
    # and so on, so an atom named as a family (`Certificate`) is no clash.
    values = {*elaborator.constructors, *elaborator.computation_signatures}
    generated: list[tuple[str, Container[str]]] = [
        *((family.name, elaborator.families) for family in layout.families),
        *((declaration.name, values) for declaration in layout.constructors.values()),
        *(
            (
                member_name(
                    system.decl.name, CERTIFICATE, f"{QUERY_MEMBERS[mode]}{suffix}"
                ),
                namespace,
            )
            for mode in WITNESS_MODES
            for suffix, namespace in (
                ("", values),
                ("_effect", elaborator.effects),
                ("_instance", elaborator.instances),
                ("_handler", elaborator.handlers),
            )
        ),
    ]
    if new_facts:
        generated.extend(
            (
                (facts.name, elaborator.families),
                (system.name("weighted_nil"), values),
                (system.name("weighted_cons"), values),
            )
        )
    taken = sorted(name for name, namespace in generated if name in namespace)
    if taken:
        refuse(
            f"its generated declaration {taken[0]!r} would replace a declaration "
            "of the same name"
        )
    if new_facts:
        declare_chart(elaborator, system, facts_only=True)
    for family in layout.families:
        elaborator.families[family.name] = family
        elaborator.registry.register_family(family)
    for declaration in layout.constructors.values():
        elaborator.constructors[declaration.name] = declaration
        elaborator.registry.register_constructor(declaration)
    result: list[Query] = []
    for mode in WITNESS_MODES:
        semantics = adapter if mode == adapter.mode else adapter.with_(mode=mode)
        member = QUERY_MEMBERS[mode]
        effect_name = member_name(system.decl.name, CERTIFICATE, f"{member}_effect")
        effect_id = EffectId.owned(module, effect_name, "effect", effect_name)
        scope = (
            (IndexBinder(name="n", sort=NAT),)
            if mode == "check_step" or lexicon
            else ()
        )
        arguments = (
            ("goal", "rule", "premises")
            if mode == "check_step"
            else (
                *(("tokens",) if lexicon else ()),
                "facts",
                "goal",
                *(
                    ("certificate",)
                    if mode == "check_certificate"
                    else ("item_limit", "work_limit")
                ),
                *(f"uses_{name}" for name in adapter.budget_names),
                *(("order",) if mode == "witness" else ()),
            )
        )
        operation = OperationDef(
            id=OperationId.derive(effect_id, "operation", member),
            name=member,
            telescope=scope,
            arguments=tuple(
                ArgumentDef(name=name, type=type_)
                for name, type_ in zip(
                    arguments,
                    layout.signature(semantics, IndexVariable(name="n", sort=NAT)),
                    strict=True,
                )
            ),
            result_type=layout.verdict,
        )
        instance, handler = _register_query_handler(
            elaborator,
            system.decl,
            EffectRef(id=effect_id, name=effect_name),
            operation,
            member_name(system.decl.name, CERTIFICATE, f"{member}_instance"),
            member_name(system.decl.name, CERTIFICATE, f"{member}_handler"),
            semantics,
        )
        result.append(Query(operation=operation, instance=instance, handler=handler))
    return tuple(result)


def witness_signatures(
    system: _System,
    queries: tuple[Query, ...],
    declare: Callable[
        [str, tuple[IndexBinder, ...], tuple[TypeExpr, ...], TypeExpr, EffectRow],
        ComputationSignature,
    ],
) -> tuple[tuple[Query, ComputationSignature], ...]:
    """Register the generated computations for ordinary QVR calls.

    Parameters
    ----------
    system : _System
        The deduction whose certificate family names the computations.
    queries : tuple[Query, ...]
        The declared witness queries, possibly none.
    declare : Callable
        Registers a computation signature from its name, index telescope,
        parameter types, result type and effect row.

    Returns
    -------
    tuple[tuple[Query, ComputationSignature], ...]
        Each query paired with the signature of its pure computation
        ``D.Certificate.<operation>``.
    """
    return tuple(
        (
            query,
            declare(
                member_name(system.decl.name, CERTIFICATE, query.operation.name),
                tuple(
                    binder
                    for binder in query.operation.telescope
                    if isinstance(binder, IndexBinder)
                ),
                tuple(argument.type for argument in query.operation.arguments),
                query.operation.result_type,
                EffectRow(),
            ),
        )
        for query in queries
    )


def elaborate_witness(
    context: _Context,
    query: Query,
    signature: ComputationSignature,
) -> NamedComputation:
    """Build the checked handler installation behind a generated computation.

    Parameters
    ----------
    context : _Context
        The deduction's term builders, including its extent variable.
    query : Query
        The operation, instance and handler to install.
    signature : ComputationSignature
        The registered signature of the computation.

    Returns
    -------
    NamedComputation
        The computation that installs the handler around a single request
        forwarding its parameters.
    """
    operation = query.operation
    parameters = tuple(
        Local(name=arg.name, type=arg.type) for arg in operation.arguments
    )
    body = Handle(
        instance=query.instance.entry.instance,
        handler=query.handler.id,
        static_arguments=(),
        computation=context.request(
            query.instance,
            operation.name,
            (context.extent,) if operation.telescope else (),
            tuple(Var(local=parameter) for parameter in parameters),
            operation.result_type,
            operation.name,
        ),
    )
    return context.computation(signature, parameters, body)
