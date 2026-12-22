"""Interpretations that read a deduction's finite certificates rule by rule.

A deduction whose proofs are not lexical spans has no indexed proof family;
its proofs are the finite certificates of its witness surface,
``D.Certificate``. An ``interpret`` declaration over such a deduction is a
fold over that family. Each certificate constructor is one slot of the
interpretation: ``rule r`` for every presentation rule from the source rule
``r``, ``axiom fact`` for a fact leaf, and, for a deduction with a lexicon,
``axiom lexical`` for a lexical leaf.

The fold visits each node of a certificate once. At a rule node it folds
the premise certificates in their declared order and calls the rule's
operation on their values followed by the rule's conclusion item; at a fact
leaf the operation receives the item and its zero-based position among the
facts, and at a lexical leaf the item, the token position, and the lexicon
entry. An operation takes a prefix of those arguments, at their types, and
returns the carrier: an operation that needs only the premise values omits
the conclusion. The fold reads a certificate without checking it;
``D.Certificate.check`` decides whether a certificate proves its item.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quivers.dsl.ast_nodes import QiecInterpretationDecl
from quivers.qiec._deduction_witness import CERTIFICATE
from quivers.qiec.checking import ComputationSignature
from quivers.qiec.declarations import ConstructorDecl
from quivers.qiec.effects import EffectRow
from quivers.qiec.identifiers import ComputationId, StaticScopeId
from quivers.qiec.names import MEMBER_SEPARATOR, member_name
from quivers.qiec.terms import (
    Bind,
    Call,
    Case,
    CaseBranch,
    CaseMotive,
    Computation,
    Local,
    Value,
    Var,
)
from quivers.qiec.types import TypeApplication, TypeExpr, render_static

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator
    from quivers.qiec.module import NamedComputation

CODE = "qiec-interpretation"
"""The diagnostic code of a certificate interpretation."""

PREMISE = "premise"
"""The field name prefix of a certificate rule node's premise certificates."""

ITEM = "item"
"""The field name of a certificate node's proved item."""


def _slot(local: str) -> tuple[str, str]:
    """The interpretation slot a certificate constructor fills.

    Parameters
    ----------
    local : str
        The constructor's member path below the certificate family:
        ``fact``, ``lexical``, or ``rule`` followed by the rule's name
        segments.

    Returns
    -------
    tuple[str, str]
        The clause kind and the name a clause writes: ``("axiom", "fact")``,
        ``("axiom", "lexical")``, or ``("rule", r)`` for the source rule
        ``r`` of a rule or of a schema instance.
    """
    head, *rest = local.split(MEMBER_SEPARATOR)
    if head == "rule":
        return "rule", rest[0]
    return "axiom", head


def _offered(
    constructor: ConstructorDecl, kind: str, carrier: TypeExpr
) -> tuple[tuple[TypeExpr, ...], tuple[int, ...], tuple[int, ...]]:
    """What a certificate constructor offers its operation.

    Parameters
    ----------
    constructor : ConstructorDecl
        A constructor of the certificate family.
    kind : str
        ``"rule"`` for a rule node, ``"axiom"`` for a leaf.
    carrier : TypeExpr
        The interpretation's carrier.

    Returns
    -------
    tuple
        The offered argument types in order, the positions of the premise
        fields, and the positions of the fields offered after the premise
        values: the conclusion item of a rule node, every field of a leaf.
    """
    premises = tuple(
        index
        for index, field in enumerate(constructor.fields)
        if field.name.startswith(PREMISE)
    )
    values = (
        tuple(
            index
            for index, field in enumerate(constructor.fields)
            if field.name == ITEM
        )
        if kind == "rule"
        else tuple(range(len(constructor.fields)))
    )
    return (
        (
            *(carrier for _ in premises),
            *(constructor.fields[index].type for index in values),
        ),
        premises,
        values,
    )


def lower_certificate_interpretation(
    elaborator: _Elaborator, declaration: QiecInterpretationDecl
) -> NamedComputation:
    """Lower an interpretation of a deduction's certificates to a checked fold.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder, with the deduction's certificate family and the
        operations' signatures declared.
    declaration : QiecInterpretationDecl
        The interpretation.

    Returns
    -------
    NamedComputation
        The fold, ``name(proof : D.Certificate) : carrier``, whose signature
        the registry holds.

    Raises
    ------
    QiecDiagnosticError
        If the declaration has options, a clause names no slot of the
        certificates or names one twice, a slot has no clause, an operation
        is unknown, binds static arguments, takes other than a prefix of
        its slot's arguments, or returns other than the carrier, or the
        carrier mentions an index, or the deduction has structural laws.
    """
    deduction = declaration.deduction
    if declaration.options:
        elaborator._fail(
            declaration.options[0],
            f"an interpretation of the certificates of {deduction!r} takes no "
            "options; they configure the folds of lexical span proofs",
            code=CODE,
        )
    presented = elaborator._deductions[deduction].presentation_cell[0]
    if presented is not None and presented.presentation.quotient is not None:
        elaborator._fail(
            declaration,
            f"{deduction!r} has structural laws, and a certificate converts each "
            "premise through them, so an interpretation would have to respect "
            "every law; interpret the certificates of its rules without laws",
            code=CODE,
        )
    family = elaborator.families[member_name(deduction, CERTIFICATE)]
    certificate = TypeApplication(constructor=family.type_constructor, arguments=())
    carrier = elaborator._lower_type(declaration.carrier, ())
    prefix = member_name(deduction, CERTIFICATE) + MEMBER_SEPARATOR
    constructors = tuple(
        elaborator.registry.constructors[identity] for identity in family.constructors
    )
    slots: dict[tuple[str, str], list[ConstructorDecl]] = {}
    for constructor in constructors:
        slots.setdefault(_slot(constructor.name.removeprefix(prefix)), []).append(
            constructor
        )

    chosen: dict[tuple[str, str], ComputationSignature] = {}
    for clause in declaration.clauses:
        slot = clause.constructor_kind, clause.constructor
        if slot not in slots:
            elaborator._fail(
                clause,
                f"unknown {slot[0]} {slot[1]!r} in the certificates of {deduction!r}",
                code=CODE,
            )
        if slot in chosen:
            elaborator._fail(
                clause,
                f"duplicate interpretation for {slot[0]} {slot[1]!r}",
                code=CODE,
            )
        operation = elaborator.computation_signatures.get(clause.operation)
        if operation is None:
            elaborator._fail(
                clause,
                f"unknown interpretation operation {clause.operation!r}",
                code=CODE,
            )
        if operation.telescope:
            elaborator._fail(
                clause,
                f"operation {clause.operation!r} binds static arguments, and a "
                "certificate's nodes carry none to pass",
                code=CODE,
            )
        for constructor in slots[slot]:
            offered, _, _ = _offered(constructor, slot[0], carrier)
            taken = operation.parameters
            if taken != offered[: len(taken)] or len(taken) > len(offered):
                elaborator._fail(
                    clause,
                    f"operation {clause.operation!r} takes "
                    f"({', '.join(map(render_static, taken))}), and {slot[0]} "
                    f"{slot[1]!r} offers a prefix of "
                    f"({', '.join(map(render_static, offered))})",
                    code=CODE,
                )
        if operation.result != carrier:
            elaborator._fail(
                clause,
                f"operation {clause.operation!r} returns "
                f"{render_static(operation.result)}, and the interpretation's "
                f"carrier is {render_static(carrier)}",
                code=CODE,
            )
        chosen[slot] = operation
    missing = tuple(
        f"{kind} {name!r}" for kind, name in slots if (kind, name) not in chosen
    )
    if missing:
        elaborator._fail(
            declaration,
            f"missing interpretation for {', '.join(missing)}",
            code=CODE,
        )

    effects = EffectRow(entries=())
    for operation in chosen.values():
        effects = effects.union(operation.effects)
    module = elaborator.source.module_name
    signature = ComputationSignature(
        id=ComputationId.derive(module, "computation", declaration.name),
        name=declaration.name,
        telescope=(),
        parameters=(certificate,),
        result=carrier,
        effects=effects,
    )
    # The fold calls itself, so the registry holds its signature before its
    # body is checked; the caller publishes its name.
    elaborator.registry.register_computation(signature)
    path: tuple[str | int, ...] = ("certificate_interpretations", declaration.name)

    def call(
        callee: ComputationSignature, arguments: tuple[Value, ...], *where: str | int
    ) -> Call:
        """Call the fold or an operation at one site of the fold's body.

        Parameters
        ----------
        callee : ComputationSignature
            The computation called.
        arguments : tuple[Value, ...]
            Its arguments.
        *where : str | int
            The site's path below the fold.

        Returns
        -------
        Call
            The call.
        """
        return Call(
            callee=callee.id,
            name=callee.name,
            static_arguments=(),
            arguments=arguments,
            result_type=callee.result,
            effects=callee.effects,
            origin=elaborator._origin(declaration, (*path, *where), "call"),
        )

    def branch(position: int, constructor: ConstructorDecl) -> CaseBranch:
        """Fold one constructor's premises and apply its operation.

        Parameters
        ----------
        position : int
            The constructor's position in the family.
        constructor : ConstructorDecl
            The constructor.

        Returns
        -------
        CaseBranch
            The branch.
        """
        slot = _slot(constructor.name.removeprefix(prefix))
        operation = chosen[slot]
        fields = tuple(
            Local(name=f"field{index}", type=field.type)
            for index, field in enumerate(constructor.fields)
        )
        _, premises, values = _offered(constructor, slot[0], carrier)
        folded = tuple(
            Local(name=f"value{index}", type=carrier) for index in range(len(premises))
        )
        offered = (
            *(Var(local=local) for local in folded),
            *(Var(local=fields[index]) for index in values),
        )
        body: Computation = call(
            operation, offered[: len(operation.parameters)], position, "operation"
        )
        for local, index in reversed(tuple(zip(folded, premises, strict=True))):
            body = Bind(
                binder=local,
                first=call(signature, (Var(local=fields[index]),), position, index),
                then=body,
            )
        return CaseBranch(
            constructor=constructor.id,
            static_arguments=(),
            fields=fields,
            body=body,
            scope=StaticScopeId.derive(
                module, path, "branch", position, constructor.id
            ),
        )

    proof = Local(name="proof", type=certificate)
    body = Case(
        scrutinee=Var(local=proof),
        motive=CaseMotive(indices=(), result_type=carrier),
        branches=tuple(
            branch(position, constructor)
            for position, constructor in enumerate(constructors)
        ),
    )
    return elaborator._checked_computation(signature, (proof,), body, declaration, path)
