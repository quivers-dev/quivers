"""Interpretations that read a deduction's finite certificates rule by rule.

A deduction whose proofs are not lexical spans has no indexed proof family;
its proofs are the finite certificates of its witness surface,
``D.Certificate``. An ``interpret`` declaration over such a deduction is a
fold over that family, the algebra of the presentation's polynomial functor
at a constant carrier. Its slots are:

* ``rule r`` for every presentation rule from the source rule ``r``: the
  operation takes the premise values in the rule's order, or the rule's
  bindings in telescope order followed by the premise values;
* ``axiom fact``: the operation takes a prefix of the fact's item and its
  zero-based position among the facts;
* ``axiom lexical``, for a deduction with a lexicon: the operation takes a
  prefix of the item, the token position, and the lexicon entry;
* ``rule l`` for a structural law ``l`` of the deduction: the operation
  takes the value of the item a step converts, or that value followed by
  the step's direction, substitution, and position, and returns the value
  of the converted item. A rule node records two kinds of conversion: from
  its conclusion to the item it proves, and from each premise's item to
  the instance the rule matched; the fold applies both.

Every structural law has a clause. A value can depend on how a step
rearranges an item even when no operation takes an item: a fold that pairs
its premises' values in order describes the order of the substructures the
rule matched, and exchange reverses it. Whether a value is invariant under
a law is not decidable from the operations' types, so the interpretation
states each law's action, and a clause whose operation returns its value
unchanged states that the law leaves values alone. The fold visits each
node of a certificate once, and it reads a certificate without checking
it; ``D.Certificate.check`` decides whether a certificate proves its item.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.dsl.ast_nodes import QiecInterpretationClause, QiecInterpretationDecl
from quivers.qiec._deduction_witness import (
    CERTIFICATE,
    CONCLUSION,
    CONVERSION_END,
    CONVERSION_STEP,
    FACT,
    LEXICAL,
)
from quivers.qiec.checking import ComputationSignature
from quivers.qiec.declarations import ConstructorDecl
from quivers.qiec.effects import EffectRow
from quivers.qiec.identifiers import ComputationId, StaticScopeId
from quivers.qiec.names import MEMBER_SEPARATOR, member_name, declaration_of
from quivers.qiec.structural_laws import StructuralLaw
from quivers.qiec.terms import (
    Bind,
    Call,
    Case,
    CaseBranch,
    CaseMotive,
    Computation,
    If,
    LiteralValue,
    Local,
    Return,
    Value,
    Var,
)
from quivers.qiec.types import (
    STRING,
    TypeApplication,
    TypeExpr,
)
from quivers.qiec.phrases import Mention, joined, mention_static, mention_type, phrase

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator
    from quivers.qiec.module import NamedComputation

CODE = "qiec-interpretation"
"""The diagnostic code of a certificate interpretation."""

PREMISE = "premise"
"""The field name prefix of a certificate rule node's premise certificates."""

BINDING = "binding"
"""The field name prefix of a certificate rule node's bindings."""

CONVERSION = "conversion"
"""The field name prefix of a certificate rule node's premise conversions."""

CONVERT = "convert"
"""The member, below the interpretation, of the fold over a conversion."""

type _Source = tuple[str, int]
"""Where an operand comes from: ``("value", k)``, the value of premise ``k``
(or, in a law clause, the converted value), or ``("field", i)``, field ``i``
of the node."""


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


LEAVES: frozenset[tuple[str, str]] = frozenset(
    _slot(leaf.removeprefix(CERTIFICATE + MEMBER_SEPARATOR)) for leaf in (FACT, LEXICAL)
)
"""The clause slots of a certificate's leaves, ``axiom fact`` and ``axiom lexical``."""


def certificate_leaves(
    declaration: QiecInterpretationDecl,
) -> tuple[QiecInterpretationClause, ...]:
    """The clauses of an interpretation that name a certificate's leaves.

    A deduction with a lexicon whose one judgment is the span has two proof
    families: its span proofs, whose lexical leaf is ``axiom span``, and its
    finite certificates, whose leaves are ``axiom fact`` and ``axiom
    lexical``. An interpretation is an algebra of one of them, and the
    leaves its clauses name say which.

    Parameters
    ----------
    declaration : QiecInterpretationDecl
        The interpretation.

    Returns
    -------
    tuple[QiecInterpretationClause, ...]
        Its clauses for ``axiom fact`` and ``axiom lexical``, in order.
    """
    return tuple(
        clause
        for clause in declaration.clauses
        if (clause.constructor_kind, clause.constructor) in LEAVES
    )


def _forms(constructor: ConstructorDecl, kind: str) -> tuple[tuple[_Source, ...], ...]:
    """The operand lists a certificate constructor offers its operation.

    Parameters
    ----------
    constructor : ConstructorDecl
        A constructor of the certificate family.
    kind : str
        ``"rule"`` for a rule node, ``"axiom"`` for a leaf.

    Returns
    -------
    tuple[tuple[_Source, ...], ...]
        Each admitted operand list: for a rule node the premise values, then
        the bindings followed by the premise values; for a leaf each prefix
        of its fields, the item and the fact's position, or the item, the
        token position and the entry.
    """
    fields = constructor.fields
    if kind == "rule":
        values = tuple(
            ("value", k)
            for k, field in enumerate(f for f in fields if f.name.startswith(PREMISE))
        )
        bindings = tuple(
            ("field", index)
            for index, field in enumerate(fields)
            if field.name.startswith(BINDING)
        )
        return (values, (*bindings, *values))
    every = tuple(("field", index) for index in range(len(fields)))
    return tuple(every[:length] for length in range(len(every) + 1))


def _law_forms() -> tuple[tuple[_Source, ...], ...]:
    """The operand lists a structural step offers its law's operation.

    Returns
    -------
    tuple[tuple[_Source, ...], ...]
        The converted value alone, and the value followed by the step's
        direction, substitution and position (fields 1 to 3 of a
        ``StructuralConversion.next`` node).
    """
    value: _Source = ("value", 0)
    return ((value,), (value, ("field", 1), ("field", 2), ("field", 3)))


def _types(
    form: tuple[_Source, ...], fields: tuple[TypeExpr, ...], carrier: TypeExpr
) -> tuple[TypeExpr, ...]:
    """The types of an operand list.

    Parameters
    ----------
    form : tuple[_Source, ...]
        The operand list.
    fields : tuple[TypeExpr, ...]
        The node's field types.
    carrier : TypeExpr
        The interpretation's carrier, the type of every value.

    Returns
    -------
    tuple[TypeExpr, ...]
        The operand types in order.
    """
    return tuple(
        carrier if source == "value" else fields[index] for source, index in form
    )


def _parameter_pieces(types: tuple[TypeExpr, ...]) -> tuple[str | Mention, ...]:
    """A parameter list as the pieces of a diagnostic phrase.

    Parameters
    ----------
    types : tuple[TypeExpr, ...]
        The parameter types.

    Returns
    -------
    tuple[str | Mention, ...]
        The pieces of ``(A, B)``.
    """
    return ("(", *joined([mention_type(item) for item in types], ", "), ")")


class CertificateSlots(ValueModel):
    """The slots an interpretation of a deduction's certificates fills.

    Parameters
    ----------
    deduction : str
        How a diagnostic names the deduction.
    nodes : tuple[ConstructorDecl, ...]
        The certificate family's constructors, leaves first: each fills the
        slot `_slot` reads from its name below ``prefix``.
    prefix : str
        The certificate family's name with the member separator.
    laws : tuple[StructuralLaw, ...]
        The structural laws, each filling the slot of its local name.
    step : ConstructorDecl or None
        The node of a structural step, whose fields a law's clause may
        read; None when there are no laws.
    extensible : bool
        Whether the deduction is a module parameter, known by its bound: a
        deduction it stands for may have more rules and laws, and a
        lexicon, so a clause may name a slot that is not listed.
    """

    deduction: str
    nodes: tuple[ConstructorDecl, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    prefix: str
    laws: tuple[StructuralLaw, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    step: ConstructorDecl | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    extensible: bool = False

    def slot(self, constructor: ConstructorDecl) -> tuple[str, str]:
        """The slot a certificate constructor fills.

        Parameters
        ----------
        constructor : ConstructorDecl
            One of `nodes`.

        Returns
        -------
        tuple[str, str]
            The clause kind and the name a clause writes.
        """
        return _slot(constructor.name.removeprefix(self.prefix))


class ChosenClauses(ValueModel):
    """The operations an interpretation's clauses give their slots.

    Parameters
    ----------
    chosen : dict[tuple[str, str], tuple[ComputationSignature, int]]
        For each slot, its operation and the position, among the operand
        lists the slot offers, of the one the operation takes.
    effects : EffectRow
        The union of the operations' effects, those of clauses outside an
        extensible deduction's listed slots included.
    """

    chosen: dict[tuple[str, str], tuple[ComputationSignature, int]] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    effects: EffectRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)


def _offered_position(
    elaborator: _Elaborator,
    clause: QiecInterpretationClause,
    operation: ComputationSignature,
    offered: tuple[tuple[TypeExpr, ...], ...],
) -> int:
    """Choose the operand list an operation takes.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder, for diagnostics.
    clause : QiecInterpretationClause
        The clause.
    operation : ComputationSignature
        Its operation.
    offered : tuple[tuple[TypeExpr, ...], ...]
        The types of each admitted operand list.

    Returns
    -------
    int
        The position of the list the operation's parameters equal.

    Raises
    ------
    QiecDiagnosticError
        If they equal none of them.
    """
    for position, types in enumerate(offered):
        if operation.parameters == types:
            return position
    offers: list[str | Mention] = []
    for types in dict.fromkeys(offered):
        offers.extend((" or ",) if offers else ())
        offers.extend(_parameter_pieces(types))
    elaborator._fail(
        clause,
        phrase(
            f"operation {clause.operation!r} takes ",
            *_parameter_pieces(operation.parameters),
            f", and {clause.constructor_kind} {clause.constructor!r} offers ",
            *offers,
        ),
        code=CODE,
    )


def check_clauses(
    elaborator: _Elaborator,
    declaration: QiecInterpretationDecl,
    carrier: TypeExpr,
    slots: CertificateSlots,
) -> ChosenClauses:
    """Check an interpretation's clauses against a deduction's certificates.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder, with the operations' signatures declared.
    declaration : QiecInterpretationDecl
        The interpretation.
    carrier : TypeExpr
        Its carrier.
    slots : CertificateSlots
        The slots its clauses fill.

    Returns
    -------
    ChosenClauses
        The operation of each slot.

    Raises
    ------
    QiecDiagnosticError
        If the declaration has options; a clause names no slot, where the
        deduction is known, or no leaf of a certificate, or names a slot
        twice; an operation is unknown, binds static arguments, takes none
        of its slot's operand lists, or returns other than the carrier; a
        slot has no clause.
    """
    if declaration.options:
        elaborator._fail(
            declaration.options[0],
            f"an interpretation of the certificates of {slots.deduction!r} takes no "
            "options; they configure the folds of lexical span proofs",
            code=CODE,
        )
    nodes: dict[tuple[str, str], list[ConstructorDecl]] = {}
    for constructor in slots.nodes:
        nodes.setdefault(slots.slot(constructor), []).append(constructor)
    laws: dict[tuple[str, str], str] = {}
    for law in slots.laws:
        laws.setdefault(("rule", law.local), law.name)
    chosen: dict[tuple[str, str], tuple[ComputationSignature, int]] = {}
    used: set[tuple[str, str]] = set()
    effects = EffectRow(entries=())
    for clause in declaration.clauses:
        slot = clause.constructor_kind, clause.constructor
        listed = slot in nodes or slot in laws
        if not listed and slots.extensible:
            if slot[0] == "axiom" and slot not in LEAVES:
                elaborator._fail(
                    clause,
                    f"unknown axiom {slot[1]!r}: a certificate's leaves are "
                    "'fact' and, with a lexicon, 'lexical'",
                    code=CODE,
                )
        elif not listed:
            elaborator._fail(
                clause,
                f"unknown {slot[0]} {slot[1]!r} in the certificates of "
                f"{slots.deduction!r}",
                code=CODE,
            )
        if slot in used:
            elaborator._fail(
                clause,
                f"duplicate interpretation for {slot[0]} {slot[1]!r}",
                code=CODE,
            )
        used.add(slot)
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
        if operation.result != carrier:
            elaborator._fail(
                clause,
                phrase(
                    f"operation {clause.operation!r} returns ",
                    mention_static(operation.result),
                    ", and the interpretation's carrier is ",
                    mention_static(carrier),
                ),
                code=CODE,
            )
        effects = effects.union(operation.effects)
        if slot in laws:
            assert slots.step is not None
            fields = tuple(field.type for field in slots.step.fields)
            chosen[slot] = (
                operation,
                _offered_position(
                    elaborator,
                    clause,
                    operation,
                    tuple(_types(form, fields, carrier) for form in _law_forms()),
                ),
            )
        elif slot in nodes:
            forms: set[int] = set()
            for constructor in nodes[slot]:
                fields = tuple(field.type for field in constructor.fields)
                forms.add(
                    _offered_position(
                        elaborator,
                        clause,
                        operation,
                        tuple(
                            _types(form, fields, carrier)
                            for form in _forms(constructor, slot[0])
                        ),
                    )
                )
            # Two schema instances can offer one type list at two positions
            # only if both lists are the same; the first is taken.
            chosen[slot] = operation, min(forms)
    missing = tuple(
        f"{kind} {name!r}" for kind, name in nodes if (kind, name) not in chosen
    )
    if missing:
        elaborator._fail(
            declaration,
            f"missing interpretation for {', '.join(missing)}",
            code=CODE,
        )
    unread = tuple(slot for slot in laws if slot not in chosen)
    if unread:
        elaborator._fail(
            declaration,
            f"missing interpretation for the structural law "
            f"{laws[unread[0]]!r}: a certificate's steps by it rearrange "
            "the items its values were computed for, so they need a clause "
            f"`rule {unread[0][1]} = ...`, which may return the value unchanged",
            code=CODE,
        )
    return ChosenClauses(chosen=chosen, effects=effects)


def check_bound_interpretation(
    elaborator: _Elaborator,
    declaration: QiecInterpretationDecl,
    slots: CertificateSlots,
    certificate: TypeExpr,
) -> tuple[NamedComputation, ...]:
    """Check an interpretation over a deduction parameter, once, at its bound.

    Every rule and structural law of the bound, and the fact leaf, needs a
    clause whose operation takes what it offers, with the parameter's items
    abstract. A clause for a rule or law only an extension of the bound has
    is checked for its operation and result alone; the interpretation at
    each argument checks what it takes.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder, with the operations' signatures declared.
    declaration : QiecInterpretationDecl
        The interpretation.
    slots : CertificateSlots
        The bound's slots.
    certificate : TypeExpr
        The parameter's certificate family.

    Returns
    -------
    tuple[NamedComputation, ...]
        The fold ``name(proof : K.Certificate) : carrier``, stated and not
        defined, for generic code to call. The registry holds its signature.

    Raises
    ------
    QiecDiagnosticError
        As `check_clauses`.
    """
    carrier = elaborator._lower_type(declaration.carrier, ())
    clauses = check_clauses(elaborator, declaration, carrier, slots)
    signature = ComputationSignature(
        id=ComputationId.owned(
            elaborator.source.module_name,
            declaration.name,
            "computation",
            declaration.name,
        ),
        name=declaration.name,
        telescope=(),
        parameters=(certificate,),
        result=carrier,
        effects=clauses.effects,
    )
    elaborator.registry.register_computation(signature)
    path: tuple[str | int, ...] = ("bound_interpretations", declaration.name)
    proof = Local(name="proof", type=certificate)
    return (
        elaborator._checked_computation(
            signature,
            (proof,),
            Call(
                callee=signature.id,
                name=signature.name,
                static_arguments=(),
                arguments=(Var(local=proof),),
                result_type=carrier,
                effects=clauses.effects,
                origin=elaborator._origin(declaration, path, "call"),
            ),
            declaration,
            path,
        ),
    )


def lower_certificate_interpretation(
    elaborator: _Elaborator, declaration: QiecInterpretationDecl
) -> tuple[NamedComputation, ...]:
    """Lower an interpretation of a deduction's certificates to checked folds.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder, with the deduction's certificate family and the
        operations' signatures declared.
    declaration : QiecInterpretationDecl
        The interpretation.

    Returns
    -------
    tuple[NamedComputation, ...]
        The fold, ``name(proof : D.Certificate) : carrier``, and, when a
        structural law has a clause, the fold over a premise's conversion,
        ``name.convert(value : carrier, steps : D.StructuralConversion)``.
        The registry holds their signatures.

    Raises
    ------
    QiecDiagnosticError
        If the declaration has options; a clause names no slot or names one
        twice; an operation is
        unknown, binds static arguments, takes none of its slot's operand
        lists, or returns other than the carrier; a slot of a rule or a leaf
        or a structural law has no clause.
    """
    deduction = declaration.deduction
    system = elaborator._deductions[deduction]
    presented = system.presentation_cell[0]
    assert presented is not None
    presentation = presented.presentation
    family = elaborator.families[member_name(deduction, CERTIFICATE)]
    certificate = TypeApplication(constructor=family.type_constructor, arguments=())
    carrier = elaborator._lower_type(declaration.carrier, ())
    prefix = member_name(deduction, CERTIFICATE) + MEMBER_SEPARATOR
    constructors = tuple(
        elaborator.registry.constructors[identity] for identity in family.constructors
    )
    laws: dict[str, list[StructuralLaw]] = {}
    if presentation.quotient is not None:
        for law in presentation.laws.laws:
            laws.setdefault(law.local, []).append(law)
    conversion = (
        elaborator.families.get(member_name(deduction, "StructuralConversion"))
        if laws
        else None
    )

    selected = check_clauses(
        elaborator,
        declaration,
        carrier,
        CertificateSlots(
            deduction=deduction,
            nodes=constructors,
            prefix=prefix,
            laws=tuple(law for named in laws.values() for law in named),
            step=None
            if conversion is None
            else elaborator.constructors[
                member_name(deduction, *CONVERSION_STEP.split(MEMBER_SEPARATOR))
            ],
        ),
    )
    chosen, effects = selected.chosen, selected.effects
    module = elaborator.source.module_name
    signature = ComputationSignature(
        id=ComputationId.owned(
            module, declaration.name, "computation", declaration.name
        ),
        name=declaration.name,
        telescope=(),
        parameters=(certificate,),
        result=carrier,
        effects=effects,
    )
    # The folds call themselves, so the registry holds their signatures
    # before their bodies are checked; the caller publishes their names.
    elaborator.registry.register_computation(signature)
    converts = conversion is not None and any(("rule", name) in chosen for name in laws)
    convert: ComputationSignature | None = None
    if converts:
        assert conversion is not None
        name = member_name(declaration.name, CONVERT)
        convert = ComputationSignature(
            id=ComputationId.owned(module, name, "computation", name),
            name=name,
            telescope=(),
            parameters=(
                carrier,
                TypeApplication(constructor=conversion.type_constructor, arguments=()),
            ),
            result=carrier,
            effects=effects,
        )
        elaborator.registry.register_computation(convert)
    path: tuple[str | int, ...] = ("certificate_interpretations", declaration.name)

    def call(
        callee: ComputationSignature, arguments: tuple[Value, ...], *where: str | int
    ) -> Call:
        """Call a fold or an operation at one site of a fold's body.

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

    def operands(
        form: tuple[_Source, ...], values: tuple[Local, ...], fields: tuple[Local, ...]
    ) -> tuple[Value, ...]:
        """The operands of an operand list at a node.

        Parameters
        ----------
        form : tuple[_Source, ...]
            The operand list.
        values : tuple[Local, ...]
            The node's values.
        fields : tuple[Local, ...]
            The node's fields.

        Returns
        -------
        tuple[Value, ...]
            The operands.
        """
        return tuple(
            Var(local=values[index] if source == "value" else fields[index])
            for source, index in form
        )

    def branch(
        position: int,
        constructor: ConstructorDecl,
        body: Callable[[tuple[Local, ...]], Computation],
        *where: str | int,
    ) -> CaseBranch:
        """One branch of a fold's case.

        Parameters
        ----------
        position : int
            The constructor's position in its family.
        constructor : ConstructorDecl
            The constructor.
        body : Callable[[tuple[Local, ...]], Computation]
            The branch body over the locals bound to the fields.
        *where : str | int
            The case's path below the fold.

        Returns
        -------
        CaseBranch
            The branch.
        """
        fields = tuple(
            Local(name=f"field{index}", type=field.type)
            for index, field in enumerate(constructor.fields)
        )
        return CaseBranch(
            constructor=constructor.id,
            static_arguments=(),
            fields=fields,
            body=body(fields),
            scope=StaticScopeId.owned(
                module,
                declaration_of((*path, *where)),
                (*path, *where),
                "branch",
                position,
                constructor.id,
            ),
        )

    def node(position: int, constructor: ConstructorDecl) -> CaseBranch:
        """Fold one certificate node's premises and apply its operation.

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
        operation, form = chosen[_slot(constructor.name.removeprefix(prefix))]
        premises = tuple(
            index
            for index, field in enumerate(constructor.fields)
            if field.name.startswith(PREMISE)
        )
        conversions = tuple(
            index
            for index, field in enumerate(constructor.fields)
            if field.name.startswith(CONVERSION)
        )
        kind = _slot(constructor.name.removeprefix(prefix))[0]
        normal = tuple(
            index
            for index, field in enumerate(constructor.fields)
            if field.name == CONCLUSION
        )

        def body(fields: tuple[Local, ...]) -> Computation:
            values = tuple(
                Local(name=f"value{k}", type=carrier) for k in range(len(premises))
            )
            result: Computation = call(
                operation,
                operands(_forms(constructor, kind)[form], values, fields),
                position,
                "operation",
            )
            if convert is not None and kind == "rule":
                concluded = Local(name="concluded", type=carrier)
                result = Bind(
                    binder=concluded,
                    first=result,
                    then=call(
                        convert,
                        (Var(local=concluded), Var(local=fields[normal[0]])),
                        position,
                        CONCLUSION,
                    ),
                )
            for k in reversed(range(len(premises))):
                folded: Computation = call(
                    signature, (Var(local=fields[premises[k]]),), position, k
                )
                if convert is not None:
                    raw = Local(name=f"raw{k}", type=carrier)
                    folded = Bind(
                        binder=raw,
                        first=folded,
                        then=call(
                            convert,
                            (Var(local=raw), Var(local=fields[conversions[k]])),
                            position,
                            k,
                            CONVERT,
                        ),
                    )
                result = Bind(binder=values[k], first=folded, then=result)
            return result

        return branch(position, constructor, body)

    proof = Local(name="proof", type=certificate)
    folds = [
        elaborator._checked_computation(
            signature,
            (proof,),
            Case(
                scrutinee=Var(local=proof),
                motive=CaseMotive(indices=(), result_type=carrier),
                branches=tuple(
                    node(position, constructor)
                    for position, constructor in enumerate(constructors)
                ),
            ),
            declaration,
            path,
        )
    ]
    if convert is not None:
        assert conversion is not None
        end = elaborator.constructors[
            member_name(deduction, *CONVERSION_END.split(MEMBER_SEPARATOR))
        ]
        step = elaborator.constructors[
            member_name(deduction, *CONVERSION_STEP.split(MEMBER_SEPARATOR))
        ]
        value = Local(name="value", type=carrier)
        steps = Local(name="steps", type=convert.parameters[1])

        def stepped(fields: tuple[Local, ...]) -> Computation:
            converted = Local(name="converted", type=carrier)
            applied: Computation = Return(value=Var(local=value))
            for name, laws_named in laws.items():
                if ("rule", name) not in chosen:
                    continue
                operation, form = chosen["rule", name]
                apply = call(
                    operation,
                    operands(_law_forms()[form], (value,), fields),
                    CONVERT,
                    name,
                )
                for law in laws_named:
                    applied = If(
                        condition=elaborator._primitive(
                            "eq_string",
                            (
                                Var(local=fields[0]),
                                LiteralValue(value=law.name, type=STRING),
                            ),
                            declaration,
                            (*path, CONVERT, "laws", law.name),
                        ),
                        then=apply,
                        otherwise=applied,
                    )
            return Bind(
                binder=converted,
                first=applied,
                then=call(
                    convert,
                    (Var(local=converted), Var(local=fields[-1])),
                    CONVERT,
                    "tail",
                ),
            )

        folds.append(
            elaborator._checked_computation(
                convert,
                (value, steps),
                Case(
                    scrutinee=Var(local=steps),
                    motive=CaseMotive(indices=(), result_type=carrier),
                    branches=(
                        branch(
                            0,
                            end,
                            lambda _: Return(value=Var(local=value)),
                            CONVERT,
                        ),
                        branch(1, step, stepped, CONVERT),
                    ),
                ),
                declaration,
                (*path, CONVERT),
            )
        )
    return tuple(folds)
