"""The fold over a deduction's weighted fact list, ``D.WeightedItems.fold``.

A deduction's fact list ``D.WeightedItems`` has the constructors
``weighted_nil`` and ``weighted_cons(Item, W, WeightedItems)``. Its fold is
the catamorphism a declared family of that shape deriving ``Fold`` has,

    D.WeightedItems.fold[R](algebra0 : Unit -> R,
                            algebra1 : D.Item * D.W * R -> R,
                            xs : D.WeightedItems) : R

so a program reads a closure as it reads a declared list. Its signature is
the interface's statement of it (`quivers.dsl.deduction_interface.FACT_FOLD`)
read at the deduction: each named type is the deduction's own family or
the kernel type of that name, and ``R`` the computation's type binder. It
is declared when the program names it, beside the fact list it folds.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from quivers.dsl._deduction_witness import first_reference
from quivers.dsl.deduction_interface import (
    FACT_FOLD,
    WEIGHT_SORT,
    WEIGHTED_ITEMS,
    MemberFunctionType,
    MemberProductType,
    MemberType,
    MemberTypeVariable,
    NamedMemberType,
    fact_fold_name,
    interface_member,
)
from quivers.qiec.checking import ComputationSignature
from quivers.qiec.effects import EMPTY_ROW
from quivers.qiec.identifiers import ComputationId, SourceOrigin, StaticScopeId
from quivers.qiec.kinds import TypeBinder
from quivers.qiec.terms import (
    Apply,
    Bind,
    Call,
    Case,
    CaseBranch,
    CaseMotive,
    Computation,
    LiteralValue,
    Local,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    INT,
    STRING,
    UNIT,
    FunctionType,
    TypeApplication,
    TypeExpr,
    TypeVariable,
    product_type,
)
from quivers.qiec.names import declaration_of

if TYPE_CHECKING:
    from quivers.dsl.deduction_elaboration import _Context, _System
    from quivers.dsl.qiec_lowering import _Elaborator
    from quivers.qiec.module import NamedComputation


FOLD_CODE = "qiec-program"
"""The diagnostic code of a fold a deduction cannot provide."""


def _kernel_type(
    elaborator: _Elaborator, system: _System, type_: MemberType
) -> TypeExpr:
    """A member type read at a deduction, as a kernel type.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder, whose families include the deduction's.
    system : _System
        The deduction.
    type_ : MemberType
        The interface's type.

    Returns
    -------
    TypeExpr
        ``Item`` as the deduction's item type, ``W`` as its carrier, a
        family of the interface as the deduction's family, a kernel type
        as itself, and a type variable as the declaration binder of its
        name.

    Raises
    ------
    TypeError
        If the type is no member type.
    """
    kernel = {"Int": INT, "String": STRING, "Unit": UNIT}
    match type_:
        case NamedMemberType(name="Item"):
            return system.item
        case NamedMemberType(name=name) if name == WEIGHT_SORT:
            return system.carrier
        case NamedMemberType(name=name) if name in kernel:
            return kernel[name]
        case NamedMemberType(name=name):
            family = elaborator.families[system.name(name)]
            return TypeApplication(constructor=family.type_constructor, arguments=())
        case MemberTypeVariable(name=name):
            return TypeVariable(name=name)
        case MemberProductType(components=components):
            return product_type(
                *(_kernel_type(elaborator, system, item) for item in components)
            )
        case MemberFunctionType(parameter=parameter, result=result):
            return FunctionType(
                parameter=_kernel_type(elaborator, system, parameter),
                result=_kernel_type(elaborator, system, result),
                effects=EMPTY_ROW,
            )
    raise TypeError(f"unknown member type {type_!r}")


def declare_fact_fold(
    elaborator: _Elaborator, system: _System
) -> ComputationSignature | None:
    """Register the fold's signature when the program names it.

    Parameters
    ----------
    elaborator : _Elaborator
        The module builder and declaration registry.
    system : _System
        The deduction, whose fact list the elaboration has declared when
        the program names the fold and the deduction provides the list.

    Returns
    -------
    ComputationSignature | None
        The registered signature, or ``None`` when the program does not
        name the fold.

    Raises
    ------
    QiecDiagnosticError
        If the program names the fold of a deduction that provides no
        weighted fact list, or the fold's name is taken by a declaration of
        the module; located at the first use of the fold.
    """
    name = fact_fold_name(system.decl.name)
    if name not in elaborator.demanded_members:
        return None
    node = first_reference(elaborator, (name,))
    located = system.decl if node is None else node
    if system.name(WEIGHTED_ITEMS[0]) not in elaborator.families:
        elaborator._fail(
            located,
            f"deduction {system.decl.name!r} provides no weighted fact list, so "
            f"it has no fold {name!r}: the list is provided by a deduction that "
            "settles a chart over facts or whose semiring is Boolean",
            code=FOLD_CODE,
        )
    if name in elaborator.computation_signatures:
        elaborator._fail(
            located,
            f"deduction {system.decl.name!r} cannot provide its fold {name!r}: "
            "a declaration of the same name is already in the module, such as "
            f"one `deriving (Fold) for {system.decl.name}.WeightedItems` "
            "generates; the deduction provides the fold itself, so remove that "
            f"declaration and call {name}",
            code=FOLD_CODE,
        )
    member = interface_member(FACT_FOLD)
    signature = ComputationSignature(
        id=ComputationId.owned(
            elaborator.source.module_name, name, "computation", name
        ),
        name=name,
        telescope=tuple(TypeBinder(name=binder) for binder in member.binders),
        parameters=tuple(
            _kernel_type(elaborator, system, type_) for type_ in member.parameters
        ),
        result=_kernel_type(elaborator, system, member.result),
        effects=EMPTY_ROW,
    )
    elaborator.registry.register_computation(signature)
    elaborator.computation_signatures[signature.name] = signature
    return signature


def elaborate_fact_fold(
    context: _Context, signature: ComputationSignature
) -> NamedComputation:
    """The fold's body: the catamorphism of the fact list.

    ``weighted_nil`` applies the first algebra to the unit value;
    ``weighted_cons(i, w, t)`` folds ``t`` at the same carrier, then applies
    the second algebra to ``(i, w, r)``, the fold of the tail in place of
    the tail.

    Parameters
    ----------
    context : _Context
        The deduction's term builders.
    signature : ComputationSignature
        The fold's registered signature (`declare_fact_fold`).

    Returns
    -------
    NamedComputation
        The checked fold.

    Raises
    ------
    QiecDiagnosticError
        If the body fails to check against the signature.
    """
    elaborator = context.elaborator
    system = context.system
    empty_algebra, cell_algebra, facts = signature.parameters
    assert isinstance(empty_algebra, FunctionType)
    assert isinstance(cell_algebra, FunctionType)
    carrier = signature.result
    algebras = (
        Local(name="algebra0", type=empty_algebra),
        Local(name="algebra1", type=cell_algebra),
    )
    xs = Local(name="xs", type=facts)
    nil = elaborator.constructors[system.name(WEIGHTED_ITEMS[1])]
    cons = elaborator.constructors[system.name(WEIGHTED_ITEMS[2])]
    path = (*context.path, "fold")

    def origin(role: str, *segments: str) -> SourceOrigin:
        return elaborator._origin(system.decl, (*path, *segments), role)

    def apply(algebra: Local, argument: Value) -> Computation:
        function_type = algebra.type
        assert isinstance(function_type, FunctionType)
        return Apply(
            function=Var(local=algebra),
            argument=argument,
            result_type=function_type.result,
            effects=function_type.effects,
            origin=origin("apply", algebra.name),
        )

    fields = tuple(system.local(field.name, field.type) for field in cons.fields)
    item, weight, tail = fields
    folded = system.local("folded", carrier)
    recursion = Call(
        callee=signature.id,
        name=signature.name,
        static_arguments=(carrier,),
        arguments=(*(Var(local=algebra) for algebra in algebras), Var(local=tail)),
        result_type=carrier,
        effects=EMPTY_ROW,
        origin=origin("call", "calls", signature.name),
    )
    cell = Bind(
        binder=folded,
        first=recursion,
        then=apply(
            algebras[1],
            TupleValue(
                items=(Var(local=item), Var(local=weight), Var(local=folded)),
                result_type=cell_algebra.parameter,
            ),
        ),
    )
    bodies = (
        (nil, (), apply(algebras[0], LiteralValue(value=None, type=UNIT))),
        (cons, fields, cell),
    )
    body = Case(
        scrutinee=Var(local=xs),
        motive=CaseMotive(indices=(), result_type=carrier),
        branches=tuple(
            CaseBranch(
                constructor=constructor.id,
                static_arguments=(),
                fields=branch_fields,
                body=branch,
                scope=StaticScopeId.owned(
                    context.module,
                    declaration_of(path),
                    path,
                    "fold",
                    *(field.name for field in branch_fields),
                    constructor.id,
                ),
            )
            for constructor, branch_fields, branch in bodies
        ),
    )
    return context.computation(signature, (*algebras, xs), body)


__all__ = [
    "declare_fact_fold",
    "elaborate_fact_fold",
]
