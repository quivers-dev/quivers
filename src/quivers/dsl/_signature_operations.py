"""Generate the term operations of a signature as checked QIEC computations.

For every object sort ``S`` of a signature ``Sig`` with family ``Sig.S``
(`quivers.structural.families`), elaboration generates ordinary recursive
computations, built from case analysis, calls, and integer and string
primitives, so they run on the reference machine and transpile wherever
the computations that call them do:

- ``Sig.S.shift.V(t, cutoff, amount)``: add ``amount`` to every variable
  of sort ``V`` in ``t`` at or above ``cutoff``, the renaming that weakens
  a term;
- ``Sig.S.subst.V(t, index, value)``: replace the variable ``index`` of
  sort ``V`` by ``value``, given in the context outside that variable, and
  close the gap among the variables of ``V``; and
  ``Sig.S.instantiate.V(body, value)``, the same at index zero, which is
  the ``M[N]`` of beta reduction;
- ``Sig.S.occurs.V(t, index)``: whether the variable ``index`` of sort
  ``V`` occurs free;
- ``Sig.S.eq(a, b)``: alpha-equality, which on de Bruijn terms is
  structural equality;
- ``Sig.S.ord(a, b)``: ``-1``, ``0`` or ``1`` in the total order of
  `quivers.structural.binding.sort_key`;
- ``Sig.S.hash(t)``: an integer hash consistent with ``eq``;
- ``Sig.S.show(t)``: the term printed with each bound variable named by its
  declared name and its de Bruijn level, so names are fresh by
  construction, as `quivers.structural.binding.show` with
  ``naming="level"`` prints it.

The variables of each sort are numbered on their own: ``Sig.V.var(i)`` is
the ``i``-th enclosing binder of sort ``V`` from the innermost, and an
operation at ``V`` leaves the variables of every other sort as they are.
An argument of an index sort names a variable of that sort by its number.

The shifting and occurrence operations exist at every sort some argument
of the signature binds a variable of, and substitution at those that are
object sorts, since a variable of an index sort is no term. Equality exists when every data sort holds
values of one type, which a primitive compares; a constant of the
signature (`quivers.structural.signature.Sort.constant`) is a leaf its
type's equality compares, exactly as ``==`` compares two of its values.
Order and hashing exist when equality does and every constant's type has
an ``ord`` and a ``hash`` instance; ``show`` exists when every data sort
holds strings or integers, which are the values a string primitive prints,
or is a constant whose type has a ``show`` instance.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, TypeIs

from quivers.dsl import ast_nodes as surface
from quivers.dsl.notation.table import written_member
from quivers.qiec.checking import (
    ComputationSignature,
    KernelError,
    KernelRegistry,
    outcome_key_types,
)
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.effects import EffectRow
from quivers.qiec.identifiers import (
    ComputationId,
    ConstructorId,
    FamilyId,
    StaticScopeId,
)
from quivers.qiec.module import NamedComputation
from quivers.qiec.kinds import TypeBinder
from quivers.qiec.names import (
    hidden_member_name,
    member_name,
    split_module,
    declaration_of,
)
from quivers.qiec.terms import (
    Bind,
    Call,
    Case,
    CaseBranch,
    CaseMotive,
    Computation,
    ConstructorValue,
    If,
    Lambda,
    LiteralValue,
    Local,
    Projection,
    Return,
    Value,
    Var,
)
from quivers.qiec.types import (
    BOOL,
    INT,
    REAL,
    STRING,
    UNIT,
    FunctionType,
    RecordType,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    TypeVariable,
    VariantType,
    product_type,
)
from quivers.structural.families import (
    SignatureFamilies,
)
from quivers.structural.signature import Constructor

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


CLASS_METHODS: tuple[str, ...] = ("eq", "ord", "hash", "show")
"""The class methods an operation reads at the type of a constant."""


def _is_type(argument: StaticArgument) -> TypeIs[TypeExpr]:
    """Whether a static argument is a type.

    Parameters
    ----------
    argument : StaticArgument
        A type argument of a family application.

    Returns
    -------
    TypeIs[TypeExpr]
        True for a type, false for an index or an effect row.
    """
    return isinstance(
        argument,
        TypeVariable | TypeApplication | FunctionType | RecordType | VariantType,
    )


def exact_key_type(type_: TypeExpr, registry: KernelRegistry) -> bool:
    """Whether the kernel compares values of a type by `structural_equal`.

    Parameters
    ----------
    type_ : TypeExpr
        A closed type.
    registry : KernelRegistry
        The module's declarations.

    Returns
    -------
    bool
        True for a closed regular algebraic data type over exact scalars
        (`quivers.qiec.checking.outcome_key_types`).
    """
    try:
        outcome_key_types(type_, registry)
    except KernelError:
        return False
    return True


def applies_parameters(type_: TypeExpr, registry: KernelRegistry) -> bool:
    """Whether a value of an exact type holds a family applied to arguments.

    Parameters
    ----------
    type_ : TypeExpr
        A type that `exact_key_type` admits.
    registry : KernelRegistry
        The module's declarations.

    Returns
    -------
    bool
        True when the type, or the type of a part of its values, is a family
        applied to static arguments.
    """
    return any(
        isinstance(part, TypeApplication) and bool(part.arguments)
        for part in outcome_key_types(type_, registry)
    )


HASH_MODULUS = 2_147_483_647
"""The prime modulus of the generated structural hash."""

HASH_BASE = 1_000_003
"""The multiplier of the generated structural hash."""


#: The member of a syntax naming the family of the display names ``show``
#: gives bound variables.
NAMES_MEMBER = "Names"


def names_family_name(signature: str) -> str:
    """The family of name lists ``show`` threads.

    Parameters
    ----------
    signature : str
        The signature.

    Returns
    -------
    str
        ``Sig.Names``.
    """
    return member_name(signature, NAMES_MEMBER)


class SignatureOperations:
    """The generated computations of one signature in one module.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, for primitives, origins, registration, and checking.
    families : SignatureFamilies
        The signature's families.
    declaration : surface.SyntaxDecl
        The source declaration, where diagnostics point.
    provided : frozenset[str]
        The computations the program declares itself. An operation of one
        of these names is not generated: the program's own declaration is
        it, as the ``Show`` instance a program's open notations generate
        is its sorts' ``show``.
    spellings : Mapping[str, str]
        How the program's root module writes each imported constructor;
        ``show`` writes a constructor that way, and an imported constructor
        it lacks qualified by its module's path.
    """

    def __init__(
        self,
        elaborator: _Elaborator,
        families: SignatureFamilies,
        declaration: surface.SyntaxDecl,
        *,
        provided: frozenset[str] = frozenset(),
        spellings: Mapping[str, str] | None = None,
    ) -> None:
        self.provided = provided
        self.spellings = dict(spellings or {})
        self.elaborator = elaborator
        self.families = families
        self.signature = families.signature
        self.declaration = declaration
        self.module = elaborator.source.module_name
        self._serial = itertools.count()
        self.signatures: dict[str, ComputationSignature] = {}
        self._builders: dict[ComputationId, Callable[[], NamedComputation]] = {}
        self._built: dict[ComputationId, NamedComputation] = {}
        self.binding = bool(self.signature.variable_sorts)
        self.constants: dict[str, TypeExpr] = dict(families.constants)
        self.printable = all(
            sort.kind != "data"
            or sort.value_type in ("String", "Int")
            or (
                sort.constant is not None
                and self.has_instance(self.constants[sort.name], "show")
            )
            for sort in self.signature.sorts_t
        )

    # -- constants -------------------------------------------------------

    def has_instance(self, type_: TypeExpr, method: str) -> bool:
        """Whether a constant's type has an instance of a class method.

        ``Bool`` and ``Unit`` have every method by their primitives. A
        family has the method when the module declares or derives the instance
        computation ``F.method``, or when it is a sort of another signature
        that generates the method for its sorts; its type
        arguments must then have the method too, whose instance functions
        the family's instance receives.

        Parameters
        ----------
        type_ : TypeExpr
            The constant's type.
        method : str
            ``eq``, ``ord``, ``hash`` or ``show``.

        Returns
        -------
        bool
            Whether the method is available at the type.
        """
        if type_ in (BOOL, UNIT):
            return True
        if type_ in (INT, STRING):
            return True
        if type_ == REAL:
            return method in ("eq", "ord")
        if not isinstance(type_, TypeApplication):
            return False
        generated = self._sort_instance(type_.constructor.name, method)
        if generated is not None:
            return generated
        name = member_name(type_.constructor.name, method)
        if name not in self._instances:
            return False
        return all(
            _is_type(argument) and self.has_instance(argument, method)
            for argument in type_.arguments
        )

    @cached_property
    def _instances(self) -> frozenset[str]:
        """The instance computations the module declares or derives.

        Returns
        -------
        frozenset of str
            Computation names: those the module declares, and those its
            deriving clauses request
            (`quivers.dsl.qiec_lowering.QvrQiecSource.derived_instances`).
        """
        return self.elaborator.source.derived_instances | frozenset(
            statement.name
            for statement in self.elaborator.statements
            if isinstance(statement, surface.QiecComputationDecl)
        )

    @property
    def comparable(self) -> bool:
        """Whether the signature has an equality: every data sort holds values
        of one type, and that type's equality is decidable. The registry
        decides the equality of a family by its constructors, so the answer
        is read anew until it holds them."""
        return all(
            sort.kind != "data"
            or sort.value_type is not None
            or (
                sort.constant is not None
                and self.has_equality(self.constants[sort.name])
            )
            for sort in self.signature.sorts_t
        )

    @property
    def orderable(self) -> bool:
        """Whether the signature has an order: it has an equality, and every
        constant's type has an ``ord`` instance."""
        return self.comparable and all(
            self.has_instance(type_, "ord") for type_ in self.constants.values()
        )

    @property
    def hashable(self) -> bool:
        """Whether the signature has a hash: it has an equality, and every
        constant's type has a ``hash`` instance."""
        return self.comparable and all(
            self.has_instance(type_, "hash") for type_ in self.constants.values()
        )

    def has_equality(self, type_: TypeExpr) -> bool:
        """Whether the values of a constant's type have a decidable equality.

        Parameters
        ----------
        type_ : TypeExpr
            The constant's type.

        Returns
        -------
        bool
            True for a closed family of exact values, which the kernel
            compares, and for a type with an ``eq`` instance.
        """
        return (
            isinstance(type_, TypeApplication)
            and exact_key_type(type_, self.elaborator.registry)
        ) or self.has_instance(type_, "eq")

    def _sort_instance(self, name: str, method: str) -> bool | None:
        """Whether a sort of a signature has a class method.

        Parameters
        ----------
        name : str
            A family's name.
        method : str
            ``eq``, ``ord``, ``hash`` or ``show``.

        Returns
        -------
        bool or None
            Whether the signature generates the method for its sorts, or
            ``None`` when the family is no signature's sort.
        """
        for structural in self.elaborator._structural_signatures.values():
            operations = structural.operations
            if operations is None or name not in {
                member_name(operations.signature.name, sort.name)
                for sort in operations.signature.sorts_t
                if sort.kind == "object" and operations.families.declares(sort.name)
            }:
                continue
            available = {
                "eq": operations.comparable,
                "ord": operations.orderable,
                "hash": operations.hashable,
                "show": operations.printable,
            }
            return available[method]
        return None

    def _constant_equal(
        self, type_: TypeExpr, left: Value, right: Value
    ) -> Computation:
        """Equality of two values of a constant's type.

        A value of a closed exact family compares by `structural_equal`,
        the primitive ``==`` lowers to, which the kernel admits on such a
        type; any other family by its ``eq`` instance. A type whose values
        hold a family applied to arguments compares by its instance when it
        has one, since that instance states how the arguments compare.

        Parameters
        ----------
        type_ : TypeExpr
            The constant's type.
        left, right : Value
            The two values.

        Returns
        -------
        Computation
            The comparison.
        """
        primitive = self._primitive_method(type_, "eq", (left, right))
        if primitive is not None:
            return primitive
        registry = self.elaborator.registry
        if (
            isinstance(type_, TypeApplication)
            and exact_key_type(type_, registry)
            and not (
                applies_parameters(type_, registry) and self.has_instance(type_, "eq")
            )
        ):
            return Return(value=self.prim("structural_equal", left, right))
        return self._constant_method(type_, "eq", BOOL, (left, right))

    def _constant_method(
        self,
        type_: TypeExpr,
        method: str,
        result: TypeExpr,
        operands: tuple[Value, ...],
    ) -> Computation:
        """Apply a class method to values of a constant's type.

        Parameters
        ----------
        type_ : TypeExpr
            The type: a builtin scalar, ``Bool``, ``Unit``, or a family whose
            instance `has_instance` admits.
        method : str
            ``eq``, ``ord``, ``hash`` or ``show``.
        result : TypeExpr
            The method's result type.
        operands : tuple of Value
            Two operands for ``eq`` and ``ord``, one otherwise.

        Returns
        -------
        Computation
            The method's value.
        """
        primitive = self._primitive_method(type_, method, operands)
        if primitive is not None:
            return primitive
        assert isinstance(type_, TypeApplication)
        name = member_name(type_.constructor.name, method)
        signature = self.elaborator.computation_signatures[name]
        family = self.elaborator.registry.family_for_type(type_)
        count = len(family.parameters)
        statics = (
            *type_.arguments[:count],
            *(type_.arguments[count:] * len(operands)),
        )
        functions = tuple(
            self._instance_function(argument, method, result, len(operands))
            for argument, binder in zip(
                type_.arguments[:count], family.parameters, strict=True
            )
            if isinstance(binder, TypeBinder) and _is_type(argument)
        )
        return Call(
            callee=signature.id,
            name=name,
            static_arguments=statics,
            arguments=(*functions, *operands),
            result_type=result,
            effects=signature.effects,
            origin=self.elaborator._origin(
                self.declaration,
                self.origin_path("call", name, next(self._serial)),
                "call",
            ),
        )

    def _primitive_method(
        self, type_: TypeExpr, method: str, operands: tuple[Value, ...]
    ) -> Computation | None:
        """A class method at a builtin type, by its primitives.

        Parameters
        ----------
        type_ : TypeExpr
            The type.
        method : str
            ``eq``, ``ord``, ``hash`` or ``show``.
        operands : tuple of Value
            The operands.

        Returns
        -------
        Computation or None
            The method's value, or ``None`` when the type is not builtin.
        """
        first, *rest = operands
        if type_ == UNIT:
            constant: dict[str, Value] = {
                "eq": self.boolean(True),
                "ord": self.integer(0),
                "hash": self.integer(0),
                "show": self.text("()"),
            }
            return Return(value=constant[method])
        if type_ == BOOL:
            if method == "eq":
                return Return(value=self.prim("eq_bool", first, *rest))
            if method == "ord":
                return If(
                    condition=self.prim("eq_bool", first, *rest),
                    then=Return(value=self.integer(0)),
                    otherwise=If(
                        condition=first,
                        then=Return(value=self.integer(1)),
                        otherwise=Return(value=self.integer(-1)),
                    ),
                )
            if method == "hash":
                return If(
                    condition=first,
                    then=Return(value=self.integer(1)),
                    otherwise=Return(value=self.integer(0)),
                )
            return If(
                condition=first,
                then=Return(value=self.text("true")),
                otherwise=Return(value=self.text("false")),
            )
        if type_ in (INT, STRING, REAL):
            left = self.local("leaf", type_)
            right = self.local("leaf", type_)
            if method == "eq":
                computation = self._leaf_equal(left, right)
            elif method == "ord":
                computation = self._leaf_compare(left, right)
            elif method == "hash" and type_ == STRING:
                computation = Return(value=self.prim("string_hash", Var(local=left)))
            elif method == "hash":
                computation = Return(
                    value=self.prim(
                        "mod_int",
                        self.prim("abs_int", Var(local=left)),
                        self.integer(HASH_MODULUS),
                    )
                )
            elif type_ == STRING:
                computation = Return(value=Var(local=left))
            else:
                computation = Return(value=self.prim("int_to_string", Var(local=left)))
            bound: Computation = computation
            for second in rest:
                bound = Bind(binder=right, first=Return(value=second), then=bound)
            return Bind(binder=left, first=Return(value=first), then=bound)
        return None

    def _instance_function(
        self, argument: TypeExpr, method: str, result: TypeExpr, arity: int
    ) -> Lambda:
        """The instance function a family's instance receives for a type argument.

        A derived instance takes, for each type parameter, a function from
        one operand, or a tuple of ``arity`` of them, to the method's result
        (`quivers.dsl.meta.deriving`).

        Parameters
        ----------
        argument : TypeExpr
            The type argument.
        method : str
            The method.
        result : TypeExpr
            Its result type.
        arity : int
            The number of operands.

        Returns
        -------
        Lambda
            The function.
        """
        parameter_type = argument if arity == 1 else product_type(*(argument,) * arity)
        parameter = self.local("operands", parameter_type)
        operands: tuple[Value, ...] = (
            (Var(local=parameter),)
            if arity == 1
            else tuple(
                Projection(
                    value=Var(local=parameter), position=position, result_type=argument
                )
                for position in range(arity)
            )
        )
        if method == "eq":
            body = self._constant_equal(argument, *operands)
        else:
            body = self._constant_method(argument, method, result, operands)
        serial = next(self._serial)
        path = self.origin_path("instance", method, serial)
        return Lambda(
            code=ComputationId.owned(
                self.module, declaration_of(path), "function", *map(str, path)
            ),
            name=f"{method}_{serial}",
            parameter=parameter,
            body=body,
            result_type=FunctionType(
                parameter=parameter_type, result=result, effects=EffectRow()
            ),
            origin=self.elaborator._origin(self.declaration, path, "function"),
        )

    # -- names and types -------------------------------------------------

    @property
    def sorts(self) -> tuple[str, ...]:
        """The object sorts, in declaration order.

        Returns
        -------
        tuple of str
            The sorts.
        """
        return tuple(self.families.families)

    def family(self, sort: str) -> str:
        """The family name of a sort.

        Parameters
        ----------
        sort : str
            The sort.

        Returns
        -------
        str
            ``Sig.S``.
        """
        return self.families.family_name(sort)

    def type_of(self, sort: str) -> TypeApplication:
        """The type of a sort's family.

        Parameters
        ----------
        sort : str
            The sort.

        Returns
        -------
        TypeApplication
            The type.
        """
        return self.families.type_of(sort)

    def op(self, sort: str, *members: str) -> str:
        """The name of a generated operation of a sort.

        Parameters
        ----------
        sort : str
            The sort.
        *members : str
            The operation's member path.

        Returns
        -------
        str
            ``Sig.S.member...``.
        """
        return member_name(self.signature.name, sort, *members)

    # -- declarations ----------------------------------------------------

    @property
    def names_family(self) -> FamilyDecl:
        """The family of name lists ``show`` threads through binders.

        Returns
        -------
        FamilyDecl
            ``Sig.Names`` with ``nil`` and ``cons``.
        """
        name = names_family_name(self.signature.name)
        identity = FamilyId.owned(self.module, name, "family", name)
        return FamilyDecl(
            id=identity,
            name=name,
            parameters=(),
            indices=(),
            constructors=(
                ConstructorId.declared(identity, member_name(name, "nil")),
                ConstructorId.declared(identity, member_name(name, "cons")),
            ),
            closed=True,
        )

    def names_constructors(self) -> tuple[ConstructorDecl, ConstructorDecl]:
        """The ``nil`` and ``cons`` constructors of the name lists.

        Returns
        -------
        tuple of ConstructorDecl
            ``nil`` and ``cons(name : String, rest : Sig.Names)``.
        """
        family = self.names_family
        nil, cons = family.constructors
        names_type = TypeApplication(constructor=family.type_constructor)
        return (
            ConstructorDecl(
                id=nil,
                family=family.id,
                name=member_name(family.name, "nil"),
                telescope=(),
                fields=(),
                result_indices=(),
            ),
            ConstructorDecl(
                id=cons,
                family=family.id,
                name=member_name(family.name, "cons"),
                telescope=(),
                fields=(
                    FieldDef(name="name", type=STRING),
                    FieldDef(name="rest", type=names_type),
                ),
                result_indices=(),
            ),
        )

    @property
    def names_type(self) -> TypeApplication:
        """The type of name lists.

        Returns
        -------
        TypeApplication
            ``Sig.Names``.
        """
        return TypeApplication(constructor=self.names_family.type_constructor)

    # -- term builders ---------------------------------------------------

    def local(self, hint: str, type_: TypeExpr) -> Local:
        """A fresh local.

        Parameters
        ----------
        hint : str
            Its name stem.
        type_ : TypeExpr
            Its type.

        Returns
        -------
        Local
            The local, unique in the module.
        """
        return Local(name=f"__sig_{hint}_{next(self._serial)}", type=type_)

    def origin_path(self, *path: str | int) -> tuple[str | int, ...]:
        """A structural path beneath the signature.

        Parameters
        ----------
        *path : str or int
            The path below it.

        Returns
        -------
        tuple
            The full path.
        """
        return ("signature", self.signature.name, *path)

    def prim(self, name: str, *arguments: Value) -> Value:
        """A primitive application.

        Parameters
        ----------
        name : str
            The primitive.
        *arguments : Value
            Its arguments.

        Returns
        -------
        Value
            The application.
        """
        return self.elaborator._primitive(
            name,
            tuple(arguments),
            self.declaration,
            self.origin_path("primitive", name, next(self._serial)),
        )

    @staticmethod
    def integer(value: int) -> LiteralValue:
        """An integer literal.

        Parameters
        ----------
        value : int
            The integer.

        Returns
        -------
        LiteralValue
            The literal.
        """
        return LiteralValue(type=INT, value=value)

    @staticmethod
    def boolean(value: bool) -> LiteralValue:
        """A Boolean literal.

        Parameters
        ----------
        value : bool
            The truth value.

        Returns
        -------
        LiteralValue
            The literal.
        """
        return LiteralValue(type=BOOL, value=value)

    @staticmethod
    def text(value: str) -> LiteralValue:
        """A string literal.

        Parameters
        ----------
        value : str
            The string.

        Returns
        -------
        LiteralValue
            The literal.
        """
        return LiteralValue(type=STRING, value=value)

    def call(self, name: str, *arguments: Value) -> Call:
        """Call a generated operation.

        Parameters
        ----------
        name : str
            The operation.
        *arguments : Value
            Its arguments.

        Returns
        -------
        Call
            The call.
        """
        signature = self.signatures[name]
        return Call(
            callee=signature.id,
            name=name,
            static_arguments=(),
            arguments=tuple(arguments),
            result_type=signature.result,
            effects=signature.effects,
            origin=self.elaborator._origin(
                self.declaration,
                self.origin_path("call", name, next(self._serial)),
                "call",
            ),
        )

    def bind(
        self,
        hint: str,
        type_: TypeExpr,
        first: Computation,
        then: Callable[[Local], Computation],
    ) -> Bind:
        """Run a computation and bind its result.

        Parameters
        ----------
        hint : str
            The local's stem.
        type_ : TypeExpr
            The result type.
        first : Computation
            The computation.
        then : Callable[[Local], Computation]
            The continuation.

        Returns
        -------
        Bind
            The bind.
        """
        local = self.local(hint, type_)
        return Bind(binder=local, first=first, then=then(local))

    def sequence(
        self,
        steps: Sequence[tuple[str, TypeExpr, Computation]],
        then: Callable[[tuple[Local, ...]], Computation],
    ) -> Computation:
        """Run computations in order and continue with their results.

        Parameters
        ----------
        steps : Sequence of tuple
            ``(hint, type, computation)`` for each step.
        then : Callable[[tuple[Local, ...]], Computation]
            The continuation, given every result.

        Returns
        -------
        Computation
            The chained computation.
        """

        def run(position: int, found: tuple[Local, ...]) -> Computation:
            """Chain the steps from a position on.

            Parameters
            ----------
            position : int
                The next step.
            found : tuple of Local
                The results so far.

            Returns
            -------
            Computation
                The rest of the chain.
            """
            if position == len(steps):
                return then(found)
            hint, type_, computation = steps[position]
            return self.bind(
                hint,
                type_,
                computation,
                lambda local: run(position + 1, (*found, local)),
            )

        return run(0, ())

    def construct(
        self, name: str, fields: Sequence[Value], sort: str
    ) -> ConstructorValue:
        """Apply a family constructor.

        Parameters
        ----------
        name : str
            The constructor's name in the families.
        fields : Sequence of Value
            Its fields.
        sort : str
            Its sort.

        Returns
        -------
        ConstructorValue
            The value.
        """
        return ConstructorValue(
            constructor=self.families.constructors[name].id,
            static_arguments=(),
            fields=tuple(fields),
            result_type=self.type_of(sort),
        )

    def variable(self, sort: str, index: Value) -> ConstructorValue:
        """A variable of a sort.

        Parameters
        ----------
        sort : str
            The sort.
        index : Value
            Its index.

        Returns
        -------
        ConstructorValue
            ``Sig.S.var(index)``.
        """
        return self.construct(self.families.variable_name(sort), (index,), sort)

    def case(
        self,
        scrutinee: Value,
        sort: str,
        result: TypeExpr,
        branches: Callable[[str, tuple[Local, ...]], Computation],
    ) -> Case:
        """Case analysis on a family value, one branch per constructor.

        Parameters
        ----------
        scrutinee : Value
            The value.
        sort : str
            Its sort.
        result : TypeExpr
            The type every branch returns.
        branches : Callable[[str, tuple[Local, ...]], Computation]
            The body of a constructor's branch, given its name and field
            locals.

        Returns
        -------
        Case
            The complete case.
        """
        family = self.families.families[sort]
        built: list[CaseBranch] = []
        by_id = {c.id: (name, c) for name, c in self.families.constructors.items()}
        for position, identity in enumerate(family.constructors):
            name, declared = by_id[identity]
            fields = tuple(
                self.local(f"f{index}", item.type)
                for index, item in enumerate(declared.fields)
            )
            built.append(
                CaseBranch(
                    constructor=identity,
                    static_arguments=(),
                    fields=fields,
                    body=branches(name, fields),
                    scope=StaticScopeId.owned(
                        self.module,
                        declaration_of(self.origin_path("case", next(self._serial))),
                        self.origin_path("case", next(self._serial)),
                        "branch",
                        position,
                        identity,
                    ),
                )
            )
        return Case(
            scrutinee=scrutinee,
            motive=CaseMotive(indices=(), result_type=result),
            branches=tuple(built),
        )

    def is_variable(self, name: str) -> bool:
        """Whether a family constructor is a variable constructor.

        Parameters
        ----------
        name : str
            The constructor's name in the families.

        Returns
        -------
        bool
            ``True`` for ``Sig.S.var``.
        """
        return name not in self.signature.constructors

    def constructor(self, name: str) -> Constructor:
        """A signature constructor.

        Parameters
        ----------
        name : str
            Its name.

        Returns
        -------
        Constructor
            The declaration.
        """
        return self.signature.constructor(name)

    def kind(self, sort: str) -> str:
        """The kind of a sort.

        Parameters
        ----------
        sort : str
            The sort.

        Returns
        -------
        str
            ``"object"``, ``"index"`` or ``"data"``.
        """
        return self.signature.sorts[sort].kind

    # -- registration ----------------------------------------------------

    def identity(self, name: str) -> ComputationId:
        """The identity of a computation generated for the signature.

        Parameters
        ----------
        name : str
            The computation's name, as `op` builds it.

        Returns
        -------
        ComputationId
            The identity its declaration has.
        """
        return ComputationId.owned(self.module, name, "computation", name)

    def declare(
        self,
        name: str,
        parameters: tuple[TypeExpr, ...],
        result: TypeExpr,
        body: Callable[[tuple[Local, ...]], Computation],
        hints: tuple[str, ...],
    ) -> None:
        """Declare one operation: its signature now, its body later.

        Parameters
        ----------
        name : str
            The operation.
        parameters : tuple of TypeExpr
            Its parameter types.
        result : TypeExpr
            Its result type.
        body : Callable[[tuple[Local, ...]], Computation]
            Builds the body from the parameter locals.
        hints : tuple of str
            The parameters' names.
        """
        if name in self.provided:
            return
        signature = ComputationSignature(
            id=self.identity(name),
            name=name,
            telescope=(),
            parameters=parameters,
            result=result,
            effects=EffectRow(),
        )
        self.signatures[name] = signature

        def build() -> NamedComputation:
            """Build and check the body.

            Returns
            -------
            NamedComputation
                The checked computation.
            """
            locals_ = tuple(
                Local(name=hint, type=type_)
                for hint, type_ in zip(hints, parameters, strict=True)
            )
            return self.elaborator._checked_computation(
                signature,
                locals_,
                body(locals_),
                self.declaration,
                self.origin_path("operation", name),
            )

        self._builders[signature.id] = build

    def written(self, constructor: str) -> str:
        """A constructor as the program's root module writes it.

        Parameters
        ----------
        constructor : str
            The constructor's flat name.

        Returns
        -------
        str
            Its spelling in the root module: bare for the root's own and
            for an imported constructor the root names unqualified, and
            qualified by the import's alias, or else its module's path,
            otherwise.
        """
        found = self.spellings.get(constructor)
        if found is not None:
            return found
        module, local = split_module(self.constructor(constructor).member)
        return local if module is None else f"{module}.{local}"

    def declare_all(self) -> None:
        """Declare every operation of the signature that source may call."""
        for sort in self.sorts:
            if self.binding:
                for variable_sort in self.signature.variable_sorts:
                    self._declare_shift(sort, variable_sort)
                    if self.kind(variable_sort) == "object":
                        self._declare_subst(sort, variable_sort)
                    self._declare_occurs(sort, variable_sort)
            if self.comparable:
                self._declare_eq(sort)
            if self.orderable:
                self._declare_ord(sort)
            if self.hashable:
                self._declare_hash(sort)
            if self.printable:
                self._declare_show(sort)
        if self.printable:
            self._declare_lookup()
        for sort, extended in self.extending.items():
            self._declare_embed(sort, extended)

    def declare_scope_checks(self) -> None:
        """Declare the private scope predicates, which rules with scopes need.

        A rule's scopes are known once its deduction's rules are read, so
        these follow the operations source may call.
        """
        if not self.binding or not any(
            rule.scopes
            for system in self.elaborator._deductions.values()
            if (presented := system.presentation_cell[0]) is not None
            for rule in presented.presentation.rules
        ):
            return
        for sort in self.sorts:
            for variable_sort in self.signature.variable_sorts:
                self._declare_occurs(sort, variable_sort, outside=True)

    @property
    def called_instances(self) -> frozenset[str]:
        """The declared instance computations the operations may call.

        Returns
        -------
        frozenset of str
            The class methods declared or derived for the types of the
            signature's constants and for the arguments of those types.
        """
        found: set[str] = set()
        pending = list(self.constants.values())
        while pending:
            type_ = pending.pop()
            if not isinstance(type_, TypeApplication):
                continue
            found.update(
                member_name(type_.constructor.name, method) for method in CLASS_METHODS
            )
            pending.extend(item for item in type_.arguments if _is_type(item))
        return self._instances & found

    def body(self, identity: ComputationId) -> NamedComputation:
        """Build and check one declared body, once.

        Parameters
        ----------
        identity : ComputationId
            A declared operation.

        Returns
        -------
        NamedComputation
            The operation.
        """
        if identity not in self._built:
            self._built[identity] = self._builders[identity]()
        return self._built[identity]

    def bodies(self) -> tuple[NamedComputation, ...]:
        """Build and check every declared body.

        Returns
        -------
        tuple of NamedComputation
            The operations.
        """
        return tuple(map(self.body, self._builders))

    # -- shifting and substitution --------------------------------------

    @staticmethod
    def bound(constructor: Constructor, position: int) -> Counter[str]:
        """How many variables of each sort an argument binds.

        Parameters
        ----------
        constructor : Constructor
            The constructor.
        position : int
            The argument.

        Returns
        -------
        Counter of str
            The count of each sort.
        """
        return Counter(variable.sort for variable in constructor.bound_at(position))

    def under(self, index: Local, binders: Counter[str], sort: str) -> Value:
        """A variable's index or a cutoff, under an argument's binders.

        Parameters
        ----------
        index : Local
            The number outside the argument.
        binders : Counter of str
            The variables the argument binds.
        sort : str
            The sort the number counts.

        Returns
        -------
        Value
            The number inside it.
        """
        if not binders[sort]:
            return Var(local=index)
        return self.prim("add_int", Var(local=index), self.integer(binders[sort]))

    def weakened(
        self,
        value: Value,
        sort: str,
        amounts: Mapping[str, int],
        then: Callable[[Value], Computation],
    ) -> Computation:
        """Weaken a term by variables of several sorts, then continue.

        Parameters
        ----------
        value : Value
            The term.
        sort : str
            Its sort.
        amounts : Mapping of str to int
            How many variables of each sort to weaken it by.
        then : Callable[[Value], Computation]
            What to run with the weakened term.

        Returns
        -------
        Computation
            One shift per sort with a nonzero amount, which commute, then
            the continuation.
        """
        shifts = [(name, amount) for name, amount in amounts.items() if amount]
        if not shifts:
            return then(value)
        (name, amount), *rest = shifts
        return self.bind(
            "lifted",
            self.type_of(sort),
            self.call(
                self.op(sort, "shift", name),
                value,
                self.integer(0),
                self.integer(amount),
            ),
            lambda lifted: self.weakened(Var(local=lifted), sort, dict(rest), then),
        )

    def _field_steps(
        self,
        constructor: Constructor,
        fields: tuple[Local, ...],
        recurse: Callable[[str, Local, Counter[str]], Computation | None],
    ) -> Computation:
        """Rebuild a node after an operation on each object field.

        Parameters
        ----------
        constructor : Constructor
            The node's constructor.
        fields : tuple of Local
            Its field locals.
        recurse : Callable
            The computation for a field of a sort under the variables it
            binds, counted by sort, or ``None`` to keep the field.

        Returns
        -------
        Computation
            The rebuilt node.
        """
        steps: list[tuple[str, TypeExpr, Computation]] = []
        positions: list[int] = []
        for position, (sort, local) in enumerate(
            zip(constructor.domain, fields, strict=True)
        ):
            computation = recurse(sort, local, self.bound(constructor, position))
            if computation is not None:
                steps.append((f"arg{position}", local.type, computation))
                positions.append(position)

        def rebuild(results: tuple[Local, ...]) -> Computation:
            """Construct the node from the new fields.

            Parameters
            ----------
            results : tuple of Local
                The recomputed fields.

            Returns
            -------
            Computation
                The return.
            """
            replaced = dict(zip(positions, results, strict=True))
            values = tuple(
                Var(local=replaced.get(position, local))
                for position, local in enumerate(fields)
            )
            return Return(
                value=self.construct(constructor.name, values, constructor.codomain)
            )

        return self.sequence(steps, rebuild)

    @property
    def extending(self) -> Mapping[str, str]:
        """The inherited sort each extending sort of the signature extends.

        Returns
        -------
        Mapping of str to str
            The extended sort, by the sort that extends it.
        """
        return {
            sort.name: sort.extends
            for sort in self.signature.sorts_t
            if sort.extends is not None and sort.name in self.sorts
        }

    def _declare_embed(self, sort: str, extended: str) -> None:
        """Declare ``Sig.S.embed``, the inclusion of the sort ``S`` extends.

        A node goes to the copy of its constructor and a variable to the
        variable of the same index, since a binder of the extended sort is
        copied as a binder of ``S``.

        Parameters
        ----------
        sort : str
            The extending sort.
        extended : str
            The inherited sort it extends.
        """
        images = {target: source for source, target in self.extending.items()}
        copies = {
            written_member(constructor): constructor
            for constructor in self.signature.constructors_t
            if constructor.copies and constructor.codomain == sort
        }
        family = self.type_of(sort)

        def body(parameters: tuple[Local, ...]) -> Computation:
            """The embedding's body.

            Parameters
            ----------
            parameters : tuple of Local
                ``t``, a term of the extended sort.

            Returns
            -------
            Computation
                The case analysis.
            """

            def branch(constructor: str, fields: tuple[Local, ...]) -> Computation:
                """Embed one constructor's node.

                Parameters
                ----------
                constructor : str
                    The inherited constructor.
                fields : tuple of Local
                    Its fields.

                Returns
                -------
                Computation
                    The node of its copy.
                """
                if self.is_variable(constructor):
                    return Return(value=self.variable(sort, Var(local=fields[0])))
                declared = self.constructor(constructor)
                copy = copies[written_member(declared)]
                steps: list[tuple[str, TypeExpr, Computation]] = []
                positions: list[int] = []
                for position, (field_sort, local) in enumerate(
                    zip(declared.domain, fields, strict=True)
                ):
                    if field_sort in images:
                        image = images[field_sort]
                        steps.append(
                            (
                                f"arg{position}",
                                self.type_of(image),
                                self.call(self.op(image, "embed"), Var(local=local)),
                            )
                        )
                        positions.append(position)

                def rebuild(results: tuple[Local, ...]) -> Computation:
                    """Construct the copy from the embedded fields.

                    Parameters
                    ----------
                    results : tuple of Local
                        The embedded fields.

                    Returns
                    -------
                    Computation
                        The return.
                    """
                    replaced = dict(zip(positions, results, strict=True))
                    values = tuple(
                        Var(local=replaced.get(position, local))
                        for position, local in enumerate(fields)
                    )
                    return Return(value=self.construct(copy.name, values, sort))

                return self.sequence(steps, rebuild)

            return self.case(Var(local=parameters[0]), extended, family, branch)

        self.declare(
            self.op(sort, "embed"), (self.type_of(extended),), family, body, ("t",)
        )

    def _declare_shift(self, sort: str, variable_sort: str) -> None:
        """Declare ``Sig.S.shift.V``.

        Parameters
        ----------
        sort : str
            The sort of the term.
        variable_sort : str
            The sort of the variables renumbered.
        """
        name = self.op(sort, "shift", variable_sort)
        family = self.type_of(sort)

        def body(parameters: tuple[Local, ...]) -> Computation:
            """The shift's body.

            Parameters
            ----------
            parameters : tuple of Local
                ``t``, ``cutoff``, ``amount``.

            Returns
            -------
            Computation
                The case analysis.
            """
            term, cutoff, amount = parameters

            def branch(constructor: str, fields: tuple[Local, ...]) -> Computation:
                """Shift one constructor.

                Parameters
                ----------
                constructor : str
                    The constructor.
                fields : tuple of Local
                    Its fields.

                Returns
                -------
                Computation
                    The shifted node.
                """
                if self.is_variable(constructor):
                    (index,) = fields
                    if sort != variable_sort:
                        return Return(value=self.variable(sort, Var(local=index)))
                    raised = self.prim("add_int", Var(local=index), Var(local=amount))
                    return If(
                        condition=self.prim(
                            "ge_int", Var(local=index), Var(local=cutoff)
                        ),
                        then=Return(value=self.variable(sort, raised)),
                        otherwise=Return(value=self.variable(sort, Var(local=index))),
                    )
                declared = self.constructor(constructor)

                def recurse(
                    field_sort: str, local: Local, binders: Counter[str]
                ) -> Computation | None:
                    """Shift a field under its binders.

                    Parameters
                    ----------
                    field_sort : str
                        The field's sort.
                    local : Local
                        The field.
                    binders : Counter of str
                        The variables it binds, counted by sort.

                    Returns
                    -------
                    Computation or None
                        The shifted field, or ``None`` for one that
                        holds no variable of the sort.
                    """
                    inner = self.under(cutoff, binders, variable_sort)
                    if self.kind(field_sort) == "object":
                        return self.call(
                            self.op(field_sort, "shift", variable_sort),
                            Var(local=local),
                            inner,
                            Var(local=amount),
                        )
                    if field_sort == variable_sort:
                        raised = self.prim(
                            "add_int", Var(local=local), Var(local=amount)
                        )
                        return If(
                            condition=self.prim("ge_int", Var(local=local), inner),
                            then=Return(value=raised),
                            otherwise=Return(value=Var(local=local)),
                        )
                    return None

                return self._field_steps(declared, fields, recurse)

            return self.case(Var(local=term), sort, family, branch)

        self.declare(
            name,
            (family, INT, INT),
            family,
            body,
            ("t", "cutoff", "amount"),
        )

    def _declare_subst(self, sort: str, variable_sort: str) -> None:
        """Declare ``Sig.S.subst.V`` and ``Sig.S.instantiate.V``.

        Parameters
        ----------
        sort : str
            The sort of the term substituted in.
        variable_sort : str
            The sort of the variable replaced.
        """
        name = self.op(sort, "subst", variable_sort)
        family = self.type_of(sort)
        value_type = self.type_of(variable_sort)

        def body(parameters: tuple[Local, ...]) -> Computation:
            """The substitution's body.

            Parameters
            ----------
            parameters : tuple of Local
                ``t``, ``index``, ``value``.

            Returns
            -------
            Computation
                The case analysis.
            """
            term, index, value = parameters

            def branch(constructor: str, fields: tuple[Local, ...]) -> Computation:
                """Substitute in one constructor.

                Parameters
                ----------
                constructor : str
                    The constructor.
                fields : tuple of Local
                    Its fields.

                Returns
                -------
                Computation
                    The node after substitution.
                """
                if self.is_variable(constructor):
                    (found,) = fields
                    if sort != variable_sort:
                        return Return(value=self.variable(sort, Var(local=found)))
                    lowered = self.variable(
                        sort, self.prim("sub_int", Var(local=found), self.integer(1))
                    )
                    kept = Return(value=self.variable(sort, Var(local=found)))
                    lower = If(
                        condition=self.prim(
                            "gt_int", Var(local=found), Var(local=index)
                        ),
                        then=Return(value=lowered),
                        otherwise=kept,
                    )
                    return If(
                        condition=self.prim(
                            "eq_int", Var(local=found), Var(local=index)
                        ),
                        then=Return(value=Var(local=value)),
                        otherwise=lower,
                    )
                declared = self.constructor(constructor)

                def recurse(
                    field_sort: str, local: Local, binders: Counter[str]
                ) -> Computation | None:
                    """Substitute in a field under its binders.

                    Parameters
                    ----------
                    field_sort : str
                        The field's sort.
                    local : Local
                        The field.
                    binders : Counter of str
                        The variables it binds, counted by sort.

                    Returns
                    -------
                    Computation or None
                        The new field, or ``None`` for one that holds no
                        term.
                    """
                    if self.kind(field_sort) != "object":
                        return None
                    return self.weakened(
                        Var(local=value),
                        variable_sort,
                        binders,
                        lambda lifted: self.call(
                            self.op(field_sort, "subst", variable_sort),
                            Var(local=local),
                            self.under(index, binders, variable_sort),
                            lifted,
                        ),
                    )

                return self._field_steps(declared, fields, recurse)

            return self.case(Var(local=term), sort, family, branch)

        self.declare(
            name,
            (family, INT, value_type),
            family,
            body,
            ("t", "index", "value"),
        )

        def instantiate(parameters: tuple[Local, ...]) -> Computation:
            """Instantiate the innermost variable.

            Parameters
            ----------
            parameters : tuple of Local
                ``body``, ``value``.

            Returns
            -------
            Computation
                The substitution at index zero.
            """
            term, value = parameters
            return self.call(name, Var(local=term), self.integer(0), Var(local=value))

        self.declare(
            self.op(sort, "instantiate", variable_sort),
            (family, value_type),
            family,
            instantiate,
            ("body", "value"),
        )

    def outside_scope(self, sort: str, variable_sort: str) -> str:
        """Name the private scope predicate for a sort and variable space."""
        return hidden_member_name(self.op(sort, "occurs", variable_sort), "outside")

    def _declare_occurs(
        self, sort: str, variable_sort: str, *, outside: bool = False
    ) -> None:
        """Declare the occurrence test or its private scope-checking variant.

        Parameters
        ----------
        sort : str
            The sort of the term.
        variable_sort : str
            The sort of the variable.
        outside
            Test for an invalid index in the current scope instead of equality.
        """

        def operation(of: str) -> str:
            return (
                self.outside_scope(of, variable_sort)
                if outside
                else self.op(of, "occurs", variable_sort)
            )

        def matches(found: Local, index: Value) -> Computation:
            value = Var(local=found)
            if outside:
                return Return(
                    value=self.prim(
                        "or",
                        self.prim("lt_int", value, self.integer(0)),
                        self.prim("ge_int", value, index),
                    )
                )
            return Return(value=self.prim("eq_int", value, index))

        name = operation(sort)
        family = self.type_of(sort)

        def body(parameters: tuple[Local, ...]) -> Computation:
            """The occurs check's body.

            Parameters
            ----------
            parameters : tuple of Local
                ``t``, ``index``.

            Returns
            -------
            Computation
                The case analysis.
            """
            term, index = parameters

            def branch(constructor: str, fields: tuple[Local, ...]) -> Computation:
                """Look for the variable in one constructor.

                Parameters
                ----------
                constructor : str
                    The constructor.
                fields : tuple of Local
                    Its fields.

                Returns
                -------
                Computation
                    Whether it occurs.
                """
                if self.is_variable(constructor):
                    (found,) = fields
                    if sort != variable_sort:
                        return Return(value=self.boolean(False))
                    return matches(found, Var(local=index))
                declared = self.constructor(constructor)
                checks: list[Computation] = []
                for position, (field_sort, local) in enumerate(
                    zip(declared.domain, fields, strict=True)
                ):
                    inner = self.under(
                        index, self.bound(declared, position), variable_sort
                    )
                    if self.kind(field_sort) == "object":
                        checks.append(
                            self.call(
                                operation(field_sort),
                                Var(local=local),
                                inner,
                            )
                        )
                    elif field_sort == variable_sort:
                        checks.append(matches(local, inner))
                return self._any(checks)

            return self.case(Var(local=term), sort, BOOL, branch)

        self.declare(name, (family, INT), BOOL, body, ("t", "index"))

    def _any(self, checks: Sequence[Computation]) -> Computation:
        """Whether any check holds, evaluating them in order until one does.

        Parameters
        ----------
        checks : Sequence of Computation
            Boolean computations.

        Returns
        -------
        Computation
            Their disjunction.
        """
        if not checks:
            return Return(value=self.boolean(False))
        first, *rest = checks
        return self.bind(
            "hit",
            BOOL,
            first,
            lambda hit: If(
                condition=Var(local=hit),
                then=Return(value=self.boolean(True)),
                otherwise=self._any(rest),
            ),
        )

    def _all(self, checks: Sequence[Computation]) -> Computation:
        """Whether every check holds, stopping at the first that does not.

        Parameters
        ----------
        checks : Sequence of Computation
            Boolean computations.

        Returns
        -------
        Computation
            Their conjunction.
        """
        if not checks:
            return Return(value=self.boolean(True))
        first, *rest = checks
        return self.bind(
            "ok",
            BOOL,
            first,
            lambda ok: If(
                condition=Var(local=ok),
                then=self._all(rest),
                otherwise=Return(value=self.boolean(False)),
            ),
        )

    # -- equality, order, hashing ---------------------------------------

    def _leaf_equal(self, left: Local, right: Local) -> Computation:
        """Equality of two data or index fields.

        Parameters
        ----------
        left, right : Local
            The fields.

        Returns
        -------
        Computation
            The comparison.
        """
        if left.type not in (INT, STRING, REAL):
            return self._constant_equal(left.type, Var(local=left), Var(local=right))
        primitive = (
            "eq_int"
            if left.type == INT
            else "eq_string"
            if left.type == STRING
            else "eq_real"
        )
        return Return(value=self.prim(primitive, Var(local=left), Var(local=right)))

    def _declare_eq(self, sort: str) -> None:
        """Declare ``Sig.S.eq``, the sort's ``Eq`` instance.

        Parameters
        ----------
        sort : str
            The sort.
        """
        name = self.op(sort, "eq")
        family = self.type_of(sort)

        def body(parameters: tuple[Local, ...]) -> Computation:
            """The equality's body.

            Parameters
            ----------
            parameters : tuple of Local
                ``left``, ``right``.

            Returns
            -------
            Computation
                A case analysis on both.
            """
            left, right = parameters

            def outer(constructor: str, ones: tuple[Local, ...]) -> Computation:
                """Compare against the right side's constructor.

                Parameters
                ----------
                constructor : str
                    The left constructor.
                ones : tuple of Local
                    Its fields.

                Returns
                -------
                Computation
                    The inner case.
                """

                def inner(other: str, twos: tuple[Local, ...]) -> Computation:
                    """Compare fields when the constructors agree.

                    Parameters
                    ----------
                    other : str
                        The right constructor.
                    twos : tuple of Local
                        Its fields.

                    Returns
                    -------
                    Computation
                        The equality.
                    """
                    if other != constructor:
                        return Return(value=self.boolean(False))
                    if self.is_variable(constructor):
                        return Return(
                            value=self.prim(
                                "eq_int", Var(local=ones[0]), Var(local=twos[0])
                            )
                        )
                    declared = self.constructor(constructor)
                    checks: list[Computation] = []
                    for field_sort, one, two in zip(
                        declared.domain, ones, twos, strict=True
                    ):
                        if self.kind(field_sort) == "object":
                            checks.append(
                                self.call(
                                    self.op(field_sort, "eq"),
                                    Var(local=one),
                                    Var(local=two),
                                )
                            )
                        else:
                            checks.append(self._leaf_equal(one, two))
                    return self._all(checks)

                return self.case(Var(local=right), sort, BOOL, inner)

            return self.case(Var(local=left), sort, BOOL, outer)

        self.declare(name, (family, family), BOOL, body, ("left", "right"))

    def _rank(self, constructor: str) -> tuple[int, str]:
        """The order key of a constructor's head.

        Parameters
        ----------
        constructor : str
            The constructor.

        Returns
        -------
        tuple
            Variables first, then constructors by name.
        """
        if self.is_variable(constructor):
            return (0, "")
        return (1, constructor)

    def _leaf_compare(self, left: Local, right: Local) -> Computation:
        """The three-way comparison of two data or index fields.

        Parameters
        ----------
        left, right : Local
            The fields.

        Returns
        -------
        Computation
            ``-1``, ``0`` or ``1``.
        """
        if left.type not in (INT, STRING, REAL):
            return self._constant_method(
                left.type, "ord", INT, (Var(local=left), Var(local=right))
            )
        if left.type == STRING:
            return Return(
                value=self.prim("string_compare", Var(local=left), Var(local=right))
            )
        less = "lt_int" if left.type == INT else "strict_lt_real"
        return If(
            condition=self.prim(less, Var(local=left), Var(local=right)),
            then=Return(value=self.integer(-1)),
            otherwise=If(
                condition=self.prim(less, Var(local=right), Var(local=left)),
                then=Return(value=self.integer(1)),
                otherwise=Return(value=self.integer(0)),
            ),
        )

    def _lexicographic(self, comparisons: Sequence[Computation]) -> Computation:
        """The first nonzero comparison, or zero.

        Parameters
        ----------
        comparisons : Sequence of Computation
            Three-way comparisons, in order.

        Returns
        -------
        Computation
            The lexicographic comparison.
        """
        if not comparisons:
            return Return(value=self.integer(0))
        first, *rest = comparisons
        return self.bind(
            "order",
            INT,
            first,
            lambda order: If(
                condition=self.prim("eq_int", Var(local=order), self.integer(0)),
                then=self._lexicographic(rest),
                otherwise=Return(value=Var(local=order)),
            ),
        )

    def _declare_ord(self, sort: str) -> None:
        """Declare ``Sig.S.ord``, the sort's ``Ord`` instance.

        Parameters
        ----------
        sort : str
            The sort.
        """
        name = self.op(sort, "ord")
        family = self.type_of(sort)

        def body(parameters: tuple[Local, ...]) -> Computation:
            """The comparison's body.

            Parameters
            ----------
            parameters : tuple of Local
                ``left``, ``right``.

            Returns
            -------
            Computation
                A case analysis on both.
            """
            left, right = parameters

            def outer(constructor: str, ones: tuple[Local, ...]) -> Computation:
                """Compare against the right side's constructor.

                Parameters
                ----------
                constructor : str
                    The left constructor.
                ones : tuple of Local
                    Its fields.

                Returns
                -------
                Computation
                    The inner case.
                """

                def inner(other: str, twos: tuple[Local, ...]) -> Computation:
                    """Compare heads, then fields from left to right.

                    Parameters
                    ----------
                    other : str
                        The right constructor.
                    twos : tuple of Local
                        Its fields.

                    Returns
                    -------
                    Computation
                        ``-1``, ``0`` or ``1``.
                    """
                    if other != constructor:
                        order = -1 if self._rank(constructor) < self._rank(other) else 1
                        return Return(value=self.integer(order))
                    if self.is_variable(constructor):
                        return self._leaf_compare(ones[0], twos[0])
                    declared = self.constructor(constructor)
                    comparisons: list[Computation] = []
                    for field_sort, one, two in zip(
                        declared.domain, ones, twos, strict=True
                    ):
                        if self.kind(field_sort) == "object":
                            comparisons.append(
                                self.call(
                                    self.op(field_sort, "ord"),
                                    Var(local=one),
                                    Var(local=two),
                                )
                            )
                        else:
                            comparisons.append(self._leaf_compare(one, two))
                    return self._lexicographic(comparisons)

                return self.case(Var(local=right), sort, INT, inner)

            return self.case(Var(local=left), sort, INT, outer)

        self.declare(name, (family, family), INT, body, ("left", "right"))

    def _mix(self, accumulator: Value, value: Value) -> Value:
        """One step of the polynomial hash.

        Parameters
        ----------
        accumulator : Value
            The hash so far.
        value : Value
            The next integer.

        Returns
        -------
        Value
            ``(accumulator * BASE + value) mod MODULUS``.
        """
        scaled = self.prim("mul_int", accumulator, self.integer(HASH_BASE))
        reduced = self.prim("mod_int", scaled, self.integer(HASH_MODULUS))
        added = self.prim("add_int", reduced, value)
        return self.prim("mod_int", added, self.integer(HASH_MODULUS))

    def _declare_hash(self, sort: str) -> None:
        """Declare ``Sig.S.hash``.

        Parameters
        ----------
        sort : str
            The sort.
        """
        name = self.op(sort, "hash")
        family = self.type_of(sort)
        constructors = list(self.families.constructors)

        def body(parameters: tuple[Local, ...]) -> Computation:
            """The hash's body.

            Parameters
            ----------
            parameters : tuple of Local
                ``t``.

            Returns
            -------
            Computation
                The case analysis.
            """
            (term,) = parameters

            def branch(constructor: str, fields: tuple[Local, ...]) -> Computation:
                """Hash one constructor and its fields.

                Parameters
                ----------
                constructor : str
                    The constructor.
                fields : tuple of Local
                    Its fields.

                Returns
                -------
                Computation
                    The hash.
                """
                tag = self.integer(constructors.index(constructor) + 1)
                if self.is_variable(constructor):
                    return Return(value=self._mix(tag, Var(local=fields[0])))
                declared = self.constructor(constructor)
                steps: list[tuple[str, TypeExpr, Computation]] = []
                for field_sort, local in zip(declared.domain, fields, strict=True):
                    if self.kind(field_sort) == "object":
                        steps.append(
                            (
                                "h",
                                INT,
                                self.call(
                                    self.op(field_sort, "hash"), Var(local=local)
                                ),
                            )
                        )
                    elif local.type not in (INT, STRING, REAL):
                        steps.append(
                            (
                                "h",
                                INT,
                                self.bind(
                                    "constant_hash",
                                    INT,
                                    self._constant_method(
                                        local.type, "hash", INT, (Var(local=local),)
                                    ),
                                    lambda hashed: Return(
                                        value=self.prim(
                                            "mod_int",
                                            self.prim("abs_int", Var(local=hashed)),
                                            self.integer(HASH_MODULUS),
                                        )
                                    ),
                                ),
                            )
                        )
                    elif local.type == STRING:
                        steps.append(
                            (
                                "h",
                                INT,
                                Return(
                                    value=self.prim("string_hash", Var(local=local))
                                ),
                            )
                        )
                    elif local.type == INT:
                        steps.append(
                            (
                                "h",
                                INT,
                                Return(
                                    value=self.prim(
                                        "mod_int",
                                        self.prim("abs_int", Var(local=local)),
                                        self.integer(HASH_MODULUS),
                                    )
                                ),
                            )
                        )
                    else:
                        steps.append(
                            (
                                "h",
                                INT,
                                Return(
                                    value=self.prim(
                                        "mod_int",
                                        self.prim(
                                            "abs_int",
                                            self.prim("real_to_int", Var(local=local)),
                                        ),
                                        self.integer(HASH_MODULUS),
                                    )
                                ),
                            )
                        )

                def combine(values: tuple[Local, ...]) -> Computation:
                    """Fold the field hashes into the tag.

                    Parameters
                    ----------
                    values : tuple of Local
                        The fields' hashes.

                    Returns
                    -------
                    Computation
                        The node's hash.
                    """
                    accumulator: Value = tag
                    for value in values:
                        accumulator = self._mix(accumulator, Var(local=value))
                    return Return(value=accumulator)

                return self.sequence(steps, combine)

            return self.case(Var(local=term), sort, INT, branch)

        self.declare(name, (family,), INT, body, ("t",))

    # -- printing --------------------------------------------------------

    def _declare_lookup(self) -> None:
        """Declare ``Sig.Names.lookup``, the name of a variable by index."""
        family = self.names_family
        name = member_name(family.name, "lookup")
        names_type = self.names_type
        nil, cons = self.names_constructors()

        def body(parameters: tuple[Local, ...]) -> Computation:
            """The lookup's body.

            Parameters
            ----------
            parameters : tuple of Local
                ``names``, ``index``, ``free``.

            Returns
            -------
            Computation
                The name, or ``free`` and the number for a variable past
                the list.
            """
            names, index, free_name = parameters
            head = self.local("head", STRING)
            rest = self.local("rest", names_type)
            free = self.prim(
                "concat",
                Var(local=free_name),
                self.prim("int_to_string", Var(local=index)),
            )
            return Case(
                scrutinee=Var(local=names),
                motive=CaseMotive(indices=(), result_type=STRING),
                branches=(
                    CaseBranch(
                        constructor=nil.id,
                        static_arguments=(),
                        fields=(),
                        body=Return(value=free),
                        scope=StaticScopeId.owned(
                            self.module,
                            declaration_of(self.origin_path("lookup")),
                            self.origin_path("lookup"),
                            "branch",
                            0,
                            nil.id,
                        ),
                    ),
                    CaseBranch(
                        constructor=cons.id,
                        static_arguments=(),
                        fields=(head, rest),
                        body=If(
                            condition=self.prim(
                                "eq_int", Var(local=index), self.integer(0)
                            ),
                            then=Return(value=Var(local=head)),
                            otherwise=self.call(
                                name,
                                Var(local=rest),
                                self.prim("sub_int", Var(local=index), self.integer(1)),
                                Var(local=free_name),
                            ),
                        ),
                        scope=StaticScopeId.owned(
                            self.module,
                            declaration_of(self.origin_path("lookup")),
                            self.origin_path("lookup"),
                            "branch",
                            1,
                            cons.id,
                        ),
                    ),
                ),
            )

        self.declare(
            name,
            (names_type, INT, STRING),
            STRING,
            body,
            ("names", "index", "free"),
        )

    def _concat(self, parts: Sequence[Value]) -> Value:
        """Concatenate strings.

        Parameters
        ----------
        parts : Sequence of Value
            The strings, at least one.

        Returns
        -------
        Value
            Their concatenation.
        """
        text = parts[0]
        for part in parts[1:]:
            text = self.prim("concat", text, part)
        return text

    def _declare_show(self, sort: str) -> None:
        """Declare ``Sig.S.show`` and its helper over the names in scope.

        The helper takes one name list per variable sort, innermost first,
        and the number of variables of every sort bound around the term,
        which makes the names distinct. A free variable is written ``#k``,
        after its sort when the syntax has several.

        Parameters
        ----------
        sort : str
            The sort.
        """
        family = self.type_of(sort)
        helper = self.op(sort, "show_in")
        lookup = member_name(self.names_family.name, "lookup")
        names_type = self.names_type
        _, cons = self.names_constructors()
        variable_sorts = self.signature.variable_sorts

        def named(scope: Mapping[str, Value], of: str, index: Value) -> Call:
            """The name of a variable.

            Parameters
            ----------
            scope : Mapping of str to Value
                The names in scope, by sort.
            of : str
                The variable's sort.
            index : Value
                Its index.

            Returns
            -------
            Call
                The lookup.
            """
            free = "#" if len(variable_sorts) == 1 else f"{of}#"
            return self.call(lookup, scope[of], index, self.text(free))

        def body(parameters: tuple[Local, ...]) -> Computation:
            """Print a term in a scope of names.

            Parameters
            ----------
            parameters : tuple of Local
                ``t``, the names of each sort, ``depth``.

            Returns
            -------
            Computation
                The text.
            """
            term, *lists, depth = parameters
            outside: dict[str, Value] = {
                name: Var(local=names)
                for name, names in zip(variable_sorts, lists, strict=True)
            }

            def branch(constructor: str, fields: tuple[Local, ...]) -> Computation:
                """Print one constructor.

                Parameters
                ----------
                constructor : str
                    The constructor.
                fields : tuple of Local
                    Its fields.

                Returns
                -------
                Computation
                    The text.
                """
                if self.is_variable(constructor):
                    return named(outside, sort, Var(local=fields[0]))
                declared = self.constructor(constructor)
                if not fields:
                    return Return(value=self.text(self.written(constructor)))
                steps: list[tuple[str, TypeExpr, Computation]] = []
                for position, (field_sort, local) in enumerate(
                    zip(declared.domain, fields, strict=True)
                ):
                    bound = declared.bound_at(position)
                    scope = dict(outside)
                    labels: list[Value] = []
                    for offset, variable in enumerate(bound):
                        level = self.prim(
                            "add_int", Var(local=depth), self.integer(offset)
                        )
                        label = self.prim(
                            "concat",
                            self.text(variable.name),
                            self.prim("int_to_string", level),
                        )
                        labels.append(label)
                        scope[variable.sort] = ConstructorValue(
                            constructor=cons.id,
                            static_arguments=(),
                            fields=(label, scope[variable.sort]),
                            result_type=names_type,
                        )
                    if self.kind(field_sort) == "object":
                        printed: Computation = self.call(
                            self.op(field_sort, "show_in"),
                            Var(local=local),
                            *scope.values(),
                            self.prim(
                                "add_int", Var(local=depth), self.integer(len(bound))
                            ),
                        )
                    elif self.kind(field_sort) == "index":
                        printed = named(scope, field_sort, Var(local=local))
                    elif field_sort in self.constants:
                        printed = self._constant_method(
                            local.type, "show", STRING, (Var(local=local),)
                        )
                    elif local.type == STRING:
                        printed = Return(
                            value=self._concat(
                                (self.text('"'), Var(local=local), self.text('"'))
                            )
                        )
                    else:
                        printed = Return(
                            value=self.prim("int_to_string", Var(local=local))
                        )
                    if labels:
                        prefix = [labels[0]]
                        for label in labels[1:]:
                            prefix += [self.text(", "), label]
                        head = self._concat((*prefix, self.text(". ")))
                        printed = self.bind(
                            "inner",
                            STRING,
                            printed,
                            lambda inner, head=head: Return(
                                value=self.prim("concat", head, Var(local=inner))
                            ),
                        )
                    steps.append(("part", STRING, printed))

                def join(parts: tuple[Local, ...]) -> Computation:
                    """Join the printed fields.

                    Parameters
                    ----------
                    parts : tuple of Local
                        The printed fields.

                    Returns
                    -------
                    Computation
                        ``C(a, b, ...)``.
                    """
                    pieces: list[Value] = [self.text(f"{self.written(constructor)}(")]
                    for index, part in enumerate(parts):
                        if index:
                            pieces.append(self.text(", "))
                        pieces.append(Var(local=part))
                    pieces.append(self.text(")"))
                    return Return(value=self._concat(pieces))

                return self.sequence(steps, join)

            return self.case(Var(local=term), sort, STRING, branch)

        self.declare(
            helper,
            (family, *(names_type for _ in variable_sorts), INT),
            STRING,
            body,
            ("t", *(f"names_{name}" for name in variable_sorts), "depth"),
        )
        nil, _ = self.names_constructors()

        def show(parameters: tuple[Local, ...]) -> Computation:
            """Print a closed term.

            Parameters
            ----------
            parameters : tuple of Local
                ``t``.

            Returns
            -------
            Computation
                The text.
            """
            (term,) = parameters
            empty = ConstructorValue(
                constructor=nil.id,
                static_arguments=(),
                fields=(),
                result_type=names_type,
            )
            return self.call(
                helper,
                Var(local=term),
                *(empty for _ in variable_sorts),
                self.integer(0),
            )

        self.declare(self.op(sort, "show"), (family,), STRING, show, ("t",))


__all__ = [
    "HASH_BASE",
    "HASH_MODULUS",
    "NAMES_MEMBER",
    "SignatureOperations",
    "names_family_name",
]
