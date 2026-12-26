"""The matching structure of a QIEC value type.

A pattern is checked against a type, and what it may say about a value of
that type is fixed by the type's *structure*: the alternatives a value is
built from, which of them the type's static indices rule out, the types of
each alternative's fields, and how a test on the value is lowered to the
core. A [`MatchStructure`][quivers.dsl.patterns.structures.MatchStructure]
answers those questions for one type.

Structures come from providers. The built-in providers cover records and
variants over closed rows, declared families (generically, from their
constructors), ``Bool``, ``Unit``, tuples, and the literal domains ``Int``
and ``String``. A feature that adds
value types registers its own provider with
[`register_structure_provider`][quivers.dsl.patterns.structures.register_structure_provider];
patterns over its types then resolve, are covered, and compile through
the same machinery with no change here.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cached_property
from typing import Literal, Protocol, cast

import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.qiec.abstract_families import representative
from quivers.qiec.checking import KernelError, KernelRegistry
from quivers.qiec.coverage import (
    BranchRefinement,
    IndexEquation,
    Reachability,
    constructor_skolems,
    given_equations,
    refine_branch,
)
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl
from quivers.qiec.identifiers import ConstructorId, StaticScopeId
from quivers.qiec.kinds import Telescope
from quivers.qiec.substitution import (
    StaticSubstitution,
    instantiate_telescope,
    substitute_type,
)
from quivers.qiec.terms import (
    Computation,
    FieldProjection,
    Local,
    Projection,
    SumBranch,
    SumCase,
    Value,
    VariantBranch,
    VariantCase,
)
from quivers.qiec.axes import product_components
from quivers.qiec.types import (
    BOOL,
    INT,
    STRING,
    UNIT,
    IndexLiteral,
    RecordType,
    StaticArgument,
    TypeApplication,
    TypeExpr,
    VariantType,
    fin_extent,
    sum_summands,
)
from quivers.structural.families import VariableKey


type Lowering = Literal[
    "case", "boolean", "position", "product", "literal", "opaque", "custom"
]
"""How a test on a value of the type is lowered to the core.

``case`` is a core ``case`` over a declared family; ``boolean`` an ``if``;
``position`` a chain of equality tests on the value's position, one per
element of a ``Fin n`` whose extent is a number; ``product`` needs no test
and reads fields by projection; ``literal`` is a chain of equality tests;
``opaque`` admits no test at all; ``custom`` defers to the structure's own
[`switch`][quivers.dsl.patterns.structures.MatchStructure.switch].
"""


class Alternative(ValueModel):
    """One way a value of a type can be built.

    Parameters
    ----------
    key
        A stable key, unique among the type's alternatives.
    name
        The name a pattern uses for the alternative, and the name a
        witness prints.
    arity
        The number of fields.
    form
        How a witness prints the alternative: a constructor applied to
        its fields, a tuple, a record, or a bare name; or ``"hidden"``
        for the representative of a family a module hides, which stands
        for the constructors no client can name and which no pattern
        names (`quivers.qiec.abstract_families`).
    labels
        The field labels, for an alternative whose fields are labelled.
    telescope
        The static binders the alternative brings into scope, which a
        pattern may name in brackets.
    binders
        For each field, what builds each variable the field binds, in
        binding order: the key of an alternative, or the name of an index
        sort, whose variables are plain indices; empty for a field that
        binds nothing.
    """

    key: str
    name: str
    arity: int
    form: Literal["constructor", "tuple", "record", "name", "hidden"] = "constructor"
    labels: tuple[str, ...] = ()
    telescope: Telescope = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    binders: tuple[tuple[str, ...], ...] = ()


type BranchBody = Callable[[tuple[Local, ...]], tuple[Computation, TypeExpr]]
"""Lowers one arm of a custom switch, given the locals its fields are bound to."""


class MatchStructure(Protocol):
    """What patterns may say about values of one type.

    Attributes
    ----------
    type
        The type described.
    lowering
        How a test on a value of the type is lowered.
    """

    @property
    def type(self) -> TypeExpr:
        """The type this structure describes."""
        ...

    @property
    def lowering(self) -> Lowering:
        """How a test on a value of the type is lowered."""
        ...

    def alternatives(self) -> tuple[Alternative, ...]:
        """Every alternative, in declaration order.

        Returns
        -------
        tuple[Alternative, ...]
            The alternatives; empty for a literal or opaque type.
        """
        ...

    def possible(self, alternative: Alternative) -> bool:
        """Whether a value of this type can be built by an alternative.

        Parameters
        ----------
        alternative : Alternative
            One of this structure's alternatives.

        Returns
        -------
        bool
            False only when the type's static indices rule it out.
        """
        ...

    def skolems(
        self, alternative: Alternative, scope: StaticScopeId
    ) -> tuple[StaticArgument, ...]:
        """Rigid variables for an alternative's telescope in one scope.

        Parameters
        ----------
        alternative : Alternative
            One of this structure's alternatives.
        scope : StaticScopeId
            The scope the variables are minted in.

        Returns
        -------
        tuple[StaticArgument, ...]
            One variable per telescope binder.
        """
        ...

    def field_types(
        self, alternative: Alternative, statics: tuple[StaticArgument, ...]
    ) -> tuple[TypeExpr, ...]:
        """The types of an alternative's fields at given statics.

        Parameters
        ----------
        alternative : Alternative
            One of this structure's alternatives.
        statics : tuple[StaticArgument, ...]
            Arguments for the alternative's telescope.

        Returns
        -------
        tuple[TypeExpr, ...]
            One type per field.
        """
        ...

    def project(self, value: Value, alternative: Alternative, position: int) -> Value:
        """Read one field of a product value.

        Parameters
        ----------
        value : Value
            A value of this type.
        alternative : Alternative
            The structure's only alternative.
        position : int
            The field's position.

        Returns
        -------
        Value
            The field, as a pure value.
        """
        ...

    def switch(
        self,
        scrutinee: Value,
        branches: tuple[tuple[Alternative, BranchBody], ...],
    ) -> tuple[Computation, TypeExpr]:
        """Lower a test on a value for a ``custom`` structure.

        Parameters
        ----------
        scrutinee : Value
            The value tested.
        branches : tuple[tuple[Alternative, BranchBody], ...]
            For every possible alternative, the function lowering its arm.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The test and the type every arm produces.
        """
        ...


class FamilyStructure(ValueModel):
    """The structure of a declared family application.

    Parameters
    ----------
    type
        The family application.
    family
        The family it applies.
    constructors
        The family's constructors, in declaration order.
    bindings
        For each constructor that has binder fields, the variable
        constructors each field binds.
    assumptions
        Equations between static terms that the enclosing matches have
        established, which decide what the application's indices admit.
    """

    type: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    family: FamilyDecl = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    constructors: tuple[ConstructorDecl, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    bindings: dict[ConstructorId, tuple[tuple[VariableKey, ...], ...]] = dx.field(
        default_factory=dict, opaque=True, extras=OPAQUE_BY_VALUE
    )
    assumptions: tuple[IndexEquation, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    @property
    def lowering(self) -> Lowering:
        """A family is tested by a core ``case``."""
        return "case"

    def constructor(self, alternative: Alternative) -> ConstructorDecl:
        """The constructor an alternative stands for.

        Parameters
        ----------
        alternative : Alternative
            One of this structure's alternatives.

        Returns
        -------
        ConstructorDecl
            The declaration.

        Raises
        ------
        KeyError
            If the alternative is not one of this family's.
        """
        for constructor in self.constructors:
            if str(constructor.id) == alternative.key:
                return constructor
        raise KeyError(alternative.key)

    def alternatives(self) -> tuple[Alternative, ...]:
        """One alternative per constructor, in declaration order.

        Returns
        -------
        tuple[Alternative, ...]
            The alternatives; the representative of a family a module hides
            is the ``"hidden"`` alternative named by the family.
        """
        return self._alternatives

    @cached_property
    def _alternatives(self) -> tuple[Alternative, ...]:
        """Reuse constructor descriptions across coverage and lowering."""
        hidden = representative(self.family)
        return tuple(
            Alternative(
                key=str(constructor.id),
                name=self.family.name if constructor.id == hidden else constructor.name,
                arity=len(constructor.fields),
                form=(
                    "hidden"
                    if constructor.id == hidden
                    else "constructor"
                    if constructor.fields
                    else "name"
                ),
                telescope=constructor.telescope,
                binders=tuple(
                    tuple(str(variable) for variable in field)
                    for field in self.bindings.get(constructor.id, ())
                ),
            )
            for constructor in self.constructors
        )

    def possible(self, alternative: Alternative) -> bool:
        """Whether the application's indices admit a constructor.

        Parameters
        ----------
        alternative : Alternative
            One of this structure's alternatives.

        Returns
        -------
        bool
            False only when the constructor's result indices cannot equal
            the application's under the structure's assumptions, the rule
            the core's coverage check applies.
        """
        return (
            self.refinement(
                alternative,
                constructor_skolems(
                    self.constructor(alternative),
                    StaticScopeId.derive(
                        "pattern-possibility",
                        self.family.id,
                        alternative.key,
                        self.type,
                    ),
                ),
            ).reachability
            is not Reachability.IMPOSSIBLE
        )

    def refinement(
        self, alternative: Alternative, statics: tuple[StaticArgument, ...]
    ) -> BranchRefinement:
        """What matching an alternative at given statics establishes.

        Parameters
        ----------
        alternative : Alternative
            One of this structure's alternatives.
        statics : tuple[StaticArgument, ...]
            Arguments for the constructor's own telescope.

        Returns
        -------
        BranchRefinement
            The branch's givens and whether it is reachable under the
            structure's assumptions.
        """
        return refine_branch(
            self.family,
            self.constructor(alternative),
            self.type,
            statics,
            self.assumptions,
        )

    def equations(
        self, alternative: Alternative, statics: tuple[StaticArgument, ...]
    ) -> tuple[IndexEquation, ...]:
        """The equations matching an alternative establishes.

        Parameters
        ----------
        alternative : Alternative
            One of this structure's alternatives.
        statics : tuple[StaticArgument, ...]
            Arguments for the constructor's own telescope.

        Returns
        -------
        tuple[IndexEquation, ...]
            Each of the application's indices equals the constructor's
            result index at the statics.
        """
        return given_equations(self.refinement(alternative, statics).givens)

    def skolems(
        self, alternative: Alternative, scope: StaticScopeId
    ) -> tuple[StaticArgument, ...]:
        """The constructor's rigid variables in a branch scope.

        Parameters
        ----------
        alternative : Alternative
            One of this structure's alternatives.
        scope : StaticScopeId
            The branch scope.

        Returns
        -------
        tuple[StaticArgument, ...]
            The canonical skolems the core expects of a branch.
        """
        return constructor_skolems(self.constructor(alternative), scope)

    def field_types(
        self, alternative: Alternative, statics: tuple[StaticArgument, ...]
    ) -> tuple[TypeExpr, ...]:
        """The constructor's field types at the application and statics.

        Parameters
        ----------
        alternative : Alternative
            One of this structure's alternatives.
        statics : tuple[StaticArgument, ...]
            Arguments for the constructor's own telescope.

        Returns
        -------
        tuple[TypeExpr, ...]
            One type per field.
        """
        constructor = self.constructor(alternative)
        count = len(self.family.parameters)
        parameters = instantiate_telescope(
            self.family.parameters, self.type.arguments[:count]
        )
        local = instantiate_telescope(constructor.telescope, statics)
        substitution = StaticSubstitution(
            types=(*parameters.types, *local.types),
            indices=(*parameters.indices, *local.indices),
            effects=(*parameters.effects, *local.effects),
        )
        return tuple(
            substitute_type(field.type, substitution) for field in constructor.fields
        )

    def project(self, value: Value, alternative: Alternative, position: int) -> Value:
        """Families are not products.

        Parameters
        ----------
        value : Value
            Unused.
        alternative : Alternative
            Unused.
        position : int
            Unused.

        Returns
        -------
        Value
            Never returns.

        Raises
        ------
        TypeError
            Always: a family value's fields are bound by a ``case``.
        """
        raise TypeError("a family value's fields are bound by a case, not projected")

    def switch(
        self,
        scrutinee: Value,
        branches: tuple[tuple[Alternative, BranchBody], ...],
    ) -> tuple[Computation, TypeExpr]:
        """Families are lowered by the elaborator's own ``case``.

        Parameters
        ----------
        scrutinee : Value
            Unused.
        branches : tuple[tuple[Alternative, BranchBody], ...]
            Unused.

        Returns
        -------
        tuple[Computation, TypeExpr]
            Never returns.

        Raises
        ------
        TypeError
            Always.
        """
        raise TypeError("a family is lowered to a core case by the elaborator")


class FiniteStructure(ValueModel):
    """A finite structure with no core family behind it.

    ``Bool`` has the alternatives ``true`` and ``false``, tested by ``if``.
    ``Fin n`` for a number ``n`` has one alternative per element, named by
    its position, tested by comparing positions. A tuple type has one
    alternative whose fields are its components, and ``Unit`` one
    alternative with no fields; neither needs a test.

    Parameters
    ----------
    type
        The type described.
    lowering
        ``boolean``, ``position`` or ``product``.
    choices
        The alternatives.
    """

    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    lowering: Lowering
    choices: tuple[Alternative, ...]

    def alternatives(self) -> tuple[Alternative, ...]:
        """The alternatives.

        Returns
        -------
        tuple[Alternative, ...]
            The structure's alternatives.
        """
        return self.choices

    def possible(self, alternative: Alternative) -> bool:
        """Every alternative is possible.

        Parameters
        ----------
        alternative : Alternative
            Unused.

        Returns
        -------
        bool
            True.
        """
        return True

    def skolems(
        self, alternative: Alternative, scope: StaticScopeId
    ) -> tuple[StaticArgument, ...]:
        """No alternative binds statics.

        Parameters
        ----------
        alternative : Alternative
            Unused.
        scope : StaticScopeId
            Unused.

        Returns
        -------
        tuple[StaticArgument, ...]
            The empty tuple.
        """
        return ()

    def field_types(
        self, alternative: Alternative, statics: tuple[StaticArgument, ...]
    ) -> tuple[TypeExpr, ...]:
        """A tuple's components, or no fields.

        Parameters
        ----------
        alternative : Alternative
            One of this structure's alternatives.
        statics : tuple[StaticArgument, ...]
            Unused.

        Returns
        -------
        tuple[TypeExpr, ...]
            The component types of a tuple, else the empty tuple.

        Raises
        ------
        TypeError
            If a tuple alternative belongs to a type that is not a product.
        """
        if alternative.arity == 0:
            return ()
        components = product_components(self.type)
        if components is None:
            raise TypeError(f"a tuple alternative of the non-product {self.type!r}")
        return components

    def project(self, value: Value, alternative: Alternative, position: int) -> Value:
        """Read a tuple component.

        Parameters
        ----------
        value : Value
            A tuple value.
        alternative : Alternative
            The tuple alternative.
        position : int
            The component.

        Returns
        -------
        Value
            The projection.
        """
        return Projection(
            value=value,
            position=position,
            result_type=self.field_types(alternative, ())[position],
        )

    def switch(
        self,
        scrutinee: Value,
        branches: tuple[tuple[Alternative, BranchBody], ...],
    ) -> tuple[Computation, TypeExpr]:
        """Finite structures are lowered by the elaborator.

        Parameters
        ----------
        scrutinee : Value
            Unused.
        branches : tuple[tuple[Alternative, BranchBody], ...]
            Unused.

        Returns
        -------
        tuple[Computation, TypeExpr]
            Never returns.

        Raises
        ------
        TypeError
            Always.
        """
        raise TypeError("a finite structure is lowered by the elaborator")


class LiteralStructure(ValueModel):
    """A domain matched by literals: ``Int``, ``String``, or ``Fin e``.

    ``Fin e`` whose extent is not a number is matched by the literals below
    its least size, compared by position; no list of literals covers it.

    A literal domain also stands for a type with no alternatives a pattern
    can name (``Real``, a tensor, a rigid type variable), which is the
    ``opaque`` lowering: only variables and wildcards match it.

    Parameters
    ----------
    type
        The type described.
    lowering
        ``literal`` or ``opaque``.
    """

    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    lowering: Lowering

    def alternatives(self) -> tuple[Alternative, ...]:
        """No finite list of alternatives.

        Returns
        -------
        tuple[Alternative, ...]
            The empty tuple.
        """
        return ()

    def possible(self, alternative: Alternative) -> bool:
        """No alternative is possible.

        Parameters
        ----------
        alternative : Alternative
            Unused.

        Returns
        -------
        bool
            False.
        """
        return False

    def skolems(
        self, alternative: Alternative, scope: StaticScopeId
    ) -> tuple[StaticArgument, ...]:
        """No statics.

        Parameters
        ----------
        alternative : Alternative
            Unused.
        scope : StaticScopeId
            Unused.

        Returns
        -------
        tuple[StaticArgument, ...]
            The empty tuple.
        """
        return ()

    def field_types(
        self, alternative: Alternative, statics: tuple[StaticArgument, ...]
    ) -> tuple[TypeExpr, ...]:
        """No fields.

        Parameters
        ----------
        alternative : Alternative
            Unused.
        statics : tuple[StaticArgument, ...]
            Unused.

        Returns
        -------
        tuple[TypeExpr, ...]
            The empty tuple.
        """
        return ()

    def project(self, value: Value, alternative: Alternative, position: int) -> Value:
        """Literal values have no fields.

        Parameters
        ----------
        value : Value
            Unused.
        alternative : Alternative
            Unused.
        position : int
            Unused.

        Returns
        -------
        Value
            Never returns.

        Raises
        ------
        TypeError
            Always.
        """
        raise TypeError("a literal value has no fields")

    def switch(
        self,
        scrutinee: Value,
        branches: tuple[tuple[Alternative, BranchBody], ...],
    ) -> tuple[Computation, TypeExpr]:
        """Literal tests are lowered by the elaborator.

        Parameters
        ----------
        scrutinee : Value
            Unused.
        branches : tuple[tuple[Alternative, BranchBody], ...]
            Unused.

        Returns
        -------
        tuple[Computation, TypeExpr]
            Never returns.

        Raises
        ------
        TypeError
            Always.
        """
        raise TypeError("a literal test is lowered by the elaborator")


def _scrutinee_key(scrutinee: Value) -> str:
    """A short stable key naming the locals a variant switch binds.

    Parameters
    ----------
    scrutinee : Value
        The value switched on.

    Returns
    -------
    str
        Hex digits derived from the value's content.
    """
    return str(StaticScopeId.derive("variant-switch", scrutinee))[-10:]


class RecordStructure(ValueModel):
    """The matching structure of a record type over a closed row.

    A record has one alternative whose fields are its labels, in canonical
    order; a record pattern reads them by projection.

    Parameters
    ----------
    type
        The record type.
    """

    type: RecordType = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @property
    def lowering(self) -> Lowering:
        """A record is read by projection and needs no test.

        Returns
        -------
        Lowering
            Always ``"product"``.
        """
        return "product"

    def alternatives(self) -> tuple[Alternative, ...]:
        """The record's one alternative.

        Returns
        -------
        tuple[Alternative, ...]
            An alternative labelled by the row's labels.
        """
        labels = self.type.row.labels
        return (
            Alternative(
                key="record",
                name="record",
                arity=len(labels),
                form="record",
                labels=labels,
            ),
        )

    def possible(self, alternative: Alternative) -> bool:
        """Every record value is built by the one alternative.

        Parameters
        ----------
        alternative : Alternative
            The alternative.

        Returns
        -------
        bool
            Always True.
        """
        return True

    def skolems(
        self, alternative: Alternative, scope: StaticScopeId
    ) -> tuple[StaticArgument, ...]:
        """A record brings no static binder into scope.

        Parameters
        ----------
        alternative : Alternative
            The alternative.
        scope : StaticScopeId
            Unused.

        Returns
        -------
        tuple[StaticArgument, ...]
            Always empty.
        """
        return ()

    def field_types(
        self, alternative: Alternative, statics: tuple[StaticArgument, ...]
    ) -> tuple[TypeExpr, ...]:
        """The field types, in canonical label order.

        Parameters
        ----------
        alternative : Alternative
            The alternative.
        statics : tuple[StaticArgument, ...]
            Unused.

        Returns
        -------
        tuple[TypeExpr, ...]
            One type per label.
        """
        return tuple(field.type for field in self.type.row.fields)

    def project(self, value: Value, alternative: Alternative, position: int) -> Value:
        """Read one field.

        Parameters
        ----------
        value : Value
            A record of this type.
        alternative : Alternative
            The alternative.
        position : int
            The field's position in canonical order.

        Returns
        -------
        Value
            The projection.
        """
        field = self.type.row.fields[position]
        return FieldProjection(record=value, label=field.label, result_type=field.type)

    def switch(
        self,
        scrutinee: Value,
        branches: tuple[tuple[Alternative, BranchBody], ...],
    ) -> tuple[Computation, TypeExpr]:
        """A record needs no test.

        Parameters
        ----------
        scrutinee : Value
            Unused.
        branches : tuple[tuple[Alternative, BranchBody], ...]
            Unused.

        Returns
        -------
        tuple[Computation, TypeExpr]
            Never returns.

        Raises
        ------
        TypeError
            Always.
        """
        raise TypeError("a record is read by projection, not tested")


class VariantStructure(ValueModel):
    """The matching structure of a variant type over a closed row.

    Each label is an alternative with one field, its payload, or with
    none when the payload is ``Unit``; a test is a core variant case.

    Parameters
    ----------
    type
        The variant type.
    """

    type: VariantType = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @property
    def lowering(self) -> Lowering:
        """A variant is tested by its own switch.

        Returns
        -------
        Lowering
            Always ``"custom"``.
        """
        return "custom"

    def alternatives(self) -> tuple[Alternative, ...]:
        """One alternative per label.

        Returns
        -------
        tuple[Alternative, ...]
            The alternatives, in canonical label order.
        """
        return tuple(
            Alternative(
                key=field.label,
                name=field.label,
                arity=0 if field.type == UNIT else 1,
                form="name" if field.type == UNIT else "constructor",
            )
            for field in self.type.row.fields
        )

    def possible(self, alternative: Alternative) -> bool:
        """Every label of a variant type can be chosen.

        Parameters
        ----------
        alternative : Alternative
            The alternative.

        Returns
        -------
        bool
            Always True.
        """
        return True

    def skolems(
        self, alternative: Alternative, scope: StaticScopeId
    ) -> tuple[StaticArgument, ...]:
        """A variant brings no static binder into scope.

        Parameters
        ----------
        alternative : Alternative
            The alternative.
        scope : StaticScopeId
            Unused.

        Returns
        -------
        tuple[StaticArgument, ...]
            Always empty.
        """
        return ()

    def field_types(
        self, alternative: Alternative, statics: tuple[StaticArgument, ...]
    ) -> tuple[TypeExpr, ...]:
        """The payload type of an alternative, if it has one.

        Parameters
        ----------
        alternative : Alternative
            The alternative.
        statics : tuple[StaticArgument, ...]
            Unused.

        Returns
        -------
        tuple[TypeExpr, ...]
            The payload type, or nothing for a ``Unit`` payload.
        """
        payload = cast(TypeExpr, self.type.row.lookup(alternative.key))
        return () if payload == UNIT else (payload,)

    def project(self, value: Value, alternative: Alternative, position: int) -> Value:
        """A variant's payload is bound by a test.

        Parameters
        ----------
        value : Value
            Unused.
        alternative : Alternative
            Unused.
        position : int
            Unused.

        Returns
        -------
        Value
            Never returns.

        Raises
        ------
        TypeError
            Always.
        """
        raise TypeError("a variant's payload is bound by a case, not projected")

    def switch(
        self,
        scrutinee: Value,
        branches: tuple[tuple[Alternative, BranchBody], ...],
    ) -> tuple[Computation, TypeExpr]:
        """Lower a test on a variant to a core variant case.

        Parameters
        ----------
        scrutinee : Value
            The variant tested.
        branches : tuple[tuple[Alternative, BranchBody], ...]
            For every alternative, the function lowering its arm.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The case and the type its arms produce.
        """
        key = _scrutinee_key(scrutinee)
        lowered: list[VariantBranch] = []
        result: TypeExpr | None = None
        for alternative, body in branches:
            payload = cast(TypeExpr, self.type.row.lookup(alternative.key))
            binder = Local(name=f"__{alternative.key}_{key}", type=payload)
            computation, branch_type = body(() if payload == UNIT else (binder,))
            result = branch_type if result is None else result
            lowered.append(
                VariantBranch(label=alternative.key, binder=binder, body=computation)
            )
        if result is None:
            raise TypeError("a variant test needs an arm")
        return (
            VariantCase(
                scrutinee=scrutinee, branches=tuple(lowered), result_type=result
            ),
            result,
        )


def injection_name(position: int) -> str:
    """The name a pattern uses for the summand at one position of a sum.

    Parameters
    ----------
    position : int
        The summand's position in the sum's written order.

    Returns
    -------
    str
        ``inj[k]``, as the pattern ``inj[k](p)`` writes it.
    """
    return f"inj[{position}]"


class SumStructure(ValueModel):
    """The matching structure of a positional sum ``A_0 + ... + A_m``.

    Each summand is an alternative with one field, its element, named by
    the injection that builds it; a test is a core sum case.

    Parameters
    ----------
    type
        The sum.
    """

    type: TypeApplication = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @property
    def lowering(self) -> Lowering:
        """A sum is tested by its own switch.

        Returns
        -------
        Lowering
            Always ``"custom"``.
        """
        return "custom"

    def _summands(self) -> tuple[TypeExpr, ...]:
        """The summand types, in the written order.

        Returns
        -------
        tuple[TypeExpr, ...]
            The summands.
        """
        summands = sum_summands(self.type)
        assert summands is not None, "a sum structure describes a sum"
        return tuple(cast(TypeExpr, summand) for summand in summands)

    def alternatives(self) -> tuple[Alternative, ...]:
        """One alternative per summand, in the written order.

        Returns
        -------
        tuple[Alternative, ...]
            The alternatives, keyed by position and named ``inj[k]``.
        """
        return tuple(
            Alternative(key=str(position), name=injection_name(position), arity=1)
            for position in range(len(self._summands()))
        )

    def possible(self, alternative: Alternative) -> bool:
        """Every summand of a sum can be chosen.

        Parameters
        ----------
        alternative : Alternative
            The alternative.

        Returns
        -------
        bool
            Always True.
        """
        return True

    def skolems(
        self, alternative: Alternative, scope: StaticScopeId
    ) -> tuple[StaticArgument, ...]:
        """A sum brings no static binder into scope.

        Parameters
        ----------
        alternative : Alternative
            The alternative.
        scope : StaticScopeId
            Unused.

        Returns
        -------
        tuple[StaticArgument, ...]
            Always empty.
        """
        return ()

    def field_types(
        self, alternative: Alternative, statics: tuple[StaticArgument, ...]
    ) -> tuple[TypeExpr, ...]:
        """The summand's type, the type of the alternative's one field.

        Parameters
        ----------
        alternative : Alternative
            The alternative.
        statics : tuple[StaticArgument, ...]
            Unused.

        Returns
        -------
        tuple[TypeExpr, ...]
            The summand's type.
        """
        return (self._summands()[int(alternative.key)],)

    def project(self, value: Value, alternative: Alternative, position: int) -> Value:
        """A summand's element is bound by a test.

        Parameters
        ----------
        value : Value
            Unused.
        alternative : Alternative
            Unused.
        position : int
            Unused.

        Returns
        -------
        Value
            Never returns.

        Raises
        ------
        TypeError
            Always.
        """
        raise TypeError("a summand's element is bound by a case, not projected")

    def switch(
        self,
        scrutinee: Value,
        branches: tuple[tuple[Alternative, BranchBody], ...],
    ) -> tuple[Computation, TypeExpr]:
        """Lower a test on a sum to a core sum case.

        Parameters
        ----------
        scrutinee : Value
            The element tested.
        branches : tuple[tuple[Alternative, BranchBody], ...]
            For every summand, the function lowering its arm.

        Returns
        -------
        tuple[Computation, TypeExpr]
            The case and the type its arms produce.

        Raises
        ------
        TypeError
            If the arms are not one per summand in the written order.
        """
        key = _scrutinee_key(scrutinee)
        summands = self._summands()
        by_position = {int(alternative.key): body for alternative, body in branches}
        if sorted(by_position) != list(range(len(summands))):
            raise TypeError("a sum test needs one arm per summand")
        lowered: list[SumBranch] = []
        result: TypeExpr | None = None
        for position, summand in enumerate(summands):
            binder = Local(name=f"__inj{position}_{key}", type=summand)
            computation, branch_type = by_position[position]((binder,))
            result = branch_type if result is None else result
            lowered.append(SumBranch(binder=binder, body=computation))
        assert result is not None, "a sum has at least two summands"
        return (
            SumCase(scrutinee=scrutinee, branches=tuple(lowered), result_type=result),
            result,
        )


type StructureProvider = Callable[
    [
        TypeExpr,
        KernelRegistry,
        dict[ConstructorId, tuple[tuple[VariableKey, ...], ...]],
    ],
    MatchStructure | None,
]
"""Describe a type's matching structure, or return ``None`` to decline it.

The provider receives the type, the registry it is checked against, and
the binding arities of the module's constructors.
"""


_PROVIDERS: list[StructureProvider] = []


def register_structure_provider(provider: StructureProvider) -> None:
    """Add a provider consulted before the built-in ones.

    Parameters
    ----------
    provider : StructureProvider
        A function describing the types it knows and declining the rest.
    """
    _PROVIDERS.append(provider)


TRUE = Alternative(key="true", name="true", arity=0, form="name")
"""The alternative ``true`` of ``Bool``."""

FALSE = Alternative(key="false", name="false", arity=0, form="name")
"""The alternative ``false`` of ``Bool``."""

UNIT_VALUE = Alternative(key="unit", name="unit", arity=0, form="name")
"""The only alternative of ``Unit``."""


def position_alternative(position: int) -> Alternative:
    """The alternative of the element of ``Fin n`` at one position.

    Parameters
    ----------
    position : int
        The element's position, which a literal pattern writes.

    Returns
    -------
    Alternative
        A nullary alternative keyed and named by the position.
    """
    return Alternative(key=str(position), name=str(position), arity=0, form="name")


def tuple_alternative(arity: int) -> Alternative:
    """The single alternative of a tuple type.

    Parameters
    ----------
    arity : int
        The number of components.

    Returns
    -------
    Alternative
        The alternative, keyed by its arity.
    """
    return Alternative(key=f"tuple{arity}", name="tuple", arity=arity, form="tuple")


def branch_equations(
    structure: MatchStructure,
    alternative: Alternative,
    statics: tuple[StaticArgument, ...],
) -> tuple[IndexEquation, ...]:
    """The index equations matching an alternative establishes, if any.

    Parameters
    ----------
    structure : MatchStructure
        The structure of the type matched.
    alternative : Alternative
        One of its alternatives.
    statics : tuple[StaticArgument, ...]
        Arguments for the alternative's telescope.

    Returns
    -------
    tuple[IndexEquation, ...]
        A family's index equations; nothing for any other structure,
        whose alternatives refine no indices.
    """
    if isinstance(structure, FamilyStructure):
        return structure.equations(alternative, statics)
    return ()


def structure_of(
    type_: TypeExpr,
    registry: KernelRegistry,
    bindings: dict[ConstructorId, tuple[tuple[VariableKey, ...], ...]],
    assumptions: tuple[IndexEquation, ...] = (),
) -> MatchStructure:
    """Describe a type's matching structure.

    Parameters
    ----------
    type_ : TypeExpr
        The type a pattern is checked against.
    registry : KernelRegistry
        The registry declaring the module's families.
    bindings : dict[ConstructorId, tuple[tuple[VariableKey, ...], ...]]
        The binding arities of constructors whose fields bind variables.
    assumptions : tuple[IndexEquation, ...]
        Equations the enclosing matches established.

    Returns
    -------
    MatchStructure
        The first registered provider's answer, else the built-in one:
        a record or variant over a closed row, a declared family, ``Bool``,
        ``Unit``, ``Fin n`` of a number, a tuple, ``Int``, ``String`` or
        ``Fin e`` of another extent as a literal domain, or an opaque type.
    """
    for provider in _PROVIDERS:
        provided = provider(type_, registry, bindings)
        if provided is not None:
            return provided
    if isinstance(type_, RecordType) and type_.row.closed:
        return RecordStructure(type=type_)
    if isinstance(type_, VariantType) and type_.row.closed:
        return VariantStructure(type=type_)
    if isinstance(type_, TypeApplication) and sum_summands(type_) is not None:
        return SumStructure(type=type_)
    if type_ == BOOL:
        return FiniteStructure(type=type_, lowering="boolean", choices=(TRUE, FALSE))
    if type_ == UNIT:
        return FiniteStructure(type=type_, lowering="product", choices=(UNIT_VALUE,))
    if type_ in (INT, STRING):
        return LiteralStructure(type=type_, lowering="literal")
    extent = fin_extent(type_)
    if isinstance(extent, IndexLiteral) and isinstance(extent.value, int):
        return FiniteStructure(
            type=type_,
            lowering="position",
            choices=tuple(position_alternative(k) for k in range(extent.value)),
        )
    if extent is not None:
        return LiteralStructure(type=type_, lowering="literal")
    if isinstance(type_, TypeApplication):
        if _is_product(type_):
            return FiniteStructure(
                type=type_,
                lowering="product",
                choices=(tuple_alternative(len(type_.arguments)),),
            )
        family = _family_of(type_, registry)
        if family is not None:
            return FamilyStructure(
                type=type_,
                family=family,
                constructors=tuple(
                    registry.constructor(constructor)
                    for constructor in family.constructors
                ),
                bindings=bindings,
                assumptions=assumptions,
            )
    return LiteralStructure(type=type_, lowering="opaque")


def _is_product(type_: TypeApplication) -> bool:
    """Whether a type application is a built-in product.

    Parameters
    ----------
    type_ : TypeApplication
        The application.

    Returns
    -------
    bool
        True when its constructor is the product of its arity.
    """
    return product_components(type_) is not None


def _family_of(type_: TypeApplication, registry: KernelRegistry) -> FamilyDecl | None:
    """The family a type application instantiates, if any.

    Parameters
    ----------
    type_ : TypeApplication
        The application.
    registry : KernelRegistry
        The registry declaring the families.

    Returns
    -------
    FamilyDecl or None
        The family, or ``None`` for a built-in type constructor.
    """
    family = registry.family_by_type_id(type_.constructor.id)
    if family is None:
        return None
    try:
        registry.validate_static(type_)
    except KernelError:
        return None
    return family


__all__ = [
    "RecordStructure",
    "SumStructure",
    "VariantStructure",
    "Alternative",
    "BranchBody",
    "FALSE",
    "FamilyStructure",
    "FiniteStructure",
    "LiteralStructure",
    "Lowering",
    "MatchStructure",
    "StructureProvider",
    "TRUE",
    "UNIT_VALUE",
    "branch_equations",
    "register_structure_provider",
    "structure_of",
    "tuple_alternative",
]
