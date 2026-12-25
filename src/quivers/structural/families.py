"""The QIEC families of a binding signature and the codec of their values.

Each object sort ``S`` of a signature ``Sig`` is one closed QIEC family,
named ``Sig.S`` (`quivers.qiec.names.member_name`). Its constructors are the
signature's constructors into ``S``, under their own names, with one field
per argument in source order: an object argument is a field of its sort's
family, a data argument a field of the data sort's value type, and an index
argument an ``Int``. An argument that binds variables is the body in the
extended scope, a de Bruijn term like any other. Every sort some argument
binds has a variable constructor ``Sig.S.var(index : Int)``, the
``index``-th enclosing variable of sort ``S``, counted from the innermost.

The families are the one family notion of a signature: computations, case
analysis, deductions, encoders, decoders, and decoder laws all use them.
At the host boundary a value of ``Sig.S`` is a structural `Term`, so
`SignatureFamilies.value` and `SignatureFamilies.term` convert between the
two. Both number the variables of each sort on their own, so the conversion
is the identity on the tree: ``Sig.S.var(i)`` is ``BoundVar(S, i)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cached_property, lru_cache
from types import MappingProxyType

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.qiec.checking import KernelRegistry
from quivers.qiec.declarations import ConstructorDecl, FamilyDecl, FieldDef
from quivers.qiec.evaluator import Evaluator, RuntimeConstructor
from quivers.qiec.identifiers import ConstructorId, FamilyId, TypeId
from quivers.qiec.module import QiecModule, validate_module
from quivers.qiec.names import member_name
from quivers.qiec.numbers import host_index, host_real
from quivers.qiec.terms import ConstructorValue, LiteralValue, Return, Value
from quivers.qiec.types import (
    INT,
    REAL,
    STRING,
    TypeApplication,
    TypeConstructorRef,
    TypeExpr,
)
from quivers.structural.signature import (
    BOUND_VAR,
    DataLeaf,
    Signature,
    Term,
    TermArg,
    bound_var,
    variable_of,
)

VARIABLE_MEMBER = "var"
"""The member name of a sort's variable constructor."""

SIGNATURE_PROTOCOL = "quivers-signature"
"""The source protocol of the standalone module of a signature's families."""


type VariableKey = ConstructorId | str
"""What builds a bound variable: the variable constructor of an object sort,
or the qualified name of an index sort, whose variables are plain indices."""


class SignatureFamilyError(ValueError):
    """A signature has no QIEC families, or a value does not fit them."""


def family_name(signature: str, sort: str) -> str:
    """The QIEC family name of a signature's sort.

    Parameters
    ----------
    signature : str
        The signature's name.
    sort : str
        The object sort.

    Returns
    -------
    str
        ``signature.sort``.
    """
    return member_name(signature, sort)


def variable_name(signature: str, sort: str) -> str:
    """The variable constructor name of a signature's sort.

    Parameters
    ----------
    signature : str
        The signature's name.
    sort : str
        The sort.

    Returns
    -------
    str
        ``signature.sort.var``.
    """
    return member_name(signature, sort, VARIABLE_MEMBER)


def data_value_type(
    signature: Signature,
    sort: str,
    constants: Mapping[str, TypeExpr] | None = None,
) -> TypeExpr:
    """The value type of a data or index argument.

    Parameters
    ----------
    signature : Signature
        The signature.
    sort : str
        A data or index sort.
    constants : Mapping[str, TypeExpr] or None
        The resolved type of each constant sort (`Sort.constant`), by sort.

    Returns
    -------
    TypeExpr
        The program type of `Sort.value_type`: ``Int`` for an index sort;
        for a constant the type the declaring module resolved; for any
        other data sort the type it states, or else the type its
        vocabulary's literals determine, ``String`` when it declares none;
        and a nominal type named after the sort when its unstated
        vocabulary mixes value types, which computations pass along but
        cannot inspect.

    Raises
    ------
    SignatureFamilyError
        If the sort is a constant that ``constants`` does not resolve.
    """
    declared = signature.sorts[sort]
    if declared.constant is not None:
        resolved = (constants or {}).get(sort)
        if resolved is None:
            raise SignatureFamilyError(
                f"sort {sort!r} of signature {signature.name!r} holds values of "
                f"{declared.constant}, which the declaring module has not resolved"
            )
        return resolved
    value_type = declared.value_type
    if value_type is None:
        return TypeApplication(
            constructor=TypeConstructorRef(
                id=TypeId.derive("signature", signature.owner(sort), "data", sort),
                name=member_name(signature.owner(sort), sort),
            )
        )
    return {"String": STRING, "Int": INT, "Real": REAL}[value_type]


def vocabulary_refusal(signature: Signature, sort: str, value: DataLeaf) -> str | None:
    """Why a value cannot stand at a data sort, if its vocabulary excludes it.

    Parameters
    ----------
    signature : Signature
        The signature.
    sort : str
        A data sort.
    value : DataLeaf
        A value of the sort's value type.

    Returns
    -------
    str or None
        The reason, naming the sort and its vocabulary, or ``None`` when the
        sort declares no vocabulary or the vocabulary holds the value.
    """
    declared = signature.sorts[sort]
    if declared.admits(value):
        return None
    entries = ", ".join(repr(entry) for entry in declared.vocab_values)
    return (
        f"{value!r} is outside the vocabulary of data sort {sort!r} of "
        f"syntax {signature.name!r}, [{entries}]"
    )


class SignatureFamilies(ValueModel):
    """The closed QIEC families of one term signature in one module.

    Parameters
    ----------
    signature : Signature
        The signature; it must be first-order or binding, not graph shaped.
    module : str
        The name of the module that declares the families, which their
        identities derive from.
    constants : tuple of (str, TypeExpr)
        The type of each constant sort of the signature (`Sort.constant`),
        as the declaring module resolves it.
    """

    signature: Signature = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    module: str
    constants: tuple[tuple[str, TypeExpr], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    @dx.model_validator()
    def _check_shape(self) -> None:
        """Require a term signature.

        Raises
        ------
        SignatureFamilyError
            If the signature is graph shaped or has no object sort.
        """
        if self.signature.vertex_kinds_t or self.signature.edge_kinds_t:
            raise SignatureFamilyError(
                f"signature {self.signature.name!r} is graph shaped; its values are "
                "graphs, not terms of sort families"
            )
        if not any(s.kind == "object" for s in self.signature.sorts_t):
            raise SignatureFamilyError(
                f"signature {self.signature.name!r} declares no object sort"
            )

    # -- declarations ----------------------------------------------------

    def family_name(self, sort: str) -> str:
        """The family of a sort, named by the signature that declares it.

        Parameters
        ----------
        sort : str
            A sort.

        Returns
        -------
        str
            ``Sig.S`` for the declaring signature ``Sig``.
        """
        return family_name(self.signature.owner(sort), sort)

    def variable_name(self, sort: str) -> str:
        """The variable constructor of a sort's family.

        Parameters
        ----------
        sort : str
            An object sort with variables.

        Returns
        -------
        str
            ``Sig.S.var`` for the declaring signature ``Sig``.
        """
        return variable_name(self.signature.owner(sort), sort)

    def declares(self, sort: str) -> bool:
        """Whether the signature declares a sort rather than inheriting it.

        Parameters
        ----------
        sort : str
            A sort.

        Returns
        -------
        bool
            False for a sort of a signature it extends, whose family that
            signature declares.
        """
        return self.signature.owner(sort) == self.signature.name

    @cached_property
    def term_variable_sorts(self) -> tuple[str, ...]:
        """The object sorts that have variables, in sort order.

        A variable of an object sort is a term, built by the sort's
        variable constructor; one of an index sort is named only by an
        index argument.

        Returns
        -------
        tuple of str
            The sorts whose family has a variable constructor.
        """
        return tuple(
            sort
            for sort in self.signature.variable_sorts
            if self.signature.sorts[sort].kind == "object"
        )

    @cached_property
    def families(self) -> Mapping[str, FamilyDecl]:
        """The family of every object sort, keyed by sort.

        Returns
        -------
        Mapping of str to FamilyDecl
            The families, in sort order.
        """
        found: dict[str, FamilyDecl] = {}
        for sort in self.signature.sorts_t:
            if sort.kind != "object":
                continue
            name = self.family_name(sort.name)
            identity = FamilyId.owned(self.module, name, "family", name)
            members = [
                ConstructorId.declared(identity, c.member)
                for c in self.signature.constructors_t
                if c.codomain == sort.name
            ]
            if sort.name in self.term_variable_sorts:
                # The family of an extended sort is a prefix of the family of
                # the sort that extends it, so a fold of the second takes the
                # functions of a fold of the first and then the added ones.
                root = self.signature.root_sort(sort.name)
                members.insert(
                    sum(c.codomain == root for c in self.signature.constructors_t),
                    ConstructorId.declared(
                        identity,
                        self.variable_name(sort.name),
                    ),
                )
            found[sort.name] = FamilyDecl(
                id=identity,
                name=name,
                parameters=(),
                indices=(),
                constructors=tuple(members),
                closed=True,
            )
        return MappingProxyType(found)

    def type_of(self, sort: str) -> TypeApplication:
        """The QIEC type of a sort.

        Parameters
        ----------
        sort : str
            An object sort.

        Returns
        -------
        TypeApplication
            Its family, applied to nothing.

        Raises
        ------
        SignatureFamilyError
            If the sort is not an object sort.
        """
        family = self.families.get(sort)
        if family is None:
            raise SignatureFamilyError(
                f"sort {sort!r} of signature {self.signature.name!r} is not an "
                "object sort"
            )
        return TypeApplication(constructor=family.type_constructor)

    def _field_type(self, sort: str) -> TypeExpr:
        """The type of a field holding an argument of a sort.

        Parameters
        ----------
        sort : str
            The argument's sort.

        Returns
        -------
        TypeExpr
            The family for an object sort, else the value type.
        """
        if self.signature.sorts[sort].kind == "object":
            return self.type_of(sort)
        return data_value_type(self.signature, sort, dict(self.constants))

    @cached_property
    def constructors(self) -> Mapping[str, ConstructorDecl]:
        """Every constructor, keyed by its name in the families.

        Returns
        -------
        Mapping of str to ConstructorDecl
            The signature's constructors under their own names, then the
            variable constructors under ``Sig.S.var``.
        """
        found: dict[str, ConstructorDecl] = {}
        for constructor in self.signature.constructors_t:
            family = self.families[constructor.codomain]
            fields = tuple(
                FieldDef(
                    name=constructor.label(position) or f"arg{position}",
                    type=self._field_type(sort),
                )
                for position, sort in enumerate(constructor.domain)
            )
            found[constructor.name] = ConstructorDecl(
                id=ConstructorId.declared(family.id, constructor.member),
                family=family.id,
                name=constructor.member,
                telescope=(),
                fields=fields,
                result_indices=(),
            )
        for sort in self.term_variable_sorts:
            family = self.families[sort]
            name = self.variable_name(sort)
            found[name] = ConstructorDecl(
                id=ConstructorId.declared(family.id, name),
                family=family.id,
                name=name,
                telescope=(),
                fields=(FieldDef(name="index", type=INT),),
                result_indices=(),
            )
        return MappingProxyType(found)

    @cached_property
    def bindings(self) -> Mapping[ConstructorId, tuple[tuple[VariableKey, ...], ...]]:
        """For each binding constructor, the variables each field binds.

        Returns
        -------
        Mapping
            Per field, what names each bound variable, outermost first;
            an empty tuple for an unbound field.
        """
        found: dict[ConstructorId, tuple[tuple[VariableKey, ...], ...]] = {}
        for constructor in self.signature.constructors_t:
            if not constructor.binds_variables:
                continue
            found[self.constructors[constructor.name].id] = tuple(
                tuple(
                    self.constructors[self.variable_name(variable.sort)].id
                    if variable.sort in self.term_variable_sorts
                    else self.family_name(variable.sort)
                    for variable in constructor.bound_at(position)
                )
                for position in range(constructor.arity)
            )
        return MappingProxyType(found)

    @cached_property
    def vocabulary_fields(self) -> Mapping[ConstructorId, tuple[str | None, ...]]:
        """For each constructor with a field of a data sort with a vocabulary,
        that sort per field.

        Returns
        -------
        Mapping
            Per field, the data sort whose vocabulary closes it, or ``None``
            for a field no vocabulary closes; constructors without such a
            field are absent.
        """
        found: dict[ConstructorId, tuple[str | None, ...]] = {}
        for constructor in self.signature.constructors_t:
            closed = tuple(
                sort if self.signature.sorts[sort].vocab else None
                for sort in constructor.domain
            )
            if any(sort is not None for sort in closed):
                found[self.constructors[constructor.name].id] = closed
        return MappingProxyType(found)

    def field_refusal(
        self, constructor: ConstructorId, position: int, value: DataLeaf
    ) -> str | None:
        """Why a value cannot fill a constructor's field, if its vocabulary
        excludes it.

        Parameters
        ----------
        constructor : ConstructorId
            A constructor of the families.
        position : int
            The zero-based field.
        value : DataLeaf
            A value of the field's type.

        Returns
        -------
        str or None
            The reason, or ``None`` when no vocabulary closes the field or
            its vocabulary holds the value.
        """
        closed = self.vocabulary_fields.get(constructor)
        sort = None if closed is None else closed[position]
        if sort is None:
            return None
        return vocabulary_refusal(self.signature, sort, value)

    @cached_property
    def _by_id(self) -> Mapping[ConstructorId, str]:
        """The signature's name of each constructor, by identity.

        Returns
        -------
        Mapping
            The table.
        """
        return MappingProxyType({c.id: name for name, c in self.constructors.items()})

    @cached_property
    def _variable_ids(self) -> Mapping[ConstructorId, str]:
        """The variable constructors' identities with their sorts.

        Returns
        -------
        Mapping
            Identity to sort.
        """
        return MappingProxyType(
            {
                self.constructors[self.variable_name(sort)].id: sort
                for sort in self.term_variable_sorts
            }
        )

    def to_module(self) -> QiecModule:
        """The families as a standalone checked module.

        Returns
        -------
        QiecModule
            The families and constructors, nothing else.
        """
        return QiecModule(
            module=self.module,
            source_protocol=SIGNATURE_PROTOCOL,
            families=tuple(self.families.values()),
            constructors=tuple(self.constructors.values()),
        )

    @cached_property
    def registry(self) -> KernelRegistry:
        """The checked registry of the families.

        Returns
        -------
        KernelRegistry
            The registry values of the families are checked against.
        """
        return validate_module(self.to_module())

    # -- the codec -------------------------------------------------------

    def syntax(self, term: Term, sort: str) -> ConstructorValue:
        """The QIEC constructor value of a structural term.

        Parameters
        ----------
        term : Term
            The term.
        sort : str
            Its sort.

        Returns
        -------
        ConstructorValue
            The same tree over the families.

        Raises
        ------
        SignatureFamilyError
            If the term does not fit the signature.
        """
        if term.op == BOUND_VAR:
            own, index = variable_of(term)
            if own != sort:
                raise SignatureFamilyError(
                    f"a variable of sort {own!r} stands where sort {sort!r} is required"
                )
            if sort not in self.signature.variable_sorts:
                raise SignatureFamilyError(
                    f"sort {sort!r} has no variables, but the term is a variable"
                )
            declared = self.constructors[self.variable_name(sort)]
            return ConstructorValue(
                constructor=declared.id,
                static_arguments=(),
                fields=(LiteralValue(value=index, type=INT),),
                result_type=self.type_of(sort),
            )
        constructor = self.signature.constructors.get(term.op)
        if constructor is None or constructor.codomain != sort:
            raise SignatureFamilyError(
                f"{term.op!r} is not a constructor of sort {sort!r} in signature "
                f"{self.signature.name!r}"
            )
        if len(term.args) != constructor.arity:
            raise SignatureFamilyError(
                f"{term.op!r} takes {constructor.arity} arguments, got {len(term.args)}"
            )
        fields: list[Value] = []
        for argument, argument_sort in zip(term.args, constructor.domain, strict=True):
            fields.append(self._field_syntax(argument, argument_sort))
        return ConstructorValue(
            constructor=self.constructors[term.op].id,
            static_arguments=(),
            fields=tuple(fields),
            result_type=self.type_of(sort),
        )

    def _field_syntax(self, argument: TermArg, sort: str) -> Value:
        """The QIEC value of one argument.

        Parameters
        ----------
        argument : TermArg
            The argument.
        sort : str
            Its sort.

        Returns
        -------
        Value
            A constructor value or a literal.

        Raises
        ------
        SignatureFamilyError
            If the argument's kind does not match its sort.
        """
        kind = self.signature.sorts[sort].kind
        if kind == "object":
            if not isinstance(argument, Term):
                raise SignatureFamilyError(f"sort {sort!r} takes a term")
            return self.syntax(argument, sort)
        if isinstance(argument, Term):
            raise SignatureFamilyError(f"sort {sort!r} takes a value, not a term")
        self._refuse_constant(sort)
        value_type = data_value_type(self.signature, sort)
        if value_type == STRING and not isinstance(argument, str):
            raise SignatureFamilyError(f"data sort {sort!r} holds strings")
        if value_type == INT and (
            not isinstance(argument, int) or isinstance(argument, bool)
        ):
            raise SignatureFamilyError(f"sort {sort!r} holds integers")
        if value_type == REAL and not isinstance(argument, float | int):
            raise SignatureFamilyError(f"data sort {sort!r} holds reals")
        refusal = vocabulary_refusal(self.signature, sort, argument)
        if refusal is not None:
            raise SignatureFamilyError(refusal)
        return LiteralValue(value=argument, type=value_type)

    def _refuse_constant(self, sort: str) -> None:
        """Refuse a constant sort at the host boundary.

        A structural `Term` holds a Python scalar at a data position, which
        is what an encoder embeds and a decoder samples; a value of a
        constant's declared type has no such form.

        Parameters
        ----------
        sort : str
            A data sort.

        Raises
        ------
        SignatureFamilyError
            If the sort is a constant.
        """
        constant = self.signature.sorts[sort].constant
        if constant is not None:
            raise SignatureFamilyError(
                f"sort {sort!r} of signature {self.signature.name!r} holds values "
                f"of {constant}; a structural term holds Int, String or Real "
                "values at a data position, so it has no term form"
            )

    def value(self, term: Term, sort: str) -> RuntimeConstructor:
        """The runtime value of a structural term, as the machine holds it.

        Parameters
        ----------
        term : Term
            The term.
        sort : str
            Its sort.

        Returns
        -------
        RuntimeConstructor
            The evaluated constructor tree.
        """
        result = Evaluator().evaluate(Return(value=self.syntax(term, sort)))
        assert isinstance(result, RuntimeConstructor)
        return result

    def term(self, value: RuntimeConstructor, sort: str | None = None) -> Term:
        """The structural term of a runtime value, checked against the families.

        Parameters
        ----------
        value : RuntimeConstructor
            A value of one of the families.
        sort : str or None
            The sort the value must have; its own type's sort when omitted.

        Returns
        -------
        Term
            The same tree.

        Raises
        ------
        SignatureFamilyError
            If a constructor does not belong to the families, a node has
            another sort than its position requires, or a field has the
            wrong kind of value.
        """
        if sort is None:
            found = self.sort_of_type(value.result_type)
            if found is None:
                raise SignatureFamilyError(
                    f"a value is not of a family of signature {self.signature.name!r}"
                )
            sort = found
        if value.constructor in self._variable_ids:
            if self._variable_ids[value.constructor] != sort:
                raise SignatureFamilyError(
                    f"a variable of sort {self._variable_ids[value.constructor]!r} "
                    f"stands where sort {sort!r} is required"
                )
            (index,) = value.fields
            return bound_var(sort, host_index(index, "a variable's index"))
        name = self._by_id.get(value.constructor)
        if name is None:
            raise SignatureFamilyError(
                f"a value's constructor is not one of signature "
                f"{self.signature.name!r}'s"
            )
        constructor = self.signature.constructor(name)
        if constructor.codomain != sort:
            raise SignatureFamilyError(
                f"constructor {constructor.member!r} of sort {constructor.codomain!r} "
                f"stands where sort {sort!r} is required"
            )
        if len(value.fields) != constructor.arity:
            raise SignatureFamilyError(
                f"constructor {constructor.member!r} has {len(value.fields)} fields, "
                f"declared {constructor.arity}"
            )
        arguments: list[TermArg] = []
        for field, field_sort in zip(value.fields, constructor.domain, strict=True):
            kind = self.signature.sorts[field_sort].kind
            if kind == "object":
                if not isinstance(field, RuntimeConstructor):
                    raise SignatureFamilyError(
                        f"a field of sort {field_sort!r} is not a term"
                    )
                arguments.append(self.term(field, field_sort))
                continue
            self._refuse_constant(field_sort)
            value_type = data_value_type(self.signature, field_sort)
            host: DataLeaf
            if value_type == STRING:
                if not isinstance(field, str):
                    raise SignatureFamilyError(
                        f"a field of sort {field_sort!r} is not a string"
                    )
                host = field
            elif value_type == INT:
                if isinstance(field, RuntimeConstructor):
                    raise SignatureFamilyError(
                        f"a field of sort {field_sort!r} is not an integer"
                    )
                host = host_index(field, f"a field of sort {field_sort!r}")
            elif isinstance(field, torch.Tensor):
                host = host_real(field, f"a field of sort {field_sort!r}")
            elif isinstance(field, float | int | str) and not isinstance(field, bool):
                host = field
            else:
                raise SignatureFamilyError(
                    f"a field of sort {field_sort!r} holds {type(field).__name__}"
                )
            refusal = vocabulary_refusal(self.signature, field_sort, host)
            if refusal is not None:
                raise SignatureFamilyError(refusal)
            arguments.append(host)
        return Term(op=name, args=tuple(arguments))

    def sort_of_type(self, type_: TypeExpr) -> str | None:
        """The sort whose family a type is, if any.

        Parameters
        ----------
        type_ : TypeExpr
            A type.

        Returns
        -------
        str or None
            The sort, or ``None`` when the type is not one of the families.
        """
        for sort, family in self.families.items():
            if type_ == TypeApplication(constructor=family.type_constructor):
                return sort
        return None


@lru_cache(maxsize=256)
def signature_families(
    signature: Signature,
    module: str,
    constants: tuple[tuple[str, TypeExpr], ...] = (),
) -> SignatureFamilies:
    """The families of a signature in a module, built once.

    Parameters
    ----------
    signature : Signature
        The signature.
    module : str
        The declaring module's name.
    constants : tuple of (str, TypeExpr)
        The resolved type of each constant sort.

    Returns
    -------
    SignatureFamilies
        The families.
    """
    return SignatureFamilies(signature=signature, module=module, constants=constants)


__all__ = [
    "SIGNATURE_PROTOCOL",
    "VARIABLE_MEMBER",
    "SignatureFamilies",
    "SignatureFamilyError",
    "family_name",
    "signature_families",
    "variable_name",
    "vocabulary_refusal",
]
