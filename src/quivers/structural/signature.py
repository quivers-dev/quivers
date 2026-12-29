"""Signatures: typed multi-sorted second-order algebras.

A `Signature` is the runtime form of a ``syntax`` declaration. It
carries the sort table, the constructor table, and, for graph-shaped
signatures, the vertex and edge kind tables. Each argument of a
constructor has a binding arity: the variables, of declared sorts, that
are in scope in that argument and nowhere else. ``Let : Term, (x :
Term).Term -> Term`` binds one variable in its second argument only.

Terms over a signature are first-class Python values (`Term`
instances): each carries the constructor name and its positional
arguments. Variables are de Bruijn indices, one numbering for each sort:
``BoundVar(S, i)`` refers to the ``i``-th enclosing bound variable of sort
``S``, counting from the innermost, and a binder of another sort does not
count [@stark2019autosubst]. Bound variable names are display names, so alpha-equivalent terms are
equal terms. The generated operations on terms (renaming, substitution,
instantiation, free variables, equality, hashing, ordering, printing,
and folds) are in `quivers.structural.binding`.

All structured value types in this module are didactic
`didactic.api.Model` records, matching the quivers
convention for schema-bearing data. Recursive term arguments and scope
entries use opaque value fields to preserve nested storage. Runtime
embeddings use opaque identity fields to preserve tensors and autograd.
`quivers._values.ValueModel` includes these fields in equality, hashing,
copying, and pickling.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from functools import cached_property
from types import MappingProxyType
from typing import Literal

import didactic.api as dx
import torch

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel

type DataLeaf = str | int | float | bytes | bool
"""A raw value at a data-sorted argument position of a `Term`.

Values outside this union are rejected at runtime with a typed
error rather than coerced.
"""

type TermArg = Term | DataLeaf | int
"""A positional argument of a `Term`: a subterm at an object
position, a `DataLeaf` at a data position, or an ``int`` at an index
position, the index of a variable among those of the position's sort."""

type Variable = tuple[str, int]
"""A variable in a context: its sort, and its de Bruijn index among the
variables of that sort."""

type SortKind = Literal["object", "index", "data"]
"""The kinds of sort a `Signature` can declare."""

type DataValueType = Literal["Int", "String", "Real"]
"""The value types a data sort may state, by their program type names."""

DATA_VALUE_TYPES: tuple[DataValueType, ...] = ("Int", "String", "Real")
"""Every `DataValueType`, in the order diagnostics list them."""

_LITERAL_TYPES: Mapping[str, DataValueType] = MappingProxyType(
    {"integer": "Int", "string": "String", "float": "Real"}
)
"""The value type each kind of vocabulary literal determines."""


def vocabulary_conflict(
    stated: DataValueType, vocab: tuple[SortVocabEntry, ...]
) -> SortVocabEntry | None:
    """The first vocabulary entry that is no value of a stated type.

    Parameters
    ----------
    stated : DataValueType
        The value type a data sort states.
    vocab : tuple of SortVocabEntry
        Its vocabulary, with every entry of a ``Real`` sort stored as a
        float.

    Returns
    -------
    SortVocabEntry or None
        The first entry of another value type, or ``None`` when every
        entry is a value of ``stated``.
    """
    return next(
        (entry for entry in vocab if _LITERAL_TYPES[entry.kind] != stated), None
    )


# ---------------------------------------------------------------------------
# Sort, constructor, binder, edge specs (all schema-bearing)
# ---------------------------------------------------------------------------


class SortVocabEntry(dx.Model):
    """One closed-vocabulary entry on a data sort.

    Each entry is a tagged Python value: ``kind`` is the leaf
    type (``"string" | "integer" | "float"``), ``value`` is the
    decoded Python value (``str``, ``int``, or ``float``).

    Parameters
    ----------
    kind : str
        The leaf type.
    value : DataLeaf
        The decoded value.
    """

    kind: Literal["string", "integer", "float"]
    value: DataLeaf


class Sort(dx.Model):
    """A sort declaration: name, kind, optional dim, optional
    closed vocabulary, optional stated value type.

    A data sort may carry a ``vocab`` tuple of `SortVocabEntry` records,
    which closes the values its arguments take, and a ``stated_type``,
    the type of those values. Object and index sorts carry neither.

    A data sort whose values are of a declared type, a family or an
    applied type with decidable equality, or a sort of another syntax, is
    a constant of the signature: ``constant`` is the type as the source
    writes it, which the module the signature is declared in resolves.
    The signature's operations treat a value of a constant as an opaque
    leaf that its type's equality compares, and its own binders never
    reach the variables a value of another syntax's sort may contain.

    Parameters
    ----------
    name : str
        The sort's name.
    kind : SortKind
        ``"object"``, ``"index"`` or ``"data"``.
    dim : int or None
        The embedding dimension, if declared.
    vocab : tuple of SortVocabEntry
        The closed vocabulary of a data sort.
    stated_type : DataValueType or None
        The value type a data sort states, if it states one.
    constant : str or None
        The written declared type of a constant data sort, if it is one.
    extends : str or None
        The inherited sort whose constructors an object sort copies, if it
        extends one.
    """

    name: str
    kind: SortKind
    dim: int | None = None
    vocab: tuple[SortVocabEntry, ...] = ()
    stated_type: DataValueType | None = None
    constant: str | None = None
    extends: str | None = None

    @dx.model_validator()
    def _validate_values(self) -> None:
        """Reject a value type or vocabulary the sort cannot carry.

        Raises
        ------
        ValueError
            If an object or index sort states a value type or declares a
            vocabulary, a vocabulary entry is no value of the stated type,
            or a constant states a scalar type or a vocabulary as well.
        """
        if self.kind != "data" and (
            self.vocab or self.stated_type is not None or self.constant is not None
        ):
            raise ValueError(
                f"sort {self.name!r} of kind {self.kind!r} has no value type "
                "or vocabulary; only a data sort does"
            )
        if self.constant is not None and (self.stated_type is not None or self.vocab):
            raise ValueError(
                f"sort {self.name!r} holds values of {self.constant}; a "
                "vocabulary lists literal values of Int, String or Real, and a "
                "sort states one value type"
            )
        if self.stated_type is not None:
            conflict = vocabulary_conflict(self.stated_type, self.vocab)
            if conflict is not None:
                raise ValueError(
                    f"sort {self.name!r} holds {self.stated_type} values; its "
                    f"vocabulary entry {conflict.value!r} is no {self.stated_type}"
                )

    @property
    def vocab_values(self) -> tuple[DataLeaf, ...]:
        """The decoded Python values in declaration order.

        Returns
        -------
        tuple of DataLeaf
            The values.
        """
        return tuple(e.value for e in self.vocab)

    @property
    def value_type(self) -> DataValueType | None:
        """The type of the values the sort's arguments hold.

        Returns
        -------
        DataValueType or None
            ``Int`` for an index sort; for a data sort the type it states,
            or else the type its vocabulary's literals determine, ``String``
            when it declares none; ``None`` for an object sort and for a
            data sort whose unstated vocabulary mixes literal types, whose
            values have no program type to inspect them by, and for a
            constant, whose type is the declared `constant`.
        """
        if self.kind == "index":
            return "Int"
        if self.kind == "object" or self.constant is not None:
            return None
        if self.stated_type is not None:
            return self.stated_type
        determined: set[DataValueType] = {
            _LITERAL_TYPES[entry.kind] for entry in self.vocab
        }
        if not determined:
            return "String"
        if len(determined) > 1:
            return None
        return determined.pop()

    def admits(self, value: DataLeaf) -> bool:
        """Whether a value lies in the sort's vocabulary.

        Parameters
        ----------
        value : DataLeaf
            A value of the sort's value type.

        Returns
        -------
        bool
            True when the sort declares no vocabulary, or the value equals
            an entry of the same Python type, an integer at a ``Real`` sort
            read as its float; a Boolean never equals an integer entry.
        """
        if not self.vocab:
            return True
        if (
            self.value_type == "Real"
            and isinstance(value, int)
            and not isinstance(value, bool)
        ):
            value = float(value)
        return any(
            type(entry.value) is type(value) and entry.value == value
            for entry in self.vocab
        )


class BoundVariable(dx.Model):
    """A variable an argument of a constructor binds.

    The variable is in scope in exactly the argument that binds it. Its
    name is used for display only: terms refer to it by de Bruijn index,
    so two terms that differ only in the names of their bound variables
    are the same term.

    ``annotation`` is the position of an unbound argument of the same
    constructor, before the binding argument, whose value annotates the
    variable (a type annotation, for instance). The encoder and decoder
    initialize the variable from it; substitution and equality ignore it.

    Parameters
    ----------
    name : str
        The display name.
    sort : str
        The variable's sort, an object sort of the signature.
    annotation : int or None
        The position of the annotating argument, if any.
    """

    name: str
    sort: str
    annotation: int | None = None


class Constructor(dx.Model):
    """A typed constructor symbol with a binding arity per argument.

    A first-order constructor declares only ``domain``. A constructor
    with binding also declares ``scopes``, one tuple of bound variables
    per argument position, so ``Let : Term, (x : Term).Term -> Term``
    has the scopes ``((), (x,))``: its second argument is in the scope
    of one new variable of sort ``Term`` and its first is not. The last
    variable of a scope is the innermost, de Bruijn index 0, inside the
    argument. This is the second-order binding signature of Fiore,
    Plotkin, and Turi.

    Parameters
    ----------
    name : str
        The constructor's name.
    domain : tuple of str
        The sort of each argument, in order.
    codomain : str
        The sort it produces.
    scopes : tuple of tuple of BoundVariable
        Empty, or the variables each argument binds, one entry per
        argument.
    labels : tuple of str
        Empty, or a display label per argument, ``""`` where none is
        given; an annotation names its argument by label in source.
    copies : str
        Empty, or the name of the inherited constructor this one is the
        copy of. The two have one name in a program, where the sort tells
        them apart, and ``name`` is the copy's own name in the signature.

    Raises
    ------
    didactic.api.ValidationError
        If ``scopes`` or ``labels`` do not have one entry per argument,
        or an annotation does not name an earlier unbound argument.
    """

    name: str
    domain: tuple[str, ...] = ()
    codomain: str = ""
    scopes: tuple[tuple[BoundVariable, ...], ...] = ()
    labels: tuple[str, ...] = ()
    copies: str = ""

    @property
    def member(self) -> str:
        """The name of the constructor of the sort's family.

        Returns
        -------
        str
            The inherited constructor's name for a copy, and its own name
            otherwise.
        """
        return self.copies or self.name

    @dx.model_validator()
    def _check_arities(self) -> None:
        """Require one scope and label per argument and sound annotations.

        Raises
        ------
        ValueError
            If the tables have the wrong length, an annotation does not
            name an earlier argument that binds nothing, or a scope binds
            one name twice.
        """
        if self.scopes and len(self.scopes) != len(self.domain):
            raise ValueError(
                f"constructor {self.name!r}: {len(self.scopes)} scopes for "
                f"{len(self.domain)} arguments"
            )
        if self.labels and len(self.labels) != len(self.domain):
            raise ValueError(
                f"constructor {self.name!r}: {len(self.labels)} labels for "
                f"{len(self.domain)} arguments"
            )
        for position, scope in enumerate(self.scopes):
            names = [variable.name for variable in scope]
            if len(set(names)) != len(names):
                raise ValueError(
                    f"constructor {self.name!r}: argument {position} binds a name twice"
                )
            for variable in scope:
                annotation = variable.annotation
                if annotation is None:
                    continue
                if not 0 <= annotation < position or self.scopes[annotation]:
                    raise ValueError(
                        f"constructor {self.name!r}: the annotation of "
                        f"{variable.name!r} must be an earlier argument that "
                        "binds nothing"
                    )

    @property
    def arity(self) -> int:
        """The number of arguments the constructor takes.

        Returns
        -------
        int
            The arity.
        """
        return len(self.domain)

    def bound_at(self, position: int) -> tuple[BoundVariable, ...]:
        """The variables an argument binds.

        Parameters
        ----------
        position : int
            The argument position.

        Returns
        -------
        tuple of BoundVariable
            Its scope, outermost first; empty for an unbound argument.
        """
        return self.scopes[position] if self.scopes else ()

    @property
    def binding_arity(self) -> tuple[int, ...]:
        """How many variables each argument binds.

        Returns
        -------
        tuple of int
            One count per argument, zero for an unbound argument.
        """
        return tuple(len(self.bound_at(i)) for i in range(self.arity))

    @property
    def binds_variables(self) -> bool:
        """Whether some argument binds a variable.

        Returns
        -------
        bool
            ``True`` for a binding constructor.
        """
        return any(self.scopes)

    def arity_text(self) -> str:
        """The constructor's type as source writes it.

        Returns
        -------
        str
            ``A, (x : S).B -> C``, with a labeled argument as
            ``(label : A)`` and an annotation as ``x : S : label``.
        """
        parts: list[str] = []
        for position, sort in enumerate(self.domain):
            scope = self.bound_at(position)
            if scope:
                variables = ", ".join(
                    f"{v.name} : {v.sort}"
                    + (
                        f" : {self.label(v.annotation)}"
                        if v.annotation is not None
                        else ""
                    )
                    for v in scope
                )
                parts.append(f"({variables}).{sort}")
            elif self.label(position):
                parts.append(f"({self.label(position)} : {sort})")
            else:
                parts.append(sort)
        return f"{', '.join(parts)} -> {self.codomain}".lstrip()

    def label(self, position: int) -> str:
        """The display label of an argument.

        Parameters
        ----------
        position : int
            The argument position.

        Returns
        -------
        str
            Its label, or ``""`` when it has none.
        """
        return self.labels[position] if self.labels else ""


class VertexKind(dx.Model):
    """A vertex kind in a graph-shaped signature.

    Parameters
    ----------
    name : str
        The kind's name.
    kind : SortKind
        The kind of its values.
    dim : int or None
        The embedding dimension, if declared.
    """

    name: str
    kind: SortKind
    dim: int | None = None


class EdgeKind(dx.Model):
    """An edge kind in a graph-shaped signature.

    Parameters
    ----------
    name : str
        The kind's name.
    src : str
        The vertex kind it leaves.
    tgt : str
        The vertex kind it enters.
    directed : bool
        Whether it is directed.
    """

    name: str
    src: str
    tgt: str
    directed: bool = True


# ---------------------------------------------------------------------------
# Signature (whole-algebra record)
# ---------------------------------------------------------------------------


class InheritedSort(dx.Model):
    """A sort a signature has from one it extends.

    Parameters
    ----------
    sort : str
        The sort.
    owner : str
        The name of the signature that declares it.
    """

    sort: str
    owner: str


class Signature(dx.Model):
    """A multi-sorted second-order signature, or a graph signature.

    Sort, constructor, vertex_kind and edge_kind tables are represented
    as tuples of records (rather than dicts) so the enclosing `dx.Model`
    keeps a schema-bearing layout. The runtime exposes name-keyed tables
    (`sorts`, `constructors`, ...) on top of those tuples, each built
    once per signature, and every lookup through them takes constant
    time. A constructor's arguments may bind variables (see
    `Constructor`), so one table holds both first-order and binding
    constructors.

    Parameters
    ----------
    name : str
        The signature's name.
    params : tuple of str
        Its parameters.
    sorts_t : tuple of Sort
        Its sorts.
    constructors_t : tuple of Constructor
        Its constructors.
    vertex_kinds_t : tuple of VertexKind
        Its vertex kinds, for a graph signature.
    edge_kinds_t : tuple of EdgeKind
        Its edge kinds, for a graph signature.
    inherited : tuple of InheritedSort
        The sorts it has from the signatures it extends.
    """

    name: str
    params: tuple[str, ...] = ()
    sorts_t: tuple[Sort, ...] = ()
    constructors_t: tuple[Constructor, ...] = ()
    vertex_kinds_t: tuple[VertexKind, ...] = ()
    edge_kinds_t: tuple[EdgeKind, ...] = ()
    inherited: tuple[InheritedSort, ...] = ()

    # ---- the declarations it extends ----

    @cached_property
    def _owners(self) -> Mapping[str, str]:
        """The signature that declares each inherited sort.

        Returns
        -------
        Mapping[str, str]
            A read-only table, built once.
        """
        return MappingProxyType({item.sort: item.owner for item in self.inherited})

    def root_sort(self, sort: str) -> str:
        """The sort at the start of the chain of extensions a sort ends.

        Parameters
        ----------
        sort : str
            A sort.

        Returns
        -------
        str
            The sort itself when it extends none.
        """
        extended = self.sorts[sort].extends
        return sort if extended is None else self.root_sort(extended)

    def owner(self, sort: str) -> str:
        """The signature that declares a sort.

        Terms of an inherited sort are terms of the signature that declares
        it, so the pair of the owner and the sort identifies the sort across
        signatures.

        Parameters
        ----------
        sort : str
            A sort of the signature.

        Returns
        -------
        str
            The name of the signature that declares it, this one's own when
            it does not inherit the sort.
        """
        return self._owners.get(sort, self.name)

    # ---- dict-like lookups ----
    #
    # Each table is built once per signature, on first use, and shared by
    # every later lookup, so a fold of a term costs its size and not its
    # size times the size of the signature. A signature is immutable, so a
    # table cannot go stale.

    @cached_property
    def sorts(self) -> Mapping[str, Sort]:
        """The sort declarations keyed by sort name.

        Returns
        -------
        Mapping[str, Sort]
            A read-only table, built once.
        """
        return MappingProxyType({s.name: s for s in self.sorts_t})

    @cached_property
    def constructors(self) -> Mapping[str, Constructor]:
        """The constructor declarations keyed by constructor name.

        Returns
        -------
        Mapping[str, Constructor]
            A read-only table, built once.
        """
        return MappingProxyType({c.name: c for c in self.constructors_t})

    @cached_property
    def vertex_kinds(self) -> Mapping[str, VertexKind]:
        """The graph vertex kinds keyed by kind name.

        Returns
        -------
        Mapping[str, VertexKind]
            A read-only table, built once.
        """
        return MappingProxyType({v.name: v for v in self.vertex_kinds_t})

    @cached_property
    def edge_kinds(self) -> Mapping[str, EdgeKind]:
        """The graph edge kinds keyed by kind name.

        Returns
        -------
        Mapping[str, EdgeKind]
            A read-only table, built once.
        """
        return MappingProxyType({e.name: e for e in self.edge_kinds_t})

    @cached_property
    def variable_sorts(self) -> tuple[str, ...]:
        """The sorts that have variables, in sort order.

        Returns
        -------
        tuple of str
            The index sorts, whose arguments name variables, and the
            object sorts some argument binds a variable of; a term of any
            other sort is never a variable.
        """
        bound = {
            variable.sort
            for constructor in self.constructors_t
            for scope in constructor.scopes
            for variable in scope
        }
        return tuple(
            sort.name
            for sort in self.sorts_t
            if sort.kind == "index" or sort.name in bound
        )

    # ---- shape queries ----

    def is_inductive(self) -> bool:
        """Whether the signature declares any constructor.

        Returns
        -------
        bool
            ``True`` when terms over the signature are inductive.
        """
        return bool(self.constructors_t)

    def is_graph(self) -> bool:
        """Whether the signature declares both vertex and edge kinds.

        Returns
        -------
        bool
            ``True`` when the signature is graph-shaped.
        """
        return bool(self.vertex_kinds_t) and bool(self.edge_kinds_t)

    def is_first_order(self) -> bool:
        """Whether no constructor binds a variable.

        Returns
        -------
        bool
            ``True`` when every argument of every constructor is unbound.
        """
        return not any(c.binds_variables for c in self.constructors_t)

    def all_ops(self) -> Iterable[str]:
        """Iterate over every operation name of the signature.

        Yields
        ------
        str
            Each constructor name in declaration order.
        """
        for c in self.constructors_t:
            yield c.name

    def constructor(self, op: str) -> Constructor:
        """Return a constructor by name.

        Parameters
        ----------
        op : str
            The constructor name.

        Returns
        -------
        Constructor
            Its declaration.

        Raises
        ------
        KeyError
            If no constructor of that name is declared.
        """
        constructor = self.constructors.get(op)
        if constructor is None:
            raise KeyError(f"signature {self.name!r}: op {op!r} is not a constructor")
        return constructor

    def codomain_of(self, op: str) -> str:
        """Return the codomain sort of a constructor.

        Parameters
        ----------
        op : str
            The constructor name.

        Returns
        -------
        str
            The name of the sort the operation produces.

        Raises
        ------
        KeyError
            If ``op`` is not a constructor.
        """
        return self.constructor(op).codomain

    def domain_of(self, op: str) -> tuple[str, ...]:
        """Return the positional argument sorts of a constructor.

        Parameters
        ----------
        op : str
            The constructor name.

        Returns
        -------
        tuple[str, ...]
            The sort of each positional argument.

        Raises
        ------
        KeyError
            If ``op`` is not a constructor.
        """
        return self.constructor(op).domain

    def binds_variables(self, op: str) -> bool:
        """Whether some argument of a constructor binds a variable.

        Parameters
        ----------
        op : str
            The operation name.

        Returns
        -------
        bool
            ``True`` for a declared binding constructor.
        """
        constructor = self.constructors.get(op)
        return constructor is not None and constructor.binds_variables

    def sort_dim(self, sort: str) -> int | None:
        """Return the declared embedding dimension of a sort or vertex kind.

        Parameters
        ----------
        sort : str
            The sort or vertex-kind name.

        Returns
        -------
        int or None
            The declared dimension, or ``None`` when the name is not
            declared or declares no dimension.
        """
        declared = self.sorts.get(sort)
        if declared is not None:
            return declared.dim
        vertex = self.vertex_kinds.get(sort)
        if vertex is not None:
            return vertex.dim
        return None

    def neural_refusal(self, role: Literal["encoder", "decoder"]) -> str | None:
        """Why a neural encoder or decoder cannot read or write this signature's terms.

        A neural component embeds a data leaf by its Int, String or Real
        value, through the sort's vocabulary; a constant holds values of a
        declared type, which have neither, so a signature any of whose
        constructors takes a constant has no neural component.

        Parameters
        ----------
        role : {"encoder", "decoder"}
            The component, as the reason names it.

        Returns
        -------
        str or None
            The reason, naming the first constructor that takes a constant,
            or ``None`` when no constructor takes one.
        """
        article = "an" if role == "encoder" else "a"
        for constructor in self.constructors_t:
            for sort in constructor.domain:
                constant = self.sorts[sort].constant
                if constant is not None:
                    return (
                        f"syntax {self.name!r} has constructor {constructor.name!r} "
                        f"holding values of {constant}; {article} {role} embeds a "
                        "data leaf by its Int, String or Real value, and a value "
                        f"of {constant} has none"
                    )
        return None


# ---------------------------------------------------------------------------
# Term representation
# ---------------------------------------------------------------------------


BOUND_VAR = "BoundVar"
"""The operator of a de Bruijn variable, reserved in every signature."""

_DATA_LEAF_TYPES: tuple[type, ...] = (str, int, float, bytes, bool)
"""The Python types admitted as non-`Term` arguments of a `Term`."""


class Term(ValueModel):
    """A closed term over a signature.

    ``op`` is the constructor name, the binder name, or the
    framework-reserved ``"BoundVar"`` for a de-Bruijn variable
    reference.

    ``args`` are positional children. Object positions carry a
    `Term`; data positions carry a `DataLeaf` raw
    value; index positions carry an ``int``. ``args``
    is held opaque (its element type is the open union
    `TermArg`, which didactic cannot encode because one of its arms
    is `Term` itself); construction checks that ``args`` is a tuple
    whose elements are `Term` or `DataLeaf` values, and the encoder /
    decoder enforce sort agreement at use time.

    ``args`` compares by value, so equality and hashing are
    structural (see `quivers._values.ValueModel`): two terms are equal
    exactly when their operators agree and their arguments agree
    position by position, recursively, so terms that differ in a data
    leaf, a nested subterm, a binder, or a de-Bruijn index are
    distinct. Data leaves compare by type as well as value, so ``1``,
    ``1.0``, and ``True`` at the same position are three different
    terms. Both operations walk the term with an explicit stack, so
    deep terms (long ``Cons`` lists) do not exhaust the interpreter's
    recursion limit; a term's hash is computed once and cached, and
    copies and pickles keep ``args``.

    No wrapping such as ``Term("Data", …)`` is used at any
    position; raw values appear directly at data positions.

    Parameters
    ----------
    op : str
        The constructor, binder, or ``"BoundVar"``.
    args : tuple of TermArg
        The positional children.
    """

    op: str
    args: tuple = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _check_args(self) -> None:
        """Reject arguments outside the `TermArg` union.

        Raises
        ------
        TypeError
            If ``args`` is not a tuple, or if one of its elements is
            neither a `Term` nor a `DataLeaf`.
        """
        if not isinstance(self.args, tuple):
            raise TypeError(
                f"Term {self.op!r}: args must be a tuple, got {type(self.args).__name__}"
            )
        for position, arg in enumerate(self.args):
            if not isinstance(arg, Term) and not isinstance(arg, _DATA_LEAF_TYPES):
                raise TypeError(
                    f"Term {self.op!r}: argument {position} must be a Term or a "
                    f"data leaf (str, int, float, bytes, bool), got "
                    f"{type(arg).__name__}"
                )

    def __repr__(self) -> str:  # pragma: no cover - debug helper
        """The term written as ``op(arg, ...)``.

        Returns
        -------
        str
            The text.
        """
        if not self.args:
            return self.op
        inside = ", ".join(repr(a) for a in self.args)
        return f"{self.op}({inside})"

    def to_tuple(self) -> tuple:
        """A serialisable form matching the agenda's item-tuple
        convention: ``(op, *args_serialised)``. Children that are
        `Term`s are recursively serialised; data leaves and
        indices pass through.

        Returns
        -------
        tuple
            The nested tuple ``(op, *args_serialised)``.
        """
        out: list = [self.op]
        for a in self.args:
            if isinstance(a, Term):
                out.append(a.to_tuple())
            else:
                out.append(a)
        return tuple(out)


def bound_var(sort: str, index: int) -> Term:
    """A de-Bruijn variable reference.

    Parameters
    ----------
    sort : str
        The variable's sort.
    index : int
        Its de-Bruijn index among the variables of that sort: 0 refers to
        the innermost one. A negative index names no variable of any
        context, so the term is out of scope wherever it stands.

    Returns
    -------
    Term
        The term ``BoundVar(sort, index)``.

    Raises
    ------
    TypeError
        If ``sort`` is not a string or ``index`` is not an ``int``.
    """
    if not isinstance(sort, str):
        raise TypeError(f"bound_var requires a sort's name, got {sort!r}")
    if not isinstance(index, int) or isinstance(index, bool):
        raise TypeError(f"bound_var requires an int, got {index!r}")
    return Term(op=BOUND_VAR, args=(sort, index))


def variable_of(term: Term) -> Variable:
    """The variable a ``BoundVar`` term names.

    Parameters
    ----------
    term : Term
        The term.

    Returns
    -------
    tuple of str and int
        Its sort and its index among the variables of that sort. A
        negative index names no variable of any context.

    Raises
    ------
    ValueError
        If the term is not a well-formed variable.
    """
    if term.op != BOUND_VAR or len(term.args) != 2:
        raise ValueError(f"{term!r} is not a variable with its sort and index")
    sort, index = term.args
    if (
        not isinstance(sort, str)
        or not isinstance(index, int)
        or isinstance(index, bool)
    ):
        raise ValueError(f"{term!r} is not a variable with its sort and index")
    return sort, index


def make_term(op: str, *args) -> Term:
    """Construct a term over a signature.

    Each ``arg`` must be a `Term`, a `DataLeaf` raw
    value, or a non-negative int (for index-sorted positions). The
    encoder / decoder runtime validate sort agreement at use
    time.

    Parameters
    ----------
    op : str
        The constructor or binder name.
    *args : TermArg
        The positional children.

    Returns
    -------
    Term
        The term ``op(*args)``.

    Raises
    ------
    TypeError
        If ``op`` is not a string.
    didactic.api.ValidationError
        If an argument is neither a `Term` nor a `DataLeaf`.
    """
    if not isinstance(op, str):
        raise TypeError(f"make_term requires a string op, got {type(op).__name__}")
    return Term(op=op, args=tuple(args))


# ---------------------------------------------------------------------------
# de-Bruijn context
# ---------------------------------------------------------------------------


class ContextEntry(ValueModel):
    """One scope entry on the binder stack.

    ``embedding`` is a runtime tensor; ``type_term`` is the binder's
    annotation term captured at scope-extension time. Tensor identity
    participates in equality and hashing, preserving live autograd state.

    Parameters
    ----------
    var_sort : str
        The sort of the bound variable.
    embedding : torch.Tensor
        Its embedding.
    type_term : Term or None
        The binder's annotation of it, if any.
    """

    var_sort: str
    embedding: torch.Tensor = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    type_term: Term | None = dx.field(default=None, opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _check_runtime_fields(self) -> None:
        """Require a tensor embedding and an optional annotation term.

        Raises
        ------
        TypeError
            If an opaque field has an incompatible runtime type.
        """
        if not isinstance(self.embedding, torch.Tensor):
            raise TypeError("ContextEntry.embedding must be a torch.Tensor")
        if self.type_term is not None and not isinstance(self.type_term, Term):
            raise TypeError("ContextEntry.type_term must be a Term or None")


class Context(ValueModel):
    """The de-Bruijn scope context threaded through encoder and
    decoder runtimes.

    Position 0 is the most recently bound variable; lookup ``var(S, i)``
    returns the i-th entry of sort ``S`` from the top.

    Parameters
    ----------
    entries : tuple of ContextEntry
        The entries, innermost first.
    """

    entries: tuple[ContextEntry, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    @dx.model_validator()
    def _check_entries(self) -> None:
        """Require an immutable tuple of scope entries.

        Raises
        ------
        TypeError
            If entries are not a tuple of ContextEntry models.
        """
        if not isinstance(self.entries, tuple) or not all(
            isinstance(entry, ContextEntry) for entry in self.entries
        ):
            raise TypeError("Context.entries must be a tuple of ContextEntry models")

    def push(
        self,
        var_sort: str,
        embedding: torch.Tensor,
        type_term: Term | None = None,
    ) -> "Context":
        """Return the context extended by one innermost bound variable.

        Parameters
        ----------
        var_sort : str
            The sort of the new variable.
        embedding : torch.Tensor
            The variable's embedding.
        type_term : Term or None
            The binder's annotation term for the variable, if any.

        Returns
        -------
        Context
            A new context whose variable 0 of the sort is the new one;
            ``self`` is unchanged.
        """
        return Context(
            entries=(
                ContextEntry(
                    var_sort=var_sort,
                    embedding=embedding,
                    type_term=type_term,
                ),
            )
            + self.entries,
        )

    def _entry(self, sort: str, index: int) -> ContextEntry:
        """The entry of one variable.

        Parameters
        ----------
        sort : str
            Its sort.
        index : int
            Its de-Bruijn index among the variables of that sort.

        Returns
        -------
        ContextEntry
            The entry.

        Raises
        ------
        IndexError
            If ``index`` is negative or not below the number of variables
            of the sort in scope.
        """
        entries = self.by_sort(sort)
        if index < 0 or index >= len(entries):
            raise IndexError(
                f"variable {index} of sort {sort!r} is out of range "
                f"({len(entries)} of that sort in scope)"
            )
        return entries[index][1]

    def var(self, sort: str, index: int) -> torch.Tensor:
        """Return the embedding of a bound variable.

        Parameters
        ----------
        sort : str
            The variable's sort.
        index : int
            Its de-Bruijn index among the variables of that sort.

        Returns
        -------
        torch.Tensor
            The variable's embedding.

        Raises
        ------
        IndexError
            If ``index`` is negative or not below the number of variables
            of the sort in scope.
        """
        return self._entry(sort, index).embedding

    def type_of(self, sort: str, index: int) -> Term | None:
        """Return the annotation term of a bound variable.

        Parameters
        ----------
        sort : str
            The variable's sort.
        index : int
            Its de-Bruijn index among the variables of that sort.

        Returns
        -------
        Term or None
            The annotation captured when the variable was bound, or
            ``None`` when it carries none.

        Raises
        ------
        IndexError
            If ``index`` is negative or not below the number of variables
            of the sort in scope.
        """
        return self._entry(sort, index).type_term

    def depth(self) -> int:
        """Return the number of variables in scope.

        Returns
        -------
        int
            The context depth.
        """
        return len(self.entries)

    def by_sort(self, sort: str) -> list[tuple[int, ContextEntry]]:
        """The variables of one sort, as ``(index, entry)`` pairs, for the
        decoder's categorical over the variables in scope.

        Parameters
        ----------
        sort : str
            The variable sort to select.

        Returns
        -------
        list[tuple[int, ContextEntry]]
            The sort's entries with their de-Bruijn indices among
            themselves, innermost first.
        """
        return list(enumerate(e for e in self.entries if e.var_sort == sort))


EMPTY_CONTEXT = Context()
"""The context with no bound variables."""


# ---------------------------------------------------------------------------
# renaming and substitution of de-Bruijn terms
# ---------------------------------------------------------------------------


class SubstitutionError(ValueError):
    """A substitution cannot be applied to a term."""


class SortSubstitution(ValueModel):
    """The images of the variables of one sort under a substitution.

    The variable with index ``i`` becomes ``replacements[i]`` when ``i`` is
    below their number ``n``, and the variable ``i - n + shift`` of the same
    sort otherwise. A negative index names no variable and stays in place.

    Parameters
    ----------
    sort : str
        The sort.
    replacements : tuple of Term
        The replacements of its innermost variables.
    shift : int
        Where its remaining variables go; at least zero.

    Raises
    ------
    didactic.api.ValidationError
        If the shift is negative.
    """

    sort: str
    replacements: tuple[Term, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    shift: int = 0

    @dx.model_validator()
    def _check_shift(self) -> None:
        """Require a nonnegative shift.

        Raises
        ------
        ValueError
            If the shift is negative.
        """
        if self.shift < 0:
            raise ValueError("a substitution's shift is at least zero")

    @property
    def identity(self) -> bool:
        """Whether every variable of the sort is left in place."""
        return self.shift == len(self.replacements) and all(
            image == bound_var(self.sort, index)
            for index, image in enumerate(self.replacements)
        )

    def image(self, index: int) -> Term:
        """The replacement of one variable of the sort.

        Parameters
        ----------
        index : int
            The variable's index among those of the sort.

        Returns
        -------
        Term
            Its replacement.
        """
        if index < 0:
            return bound_var(self.sort, index)
        if index < len(self.replacements):
            return self.replacements[index]
        return bound_var(self.sort, index - len(self.replacements) + self.shift)


class Substitution(ValueModel):
    """A simultaneous substitution of the free variables of de-Bruijn terms.

    It has one component for each sort of variables, a vector of parallel
    substitutions [@stark2019autosubst]. A sort without a component keeps
    its variables. A renaming is a substitution whose replacements are
    variables.

    Parameters
    ----------
    sorts : tuple of SortSubstitution
        The components that move a variable, by sort name in order.

    Raises
    ------
    didactic.api.ValidationError
        If the components are not in strict order of their sorts, or one
        moves no variable.
    """

    sorts: tuple[SortSubstitution, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    @dx.model_validator()
    def _check_sorts(self) -> None:
        """Require one component per sort, in order, each moving a variable.

        Raises
        ------
        ValueError
            If the components are not of that form.
        """
        names = [component.sort for component in self.sorts]
        if names != sorted(set(names)):
            raise ValueError("a substitution's components are in order of their sorts")
        if any(component.identity for component in self.sorts):
            raise ValueError("a component of a substitution moves some variable")

    @classmethod
    def of(cls, components: Iterable[SortSubstitution]) -> Substitution:
        """The substitution with some components.

        Parameters
        ----------
        components : iterable of SortSubstitution
            At most one component per sort, in any order; one that moves no
            variable is left out.

        Returns
        -------
        Substitution
            The substitution.
        """
        moving = [component for component in components if not component.identity]
        return cls(sorts=tuple(sorted(moving, key=lambda component: component.sort)))

    @classmethod
    def weakening(cls, binders: Sequence[str]) -> Substitution:
        """The renaming that makes room for new innermost variables.

        Parameters
        ----------
        binders : sequence of str
            The sort of each variable that is added.

        Returns
        -------
        Substitution
            The variable ``i`` of a sort goes to ``i`` plus the number of
            variables of that sort that are added.
        """
        return cls.of(
            SortSubstitution(sort=sort, shift=count)
            for sort, count in Counter(binders).items()
        )

    @classmethod
    def renaming(
        cls, targets: Mapping[str, Sequence[int]], shifts: Mapping[str, int]
    ) -> Substitution:
        """The renaming that sends variable ``i`` of a sort to ``targets[sort][i]``.

        Parameters
        ----------
        targets : mapping of str to sequence of int
            For each sort, the new index of each of its innermost variables.
        shifts : mapping of str to int
            For each sort, where its remaining variables go; a sort that is
            absent goes to zero.

        Returns
        -------
        Substitution
            The renaming.
        """
        return cls.of(
            SortSubstitution(
                sort=sort,
                replacements=tuple(bound_var(sort, i) for i in targets.get(sort, ())),
                shift=shifts.get(sort, 0),
            )
            for sort in {**targets, **shifts}
        )

    @classmethod
    def instantiating(
        cls, binders: Sequence[str], values: Sequence[Term]
    ) -> Substitution:
        """The substitution of one value for each variable of a binder.

        Parameters
        ----------
        binders : sequence of str
            The sorts of the variables, outermost first.
        values : sequence of Term
            The value of each, in the binder's outer context.

        Returns
        -------
        Substitution
            The substitution from the extended context to the outer one.

        Raises
        ------
        ValueError
            If there are not as many values as variables.
        """
        images: dict[str, list[Term]] = {}
        for sort, value in reversed(list(zip(binders, values, strict=True))):
            images.setdefault(sort, []).append(value)
        return cls.of(
            SortSubstitution(sort=sort, replacements=tuple(replacements))
            for sort, replacements in images.items()
        )

    def component(self, sort: str) -> SortSubstitution:
        """What the substitution does to the variables of one sort.

        Parameters
        ----------
        sort : str
            The sort.

        Returns
        -------
        SortSubstitution
            Its component, the identity when the substitution has none.
        """
        for component in self.sorts:
            if component.sort == sort:
                return component
        return SortSubstitution(sort=sort)

    def image(self, sort: str, index: int) -> Term:
        """The replacement of one variable.

        Parameters
        ----------
        sort : str
            The variable's sort.
        index : int
            Its index among the variables of that sort.

        Returns
        -------
        Term
            Its replacement.
        """
        return self.component(sort).image(index)

    def lift(self, binders: Sequence[str], signature: Signature) -> Substitution:
        """The substitution under new innermost variables.

        Parameters
        ----------
        binders : sequence of str
            The sorts of the variables a binder introduces.
        signature : Signature
            The signature of the terms.

        Returns
        -------
        Substitution
            The new variables go to themselves, and the replacements are
            weakened past them.
        """
        if not binders:
            return self
        weaken = Substitution.weakening(binders)
        counts = Counter(binders)
        return Substitution(
            sorts=tuple(
                SortSubstitution(
                    sort=component.sort,
                    replacements=(
                        *(
                            bound_var(component.sort, i)
                            for i in range(counts[component.sort])
                        ),
                        *(
                            substitute(item, weaken, signature)
                            for item in component.replacements
                        ),
                    ),
                    shift=component.shift + counts[component.sort],
                )
                for component in self.sorts
            )
        )

    def then(self, other: Substitution, signature: Signature) -> Substitution:
        """The substitution that applies this one and then another.

        Parameters
        ----------
        other : Substitution
            The substitution applied second.
        signature : Signature
            The signature of the terms.

        Returns
        -------
        Substitution
            ``substitute(t, self.then(other)) == substitute(substitute(t,
            self), other)`` for every term ``t``.
        """
        composed: list[SortSubstitution] = []
        for sort in {component.sort for component in (*self.sorts, *other.sorts)}:
            one, two = self.component(sort), other.component(sort)
            count = len(two.replacements)
            composed.append(
                SortSubstitution(
                    sort=sort,
                    replacements=(
                        *(
                            substitute(item, other, signature)
                            for item in one.replacements
                        ),
                        *two.replacements[one.shift :],
                    ),
                    shift=two.shift + max(0, one.shift - count),
                )
            )
        return Substitution.of(composed)


def _scopes(signature: Signature, op: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """The sort and the sorts of the new variables of each argument position.

    Parameters
    ----------
    signature : Signature
        The signature.
    op : str
        A constructor.

    Returns
    -------
    tuple of tuple of str and tuple of str
        For each position its sort and the sorts of the variables it is
        under, outermost first.

    Raises
    ------
    SubstitutionError
        If the operation is not declared.
    """
    constructor = signature.constructors.get(op)
    if constructor is None:
        raise SubstitutionError(
            f"op {op!r} is not a constructor of signature {signature.name!r}"
        )
    return tuple(
        (sort, tuple(variable.sort for variable in constructor.bound_at(position)))
        for position, sort in enumerate(constructor.domain)
    )


def substitute(term: Term, substitution: Substitution, signature: Signature) -> Term:
    """Apply a substitution to the free variables of a term.

    It goes under binders by lifting the substitution, so a replacement is
    never captured. The identity gives the term itself back without
    visiting it. An argument at an index-sorted position names a
    variable and may only be renamed. The cost is the size of the term
    times the cost of weakening each replacement used under binders; the
    traversal uses an explicit stack.

    Parameters
    ----------
    term : Term
        The term.
    substitution : Substitution
        The substitution.
    signature : Signature
        The signature of the term.

    Returns
    -------
    Term
        The substituted term.

    Raises
    ------
    SubstitutionError
        If an operation is undeclared, an index position would receive a
        term that is not a variable, or an argument's kind does not match
        its position.
    """
    if not substitution.sorts:
        return term
    frames: list[
        tuple[Term, Substitution, tuple[tuple[str, tuple[str, ...]], ...]]
    ] = []
    built: list[list[TermArg]] = []
    result: Term | None = None

    def deliver(value: Term) -> Term | None:
        """Hand a finished subterm to its parent, or return it at the root.

        Parameters
        ----------
        value : Term
            The finished subterm.

        Returns
        -------
        Term or None
            The value when it is the root, else ``None``.
        """
        if built:
            built[-1].append(value)
            return None
        return value

    def enter(node: Term, sigma: Substitution) -> Term | None:
        """Start a subterm, or finish it at once when it is a variable.

        Parameters
        ----------
        node : Term
            The subterm.
        sigma : Substitution
            The substitution in its scope.

        Returns
        -------
        Term or None
            The root's result when the root is a variable.

        Raises
        ------
        SubstitutionError
            If the operation is undeclared or has the wrong arity.
        """
        if node.op == BOUND_VAR:
            return deliver(sigma.image(*variable_of(node)))
        scopes = _scopes(signature, node.op)
        if len(scopes) != len(node.args):
            raise SubstitutionError(
                f"{node.op!r} takes {len(scopes)} arguments, got {len(node.args)}"
            )
        frames.append((node, sigma, scopes))
        built.append([])
        return None

    result = enter(term, substitution)
    while frames:
        node, sigma, scopes = frames[-1]
        position = len(built[-1])
        if position == len(node.args):
            frames.pop()
            arguments = tuple(built.pop())
            result = deliver(Term(op=node.op, args=arguments))
            continue
        sort, binders = scopes[position]
        argument = node.args[position]
        inner = sigma.lift(binders, signature)
        if isinstance(argument, Term):
            result = enter(argument, inner)
            continue
        declared = signature.sorts.get(sort)
        if declared is not None and declared.kind == "index":
            assert isinstance(argument, int)
            image = inner.image(sort, argument)
            if image.op != BOUND_VAR:
                raise SubstitutionError(
                    f"index position of {node.op!r} would receive a term that "
                    "is not a variable"
                )
            built[-1].append(variable_of(image)[1])
        else:
            built[-1].append(argument)
    assert result is not None
    return result


def free_indices(term: Term, signature: Signature) -> frozenset[Variable]:
    """The free variables of a term.

    Parameters
    ----------
    term : Term
        The term.
    signature : Signature
        Its signature.

    Returns
    -------
    frozenset of tuple of str and int
        Its free variables, each the sort and the index among the variables
        of that sort in the term's context. A negative index names no
        variable, so it is not among them.

    Raises
    ------
    SubstitutionError
        If an operation is undeclared.
    """
    found: set[Variable] = set()
    stack: list[tuple[Term, tuple[str, ...]]] = [(term, ())]

    def note(sort: str, index: int, bound: tuple[str, ...]) -> None:
        """Record an occurrence of a variable, unless it is bound inside.

        Parameters
        ----------
        sort : str
            Its sort.
        index : int
            Its index where it occurs.
        bound : tuple of str
            The sorts of the variables bound around it inside the term.
        """
        inside = bound.count(sort)
        if index >= inside:
            found.add((sort, index - inside))

    while stack:
        node, bound = stack.pop()
        if node.op == BOUND_VAR:
            note(*variable_of(node), bound)
            continue
        for (sort, binders), argument in zip(
            _scopes(signature, node.op), node.args, strict=True
        ):
            if isinstance(argument, Term):
                stack.append((argument, bound + binders))
            elif (
                signature.sorts.get(sort) is not None
                and signature.sorts[sort].kind == "index"
            ):
                assert isinstance(argument, int)
                note(sort, argument, bound + binders)
    return frozenset(found)


__all__ = [
    "DataLeaf",
    "TermArg",
    "SortKind",
    "DataValueType",
    "DATA_VALUE_TYPES",
    "vocabulary_conflict",
    "SortVocabEntry",
    "Sort",
    "Constructor",
    "BoundVariable",
    "VertexKind",
    "EdgeKind",
    "InheritedSort",
    "Signature",
    "Term",
    "BOUND_VAR",
    "Variable",
    "bound_var",
    "variable_of",
    "make_term",
    "ContextEntry",
    "Context",
    "EMPTY_CONTEXT",
    "SortSubstitution",
    "Substitution",
    "SubstitutionError",
    "free_indices",
    "substitute",
]
