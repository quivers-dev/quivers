"""Signatures: typed multi-sorted second-order algebras.

A `Signature` is the runtime form of a ``syntax`` declaration. It
carries the sort table, the constructor table, and, for graph-shaped
signatures, the vertex and edge kind tables. Each argument of a
constructor has a binding arity: the variables, of declared sorts, that
are in scope in that argument and nowhere else. ``Let : Term, (x :
Term).Term -> Term`` binds one variable in its second argument only.

Terms over a signature are first-class Python values (`Term`
instances): each carries the constructor name and its positional
arguments. Variables are de Bruijn indices: ``BoundVar(i)`` refers to
the ``i``-th enclosing bound variable, counting from the innermost.
Bound variable names are display names, so alpha-equivalent terms are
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

from collections.abc import Iterable, Mapping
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
position."""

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
    """

    name: str
    kind: SortKind
    dim: int | None = None
    vocab: tuple[SortVocabEntry, ...] = ()
    stated_type: DataValueType | None = None
    constant: str | None = None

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
    """

    name: str
    params: tuple[str, ...] = ()
    sorts_t: tuple[Sort, ...] = ()
    constructors_t: tuple[Constructor, ...] = ()
    vertex_kinds_t: tuple[VertexKind, ...] = ()
    edge_kinds_t: tuple[EdgeKind, ...] = ()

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
        """The sorts some argument binds a variable of, in sort order.

        Returns
        -------
        tuple of str
            The sorts that have variables; a term of any other sort is
            never a variable.
        """
        bound = {
            variable.sort
            for constructor in self.constructors_t
            for scope in constructor.scopes
            for variable in scope
        }
        return tuple(sort.name for sort in self.sorts_t if sort.name in bound)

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


_DATA_LEAF_TYPES: tuple[type, ...] = (str, int, float, bytes, bool)
"""The Python types admitted as non-`Term` arguments of a `Term`."""


class Term(ValueModel):
    """A closed term over a signature.

    ``op`` is the constructor name, the binder name, or the
    framework-reserved ``"BoundVar"`` for a de-Bruijn variable
    reference.

    ``args`` are positional children. Object positions carry a
    `Term`; data positions carry a `DataLeaf` raw
    value; index positions carry a non-negative ``int``. ``args``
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


def bound_var(index: int) -> Term:
    """A de-Bruijn variable reference.

    Parameters
    ----------
    index : int
        The de-Bruijn index: 0 refers to the innermost bound variable.

    Returns
    -------
    Term
        The term ``BoundVar(index)``.

    Raises
    ------
    TypeError
        If ``index`` is not a non-negative ``int``.
    """
    if not isinstance(index, int) or index < 0:
        raise TypeError(f"bound_var requires a non-negative int, got {index!r}")
    return Term(op="BoundVar", args=(index,))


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

    Position 0 is the most recently bound variable; lookup ``var(i)``
    returns the i-th entry from the top.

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
            A new context whose index 0 is the new variable; ``self``
            is unchanged.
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

    def var(self, index: int) -> torch.Tensor:
        """Return the embedding of a bound variable.

        Parameters
        ----------
        index : int
            The de-Bruijn index, counted from the innermost variable.

        Returns
        -------
        torch.Tensor
            The variable's embedding.

        Raises
        ------
        IndexError
            If ``index`` is negative or not below the context depth.
        """
        if index < 0 or index >= len(self.entries):
            raise IndexError(
                f"Context.var({index}): out of range "
                f"(context depth {len(self.entries)})"
            )
        return self.entries[index].embedding

    def type_of(self, index: int) -> Term | None:
        """Return the annotation term of a bound variable.

        Parameters
        ----------
        index : int
            The de-Bruijn index, counted from the innermost variable.

        Returns
        -------
        Term or None
            The annotation captured when the variable was bound, or
            ``None`` when it carries none.
        """
        return self.entries[index].type_term

    def depth(self) -> int:
        """Return the number of variables in scope.

        Returns
        -------
        int
            The context depth.
        """
        return len(self.entries)

    def by_sort(self, sort: str) -> list[tuple[int, ContextEntry]]:
        """All entries whose ``var_sort`` matches; returned as
        ``(depth-index, entry)`` pairs for the decoder's
        categorical-over-in-scope-variables.

        Parameters
        ----------
        sort : str
            The variable sort to select.

        Returns
        -------
        list[tuple[int, ContextEntry]]
            The matching entries with their de-Bruijn indices, innermost
            first.
        """
        return [(i, e) for i, e in enumerate(self.entries) if e.var_sort == sort]


EMPTY_CONTEXT = Context()
"""The context with no bound variables."""


# ---------------------------------------------------------------------------
# renaming and substitution of de-Bruijn terms
# ---------------------------------------------------------------------------


class SubstitutionError(ValueError):
    """A substitution cannot be applied to a term."""


class Substitution(ValueModel):
    """A simultaneous substitution of the free variables of de-Bruijn terms.

    The variable with index ``i`` becomes ``replacements[i]`` when ``i`` is
    below their number ``n``, and the variable ``i - n + shift``
    otherwise. Every substitution of terms in a context of ``n + k``
    variables by terms in a context of ``shift + k`` variables has this
    form. A renaming is a substitution whose replacements are variables.

    Parameters
    ----------
    replacements : tuple of Term
        The replacements of the innermost variables.
    shift : int
        Where the remaining variables go; at least zero.

    Raises
    ------
    didactic.api.ValidationError
        If the shift is negative.
    """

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

    @classmethod
    def weakening(cls, amount: int) -> Substitution:
        """The renaming that makes room for new innermost variables.

        Parameters
        ----------
        amount : int
            How many variables are added.

        Returns
        -------
        Substitution
            The variable ``i`` goes to ``i + amount``.
        """
        return cls(shift=amount)

    @classmethod
    def renaming(cls, targets: tuple[int, ...], shift: int) -> Substitution:
        """The renaming that sends variable ``i`` to ``targets[i]``.

        Parameters
        ----------
        targets : tuple of int
            The new index of each of the innermost variables.
        shift : int
            Where the remaining variables go.

        Returns
        -------
        Substitution
            The renaming.
        """
        return cls(replacements=tuple(bound_var(i) for i in targets), shift=shift)

    def image(self, index: int) -> Term:
        """The replacement of one variable.

        Parameters
        ----------
        index : int
            The variable.

        Returns
        -------
        Term
            Its replacement.
        """
        if index < len(self.replacements):
            return self.replacements[index]
        return bound_var(index - len(self.replacements) + self.shift)

    def lift(self, count: int, signature: Signature) -> Substitution:
        """The substitution under ``count`` new innermost variables.

        Parameters
        ----------
        count : int
            The variables a binder introduces.
        signature : Signature
            The signature of the terms.

        Returns
        -------
        Substitution
            The new variables go to themselves, and the replacements are
            weakened past them.
        """
        if count == 0:
            return self
        weaken = Substitution.weakening(count)
        return Substitution(
            replacements=(
                *(bound_var(i) for i in range(count)),
                *(substitute(item, weaken, signature) for item in self.replacements),
            ),
            shift=self.shift + count,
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
        first = tuple(substitute(item, other, signature) for item in self.replacements)
        count = len(other.replacements)
        extra = other.replacements[self.shift :] if self.shift < count else ()
        return Substitution(
            replacements=(*first, *extra),
            shift=other.shift + max(0, self.shift - count),
        )


def _scopes(signature: Signature, op: str) -> tuple[tuple[str, int], ...]:
    """The sort and the number of new variables of each argument position.

    Parameters
    ----------
    signature : Signature
        The signature.
    op : str
        A constructor.

    Returns
    -------
    tuple of tuple of str and int
        For each position its sort and how many variables it is under.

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
    return tuple(zip(constructor.domain, constructor.binding_arity, strict=True))


def substitute(term: Term, substitution: Substitution, signature: Signature) -> Term:
    """Apply a substitution to the free variables of a term.

    It goes under binders by lifting the substitution, so a replacement is
    never captured. An argument at an index-sorted position names a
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
    frames: list[tuple[Term, Substitution, tuple[tuple[str, int], ...]]] = []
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
        if node.op == "BoundVar":
            index = node.args[0]
            assert isinstance(index, int)
            return deliver(sigma.image(index))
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
        sort, count = scopes[position]
        argument = node.args[position]
        inner = sigma.lift(count, signature)
        if isinstance(argument, Term):
            result = enter(argument, inner)
            continue
        declared = signature.sorts.get(sort)
        if declared is not None and declared.kind == "index":
            assert isinstance(argument, int)
            image = inner.image(argument)
            if image.op != "BoundVar":
                raise SubstitutionError(
                    f"index position of {node.op!r} would receive a term that "
                    "is not a variable"
                )
            built[-1].append(image.args[0])
        else:
            built[-1].append(argument)
    assert result is not None
    return result


def free_indices(term: Term, signature: Signature) -> frozenset[int]:
    """The free variables of a term.

    Parameters
    ----------
    term : Term
        The term.
    signature : Signature
        Its signature.

    Returns
    -------
    frozenset of int
        The indices of its free variables in its context.

    Raises
    ------
    SubstitutionError
        If an operation is undeclared.
    """
    found: set[int] = set()
    stack: list[tuple[Term, int]] = [(term, 0)]
    while stack:
        node, depth = stack.pop()
        if node.op == "BoundVar":
            index = node.args[0]
            assert isinstance(index, int)
            if index >= depth:
                found.add(index - depth)
            continue
        for (sort, count), argument in zip(
            _scopes(signature, node.op), node.args, strict=True
        ):
            if isinstance(argument, Term):
                stack.append((argument, depth + count))
            elif (
                signature.sorts.get(sort) is not None
                and signature.sorts[sort].kind == "index"
            ):
                assert isinstance(argument, int)
                if argument >= depth + count:
                    found.add(argument - depth - count)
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
    "Signature",
    "Term",
    "bound_var",
    "make_term",
    "ContextEntry",
    "Context",
    "EMPTY_CONTEXT",
    "Substitution",
    "SubstitutionError",
    "free_indices",
    "substitute",
]
