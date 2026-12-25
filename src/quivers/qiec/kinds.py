"""Kinds, closed index sorts, and declaration telescopes for QIEC."""

from __future__ import annotations

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
import didactic.api as dx

from typing import Literal


class TypeKind(QiecModel):
    """The kind of types.

    Parameters
    ----------
    tag
        The serialization discriminator; always ``"type"``.
    """

    tag: Literal["type"] = "type"


class EffectKind(QiecModel):
    """The kind of effect interfaces.

    Parameters
    ----------
    tag
        The serialization discriminator; always ``"effect"``.
    """

    tag: Literal["effect"] = "effect"


class RowKind(QiecModel):
    """The kind of effect rows.

    Parameters
    ----------
    tag
        The serialization discriminator; always ``"row"``.
    """

    tag: Literal["row"] = "row"


class DataRowKind(QiecModel):
    """The kind of labelled rows of types.

    A row of this kind maps distinct labels to types and is the shared
    argument of a record type and a variant type, so one row variable can
    stand for the fields of a record and the alternatives of a variant.

    Parameters
    ----------
    tag
        The serialization discriminator; always ``"data_row"``.
    """

    tag: Literal["data_row"] = "data_row"


class ArrowKind(QiecModel):
    """The kind of a constructor from one kind to another.

    Parameters
    ----------
    domain
        The kind of the argument.
    codomain
        The kind of the result.
    tag
        The serialization discriminator; always ``"arrow"``.
    """

    domain: Kind = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    codomain: Kind = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["arrow"] = "arrow"


type Kind = TypeKind | EffectKind | RowKind | DataRowKind | ArrowKind
"""The kind of a static binder: a type, an effect, a row, or an arrow between kinds."""

TYPE = TypeKind()
"""The kind of types."""
EFFECT = EffectKind()
"""The kind of effect interface applications."""
ROW = RowKind()
"""The kind of effect rows."""
DATA_ROW = DataRowKind()
"""The kind of labelled rows of types, written ``Row`` in source."""


class NatSort(QiecModel):
    """The sort of natural-number indices.

    Parameters
    ----------
    tag
        The serialization discriminator; always ``"nat"``.
    """

    tag: Literal["nat"] = "nat"


class ShapeSort(QiecModel):
    """The sort of shapes, optionally restricted to a fixed rank.

    Parameters
    ----------
    rank : int or None
        The number of dimensions, or None for any rank. A binder of
        unspecified rank accepts a shape of any rank, which is what makes
        a rank-polymorphic signature expressible.
    tag : Literal["shape"]
        Discriminator for the index-sort union.
    """

    rank: int | None = None
    tag: Literal["shape"] = "shape"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Reject a negative rank.

        Raises
        ------
        ValueError
            If `rank` is negative.
        """
        if self.rank is not None and self.rank < 0:
            raise ValueError("shape rank cannot be negative")


class TextSort(QiecModel):
    """The sort of string indices.

    A string is an index value compared by equality, as a number is, so a
    deduction's items may hold one and a rule may match one. It has no
    arithmetic and no constructors.

    Parameters
    ----------
    tag
        The serialization discriminator; always ``"text"``.
    """

    tag: Literal["text"] = "text"


class IntSort(QiecModel):
    """The sort of integer indices.

    An integer index is data compared by equality, as a string is. It may
    be negative, and it has no arithmetic: a pattern ``N + 1`` matches a
    natural number, an index of `NatSort`.

    Parameters
    ----------
    tag
        The serialization discriminator; always ``"int"``.
    """

    tag: Literal["int"] = "int"


class ContextSort(QiecModel):
    """A logic-program context indexed by a stable signature name.

    Parameters
    ----------
    signature
        The name of the signature whose contexts inhabit this sort.
    tag
        The serialization discriminator; always ``"context"``.
    """

    signature: str
    tag: Literal["context"] = "context"


type BinderDepths = tuple[int, ...]
"""How many variables of each space a scope holds, by the space's position in
`UserIndexSort.variable_sorts`."""


class UserIndexSort(QiecModel):
    """A closed user-defined index datatype.

    Constructor names are part of the sort identity.  Open index sorts are
    deliberately absent from the first kernel because they make coverage
    unstable under separate compilation.

    Parameters
    ----------
    name : str
        The sort's name, part of its identity.
    constructors : tuple[str, ...]
        Constructor names, unique and part of the identity. Two sorts
        with the same name and different constructors are different
        sorts, which is what keeps coverage decidable.
    arities : tuple[int, ...]
        Argument count per constructor, positionally aligned with
        `constructors`. Empty defaults to all-nullary.
    nat_fields : tuple[tuple[int, int], ...]
        Strictly increasing pairs of zero-based constructor and argument
        indices for natural-number fields.
    text_fields : tuple[tuple[int, int], ...]
        Strictly increasing pairs of zero-based constructor and argument
        indices for string fields.
    int_fields : tuple[tuple[int, int], ...]
        Strictly increasing pairs of zero-based constructor and argument
        indices for integer fields. The natural-number, string and integer
        fields are disjoint, and every other field recurses at this sort.
    variable_sorts : tuple[str, ...]
        The names of the sorts whose terms or references are variables,
        in the order their syntax declares them. Each has its own de
        Bruijn indices: the ``i``-th variable of a sort is the ``i``-th
        enclosing binder of that sort, counted from the innermost, and a
        binder of another sort does not move it (Stark, Schäfer and
        Kaiser 2019). A position in this tuple is a *variable space*, and
        a `BinderDepths` holds one count per space.
    variable_constructors : tuple[tuple[int, int], ...]
        Strictly increasing pairs of a constructor whose terms are
        variables and their space. Each takes one natural-number field,
        the variable's de Bruijn index in its space. Substitution replaces
        these terms and renumbers them; every other constructor it
        rebuilds.
    binding_fields : tuple[tuple[int, int, int, int], ...]
        Strictly increasing quadruples of a constructor, one of its
        recursive arguments, a space, and how many variables of that space
        the argument binds: the argument is a body in the scope extended
        by them, the last innermost.
    reference_fields : tuple[tuple[int, int, int], ...]
        Strictly increasing triples of a constructor that is no variable
        constructor, one of its natural-number fields whose value names a
        variable by its de Bruijn index rather than counting, and the
        variable's space: a field of an index sort of a term syntax.
        Shifting renumbers it as it does a variable, and substitution
        gives it the index of the variable that replaces the one it
        names; a term that is no variable cannot stand there.
    tag : Literal["user"]
        Discriminator for the index-sort union.
    """

    name: str
    constructors: tuple[str, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arities: tuple[int, ...] = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)
    nat_fields: tuple[tuple[int, int], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    text_fields: tuple[tuple[int, int], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    int_fields: tuple[tuple[int, int], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    variable_sorts: tuple[str, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    variable_constructors: tuple[tuple[int, int], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    binding_fields: tuple[tuple[int, int, int, int], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    reference_fields: tuple[tuple[int, int, int], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["user"] = "user"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Default the arities and reject a malformed sort.

        Raises
        ------
        ValueError
            If the name is empty, there are no constructors, a
            constructor name repeats, the arities do not align with the
            constructors, an arity is negative, Nat, text or Int fields are
            out of order, repeated or outside a constructor, a field is of
            two of these sorts, a reference field is no natural-number field
            of a constructor that is no variable constructor, a binder,
            variable or reference has no variable sort, or a variable sort
            has both a variable constructor and a reference field.
        """
        if not self.name:
            raise ValueError("user index sort name cannot be empty")
        if not self.constructors:
            raise ValueError("a closed user index sort needs a constructor")
        if len(set(self.constructors)) != len(self.constructors):
            raise ValueError(f"duplicate constructors in index sort {self.name!r}")
        if not self.arities:
            self._normalize_field("arities", (0,) * len(self.constructors))
        if len(self.arities) != len(self.constructors):
            raise ValueError("index constructor arities must align with constructors")
        if any(arity < 0 for arity in self.arities):
            raise ValueError("index constructor arities cannot be negative")
        scalar = (
            ("Nat", self.nat_fields),
            ("text", self.text_fields),
            ("Int", self.int_fields),
        )
        data: set[tuple[int, int]] = set()
        for label, fields in scalar:
            if tuple(sorted(set(fields))) != fields:
                raise ValueError(
                    f"{label} fields must be distinct and in constructor order"
                )
            for constructor, argument in fields:
                if not (
                    0 <= constructor < len(self.constructors)
                    and 0 <= argument < self.arities[constructor]
                ):
                    raise ValueError(f"{label} field outside index constructor layout")
            if data & set(fields):
                raise ValueError("a field cannot be of two of the sorts Nat, text, Int")
            data |= set(fields)
        if len(set(self.variable_sorts)) != len(self.variable_sorts):
            raise ValueError("a variable sort is named once")
        spaces = range(len(self.variable_sorts))
        if tuple(sorted(set(self.binding_fields))) != self.binding_fields:
            raise ValueError("binding fields must be distinct and in constructor order")
        for constructor, argument, space, count in self.binding_fields:
            if not (
                0 <= constructor < len(self.constructors)
                and 0 <= argument < self.arities[constructor]
            ):
                raise ValueError("binding field outside index constructor layout")
            if space not in spaces:
                raise ValueError("a binding field binds variables of a variable sort")
            if (constructor, argument) in data or count < 1:
                raise ValueError(
                    "a binding field is a recursive field binding at least one variable"
                )
        if len({field[:3] for field in self.binding_fields}) != len(
            self.binding_fields
        ):
            raise ValueError("a field binds the variables of one sort once")
        variables = tuple(constructor for constructor, _ in self.variable_constructors)
        if tuple(sorted(set(variables))) != variables:
            raise ValueError("variable constructors must be distinct and in order")
        for constructor, space in self.variable_constructors:
            if not (
                0 <= constructor < len(self.constructors)
                and self.arities[constructor] == 1
                and (constructor, 0) in self.nat_fields
            ):
                raise ValueError(
                    "a variable constructor takes one natural-number field, its index"
                )
            if space not in spaces:
                raise ValueError(
                    "a variable constructor builds a variable sort's terms"
                )
        named = {space for _, space in self.variable_constructors}
        fields = tuple(field[:2] for field in self.reference_fields)
        if tuple(sorted(set(fields))) != fields:
            raise ValueError("reference fields must be distinct and in order")
        for constructor, argument, space in self.reference_fields:
            if (
                constructor,
                argument,
            ) not in self.nat_fields or constructor in variables:
                raise ValueError(
                    "a reference field is a natural-number field of a constructor "
                    "that is no variable constructor"
                )
            if space not in spaces:
                raise ValueError("a reference field names a variable sort's variable")
            if space in named:
                raise ValueError(
                    "the variables of a sort are its terms or its references, not both"
                )

    @property
    def empty_scope(self) -> BinderDepths:
        """The scope outside every binder.

        Returns
        -------
        BinderDepths
            A depth of zero for each variable sort.
        """
        return (0,) * len(self.variable_sorts)

    def binds(self, name: str) -> tuple[BinderDepths, ...]:
        """The variables each argument of a constructor binds.

        Parameters
        ----------
        name : str
            The constructor name.

        Returns
        -------
        tuple[BinderDepths, ...]
            One scope per argument, empty for an argument that binds none.

        Raises
        ------
        ValueError
            If the sort has no such constructor.
        """
        arity = self.constructor_arity(name)
        constructor = self.constructors.index(name)
        counts = [list(self.empty_scope) for _ in range(arity)]
        for owner, argument, space, count in self.binding_fields:
            if owner == constructor:
                counts[argument][space] = count
        return tuple(tuple(scope) for scope in counts)

    def references(self, name: str) -> tuple[int | None, ...]:
        """The space of the variable each argument of a constructor names.

        Parameters
        ----------
        name : str
            The constructor name.

        Returns
        -------
        tuple[int | None, ...]
            One space per argument, ``None`` for an argument that is no
            reference field.

        Raises
        ------
        ValueError
            If the sort has no such constructor.
        """
        arity = self.constructor_arity(name)
        constructor = self.constructors.index(name)
        named = {
            argument: space
            for owner, argument, space in self.reference_fields
            if owner == constructor
        }
        return tuple(named.get(argument) for argument in range(arity))

    def is_variable(self, name: str) -> bool:
        """Whether a constructor builds variables.

        Parameters
        ----------
        name : str
            The constructor name.

        Returns
        -------
        bool
            True for a variable constructor of any space.
        """
        return self.variable_space(name) is not None

    def variable_space(self, name: str) -> int | None:
        """The space of the variables a constructor builds.

        Parameters
        ----------
        name : str
            The constructor name.

        Returns
        -------
        int | None
            The space of a variable constructor, ``None`` for any other.

        Raises
        ------
        ValueError
            If the sort has no such constructor.
        """
        self.constructor_arity(name)
        return dict(self.variable_constructors).get(self.constructors.index(name))

    def constructor_arity(self, name: str) -> int:
        """The number of arguments one constructor takes.

        Parameters
        ----------
        name : str
            The constructor name.

        Returns
        -------
        int
            Its arity, zero for a nullary constructor.

        Raises
        ------
        ValueError
            If the sort has no such constructor. The sort is closed, so
            an unknown name is an error rather than an open extension.
        """
        try:
            position = self.constructors.index(name)
        except ValueError as error:
            raise ValueError(
                f"{name!r} is not a constructor of index sort {self.name!r}"
            ) from error
        return self.arities[position]

    def argument_sorts(
        self, name: str, count: int
    ) -> tuple[NatSort | TextSort | IntSort | UserIndexSort, ...]:
        """Return a constructor's field sorts in argument order.

        Parameters
        ----------
        name : str
            The constructor name.
        count : int
            The number of arguments present. Check it before allocating
            space for a declared arity, which may come from a wire record.

        Returns
        -------
        tuple of NatSort, TextSort, IntSort or UserIndexSort
            One sort per field.

        Raises
        ------
        ValueError
            If this sort has no such constructor or the count is wrong.
        """
        arity = self.constructor_arity(name)
        if count != arity:
            raise ValueError(
                f"index constructor {name!r} expects {arity} arguments, got {count}"
            )
        if not self.nat_fields and not self.text_fields and not self.int_fields:
            return (self,) * arity
        constructor = self.constructors.index(name)
        return tuple(
            NAT
            if (constructor, index) in self.nat_fields
            else TEXT
            if (constructor, index) in self.text_fields
            else INT_SORT
            if (constructor, index) in self.int_fields
            else self
            for index in range(arity)
        )


type IndexSort = NatSort | TextSort | IntSort | ShapeSort | ContextSort | UserIndexSort
"""The sort of an index binder: naturals, strings, integers, shapes, contexts, or a declared sort."""

NAT = NatSort()
"""The sort of natural-number indices."""
TEXT = TextSort()
"""The sort of string indices."""
INT_SORT = IntSort()
"""The sort of integer indices."""
SHAPE = ShapeSort()
"""The sort of static tensor shapes."""


class TypeBinder(QiecModel):
    """A telescope binder for a type or effect-kinded static argument.

    Parameters
    ----------
    name
        The binder's display name.
    kind
        The kind of the bound argument.
    refinable
        Whether case analysis may refine the bound argument; true for a
        family's indices and false for its uniform parameters.
    tag
        The serialization discriminator; always ``"type"``.
    """

    name: str
    kind: Kind = dx.field(default=TYPE, opaque=True, extras=OPAQUE_BY_VALUE)
    refinable: bool = False
    tag: Literal["type"] = "type"


class IndexBinder(QiecModel):
    """A telescope binder for an index argument.

    Parameters
    ----------
    name
        The binder's display name.
    sort
        The closed index sort of the bound argument.
    refinable
        Whether case analysis may refine the bound argument; true for a
        family's indices and false for its uniform parameters.
    tag
        The serialization discriminator; always ``"index"``.
    """

    name: str
    sort: IndexSort = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    refinable: bool = False
    tag: Literal["index"] = "index"


class EffectBinder(QiecModel):
    """A telescope binder for an effect argument.

    Parameters
    ----------
    name
        The binder's display name.
    refinable
        Whether case analysis may refine the bound argument.
    tag
        The serialization discriminator; always ``"effect"``.
    """

    name: str
    refinable: bool = False
    tag: Literal["effect"] = "effect"


type TelescopeBinder = TypeBinder | IndexBinder | EffectBinder
"""One binder of a declaration telescope: a type, an index, or an effect binder."""
type Telescope = tuple[TelescopeBinder, ...]
"""The static binders a declaration takes, in order; later binders may mention earlier ones."""


def validate_telescope(telescope: Telescope) -> None:
    """Reject duplicate names in one dependent telescope.

    Parameters
    ----------
    telescope : Telescope
        The binders to check, in order.

    Raises
    ------
    ValueError
        If a binder name is empty or repeats. Later binders may depend on
        earlier ones, so a repeated name would make a reference ambiguous.
    """
    seen: set[str] = set()
    for binder in telescope:
        if not binder.name:
            raise ValueError("telescope binder name cannot be empty")
        if binder.name in seen:
            raise ValueError(f"duplicate telescope binder {binder.name!r}")
        seen.add(binder.name)


__all__ = [
    "ArrowKind",
    "ContextSort",
    "DATA_ROW",
    "DataRowKind",
    "EFFECT",
    "EffectBinder",
    "EffectKind",
    "INT_SORT",
    "IndexBinder",
    "IndexSort",
    "IntSort",
    "Kind",
    "NAT",
    "NatSort",
    "ROW",
    "RowKind",
    "SHAPE",
    "BinderDepths",
    "ShapeSort",
    "TEXT",
    "TYPE",
    "Telescope",
    "TelescopeBinder",
    "TextSort",
    "TypeBinder",
    "TypeKind",
    "UserIndexSort",
    "validate_telescope",
]
