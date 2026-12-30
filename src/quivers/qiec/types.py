"""Static terms for the Quivers Indexed Effect Core (QIEC).

The module intentionally models only the kernel's small static language.
Didactic and Panproto check a first-order projection of its indexed-family
declarations, while these frozen records retain the QIEC-specific distinction
between uniform parameters and refinable indices.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from types import MappingProxyType

from quivers._values import OPAQUE_BY_VALUE, ValueModel
from quivers.qiec._models import QiecModel
import didactic.api as dx

from typing import TYPE_CHECKING, Literal, TypeIs

from quivers.qiec.identifiers import EffectId, StaticVariableId, TypeId

if TYPE_CHECKING:
    from quivers.qiec.effects import EffectRow
from quivers.qiec.kinds import (
    DATA_ROW,
    EFFECT,
    NAT,
    TYPE,
    ArrowKind,
    ContextSort,
    EffectBinder,
    IndexBinder,
    IndexSort,
    Kind,
    NatSort,
    BinderDepths,
    ShapeSort,
    Telescope,
    IntSort,
    TextSort,
    TypeBinder,
    UserIndexSort,
)


class IndexVariable(QiecModel):
    """A variable standing for an index term.

    Parameters
    ----------
    name
        The variable's display name.
    sort
        The closed index sort of the terms it stands for.
    identity
        The rigid identity of a case branch's skolem, or ``None`` for a
        declaration binder matched by name.
    size_of
        For the size of an abstract family, the family whose number of
        elements the variable stands for; ``None`` for a static variable.
        Such a size is an atom of the size polynomials (`size_atom`): no
        binder introduces it and no substitution replaces it, and two atoms
        are equal exactly when their families are, so equal families have
        equal sizes wherever the checker holds them equal.
    tag
        The serialization discriminator; always ``"index_variable"``.
    """

    name: str
    sort: IndexSort = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    identity: StaticVariableId | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    size_of: TypeApplication | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["index_variable"] = "index_variable"

    def _local_key(self) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Key the fields that define this kernel object's identity.

        Returns
        -------
        tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]
            Its nominal fields and recursively compared children.
        """
        if self.size_of is not None:
            return self._comparison_key(self.sort, self.size_of)
        return self._comparison_key(
            self.sort, self.identity if self.identity is not None else self.name
        )


class IndexLiteral(QiecModel):
    """A closed index literal.

    Parameters
    ----------
    value
        A natural number for the nat sort, a string for the text sort, an
        integer for the int sort, or a nullary constructor name for a
        user-defined index sort.
    sort
        The sort the literal inhabits.
    tag
        The serialization discriminator; always ``"index_literal"``.
    """

    value: int | str
    sort: IndexSort = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["index_literal"] = "index_literal"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check the literal inhabits the sort it claims.

        Raises
        ------
        ValueError
            If a `Nat` literal is not a nonnegative integer, a text literal
            is not a string, an `Int` literal is not an integer, if a user
            sort's literal names a constructor
            that sort does not
            declare, or if it names one that takes arguments. The last is
            the subtle case: a nullary constructor is a literal, while
            one with arguments has to be applied.
        """

        if isinstance(self.sort, NatSort):
            if not isinstance(self.value, int) or self.value < 0:
                raise ValueError("Nat literals must be nonnegative integers")
        if isinstance(self.sort, TextSort) and not isinstance(self.value, str):
            raise ValueError("text literals must be strings")
        if isinstance(self.sort, IntSort) and (
            isinstance(self.value, bool) or not isinstance(self.value, int)
        ):
            raise ValueError("Int literals must be integers")
        if (
            isinstance(self.sort, UserIndexSort)
            and self.value not in self.sort.constructors
        ):
            raise ValueError(
                f"{self.value!r} is not a constructor of index sort {self.sort.name!r}"
            )
        if (
            isinstance(self.sort, UserIndexSort)
            and isinstance(self.value, str)
            and self.sort.constructor_arity(self.value) != 0
        ):
            raise ValueError(f"index constructor {self.value!r} is not nullary")


class IndexConstructor(QiecModel):
    """A fully applied constructor of a user-defined index sort.

    Parameters
    ----------
    name
        The constructor's name, which must belong to ``sort``.
    arguments
        The constructor's index arguments, in order.
    sort
        The sort the constructor builds.
    tag
        The serialization discriminator; always ``"index_constructor"``.
    """

    name: str
    arguments: tuple[IndexTerm, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    sort: IndexSort = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["index_constructor"] = "index_constructor"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check the constructor belongs to its sort and is fully applied.

        Raises
        ------
        ValueError
            If the sort is not a user-defined one, if it declares no such
            constructor, or if the argument count differs from the
            declared arity. A partially applied index constructor is
            rejected rather than curried, since an index is a value of
            its sort and a partial application is not one.
        """

        if not isinstance(self.sort, UserIndexSort):
            raise ValueError("named index constructors require a user index sort")
        sorts = self.sort.argument_sorts(self.name, len(self.arguments))
        for argument, field in zip(self.arguments, sorts, strict=True):
            if index_sort(argument) != field:
                raise ValueError(
                    f"argument of index constructor {self.name!r} has the wrong sort"
                )


class IndexInstantiation(QiecModel):
    """A body instantiated at values, in a sort with binders.

    ``body`` stands for the body of a scope: a term whose innermost
    variables of each sort are its parameters of that sort, the last
    innermost, and whose further free variables lie outside every binder
    of the item. The occurrence is under the binders ``depth`` counts, and
    ``values`` are terms there. Its value is the body with each parameter replaced
    by its value and each further free variable moved under those
    binders, so ``A[t]`` is the capture-avoiding substitution of ``t`` for
    the scope's variable and ``A`` with no values under ``d`` binders is
    ``A`` weakened by ``d``.

    As a pattern, an instantiation of a variable at distinct variables
    bound around it (a pattern in the sense of Miller) binds the variable
    to the matched term with those variables made its parameters, and
    fails when the term mentions another variable bound around it. Any
    other instantiation is computed from variables bound elsewhere and
    compared.

    Parameters
    ----------
    body
        The body, a term of ``sort``.
    values
        One term of ``sort`` per parameter, outermost first.
    parameters
        The variable constructor of each parameter's type, so an engine
        that holds terms by type knows the type of each value.
    depth
        The variables bound around the occurrence in the item, by space
        (`quivers.qiec.kinds.BinderDepths`).
    sort
        The sort, whose binding fields and variable constructors say how
        substitution traverses its terms.
    tag
        The serialization discriminator; always ``"index_instantiation"``.
    """

    body: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    values: tuple[IndexTerm, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    parameters: tuple[str, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    depth: BinderDepths = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    sort: UserIndexSort = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["index_instantiation"] = "index_instantiation"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Check the depth and that the body and values are terms of the sort.

        Raises
        ------
        ValueError
            If the depth is no scope of the sort, the sort has no variable
            constructor, a parameter is not one, or the body or a value
            has another sort.
        """
        if len(self.depth) != len(self.sort.variable_sorts) or any(
            count < 0 for count in self.depth
        ):
            raise ValueError(
                "an instantiation's depth counts the variables of each variable sort"
            )
        if not self.sort.variable_constructors:
            raise ValueError(
                f"index sort {self.sort.name!r} has no variables to instantiate"
            )
        if len(self.parameters) != len(self.values) or not all(
            self.sort.is_variable(parameter) for parameter in self.parameters
        ):
            raise ValueError(
                "an instantiation names the variable constructor of each parameter"
            )
        for part in (self.body, *self.values):
            if index_sort(part) != self.sort:
                raise ValueError("an instantiation's body and values have its sort")


def _summand_key(term: IndexVariable) -> tuple[int, str]:
    """Order Nat summands by declaration name or rigid nominal identity.

    Parameters
    ----------
    term : IndexVariable
        Natural-number variable.

    Returns
    -------
    tuple[int, str]
        A deterministic key separating declared names and rigid identities.
    """
    return (0, term.name) if term.identity is None else (1, term.identity.digest)


def _monomial_key(term: IndexVariable | IndexProduct) -> tuple[int, str]:
    """Order the summands of a polynomial: variables first, then products.

    Parameters
    ----------
    term : IndexVariable or IndexProduct
        A summand.

    Returns
    -------
    tuple[int, str]
        A variable's key, or for a product a key after every variable that
        spells its factors' keys in order.
    """
    if isinstance(term, IndexVariable):
        return _summand_key(term)
    return (
        2,
        "*".join(f"{kind}:{name}" for kind, name in map(_summand_key, term.factors)),
    )


class IndexProduct(QiecModel):
    """A canonical product of two or more natural-number variables.

    A monomial of a size polynomial: ``nat_mul(m, n)`` is the product with
    factors ``m`` and ``n`` in canonical order, so it is the same term as
    ``nat_mul(n, m)``. A repeated factor is a power.

    Parameters
    ----------
    factors : tuple[IndexVariable, ...]
        Nat variables, at least two, sorted by nominal identity; repeated
        factors remain.
    tag : str
        Serialization discriminator, always ``"index_product"``.
    """

    factors: tuple[IndexVariable, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["index_product"] = "index_product"

    @property
    def sort(self) -> NatSort:
        """The intrinsic natural-number sort of this product.

        Returns
        -------
        NatSort
            The closed Nat sort.
        """
        return NAT

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Reject noncanonical products and non-Nat factors.

        Raises
        ------
        ValueError
            If there are fewer than two factors or they are out of order.
        TypeError
            If a factor is not a Nat variable.
        """
        if len(self.factors) < 2:
            raise ValueError("use multiply_indices to collapse a product of one factor")
        if any(
            not isinstance(factor, IndexVariable) or factor.sort != NAT
            for factor in self.factors
        ):
            raise TypeError("index products require Nat-variable factors")
        if tuple(sorted(self.factors, key=_summand_key)) != self.factors:
            raise ValueError("index-product factors must use canonical nominal order")


class IndexSum(QiecModel):
    """A canonical polynomial in natural-number variables.

    Parameters
    ----------
    terms : tuple[IndexVariable | IndexProduct, ...]
        Monomials of degree one (variables) and of higher degree
        (products), sorted variables first; a repeated monomial is a
        coefficient.
    constant : int
        Nonnegative constant part. Use `add_indices`, `multiply_indices` or
        `shift_index` to fold literals, flatten sums, distribute products,
        and collapse zero or singleton expressions.
    tag : str
        Serialization discriminator, always ``"index_sum"``.
    """

    terms: tuple[IndexVariable | IndexProduct, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    constant: int = 0
    tag: Literal["index_sum"] = "index_sum"

    @property
    def sort(self) -> NatSort:
        """The intrinsic natural-number sort of this sum.

        Returns
        -------
        NatSort
            The closed Nat sort, independent of every summand's name.
        """
        return NAT

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Reject noncanonical records and non-Nat summands.

        Raises
        ------
        ValueError
            If the constant, summand order, or noncollapsed shape is invalid.
        TypeError
            If any summand is not a Nat variable or product.
        """
        if (
            isinstance(self.constant, bool)
            or not isinstance(self.constant, int)
            or self.constant < 0
        ):
            raise ValueError("an index sum requires a nonnegative integer constant")
        if not self.terms or (len(self.terms) == 1 and self.constant == 0):
            raise ValueError(
                "use add_indices to collapse closed or singleton index sums"
            )
        if any(
            not (
                isinstance(term, IndexProduct)
                or (isinstance(term, IndexVariable) and term.sort == NAT)
            )
            for term in self.terms
        ):
            raise TypeError("index sums require Nat-variable or product summands")
        if tuple(sorted(self.terms, key=_monomial_key)) != self.terms:
            raise ValueError("index-sum summands must use canonical nominal order")


type _Monomial = tuple[IndexVariable, ...]
"""The sorted factors of a monomial; the empty monomial is the constant one."""


def _polynomial(term: IndexTerm) -> dict[_Monomial, int]:
    """The coefficients of a Nat term as a polynomial in its variables.

    Parameters
    ----------
    term : IndexTerm
        A Nat literal, variable, product, or sum.

    Returns
    -------
    dict[_Monomial, int]
        Each monomial's coefficient; the constant under the empty monomial.

    Raises
    ------
    TypeError
        If the term is not a Nat literal, variable, product, or sum.
    """
    if isinstance(term, IndexLiteral) and term.sort == NAT:
        if isinstance(term.value, bool) or not isinstance(term.value, int):
            raise TypeError("natural-number arithmetic requires Nat indices")
        return {(): int(term.value)}
    if isinstance(term, IndexVariable) and term.sort == NAT:
        return {(term,): 1}
    if isinstance(term, IndexProduct):
        return {term.factors: 1}
    if isinstance(term, IndexSum):
        polynomial: dict[_Monomial, int] = {(): term.constant}
        for summand in term.terms:
            monomial = (
                (summand,) if isinstance(summand, IndexVariable) else summand.factors
            )
            polynomial[monomial] = polynomial.get(monomial, 0) + 1
        return polynomial
    raise TypeError("natural-number arithmetic requires Nat indices")


def _from_polynomial(polynomial: Mapping[_Monomial, int]) -> IndexTerm:
    """The canonical Nat term of a polynomial with nonnegative coefficients.

    Parameters
    ----------
    polynomial : Mapping[_Monomial, int]
        Each monomial's coefficient.

    Returns
    -------
    IndexTerm
        A literal, a variable, a product, or an `IndexSum`.
    """
    constant = polynomial.get((), 0)
    summands: list[IndexVariable | IndexProduct] = []
    for monomial, coefficient in polynomial.items():
        if not monomial or coefficient == 0:
            continue
        summand = monomial[0] if len(monomial) == 1 else IndexProduct(factors=monomial)
        summands.extend([summand] * coefficient)
    if not summands:
        return IndexLiteral(value=constant, sort=NAT)
    summands.sort(key=_monomial_key)
    if len(summands) == 1 and constant == 0:
        return summands[0]
    return IndexSum(terms=tuple(summands), constant=constant)


def _variable_index(term: IndexTerm, sort: UserIndexSort) -> tuple[int, int] | None:
    """The space and de Bruijn index of a variable term of a sort.

    Parameters
    ----------
    term : IndexTerm
        A term.
    sort : UserIndexSort
        Its sort.

    Returns
    -------
    tuple[int, int] | None
        The space and index of a variable constructor applied to a number
        literal, else ``None``.
    """
    if isinstance(term, IndexConstructor) and term.sort == sort:
        space = sort.variable_space(term.name)
        if space is not None:
            index = term.arguments[0]
            if isinstance(index, IndexLiteral) and isinstance(index.value, int):
                return space, index.value
    return None


def _is_closed(term: IndexTerm) -> bool:
    """Whether an index term is built from constructors and literals alone.

    Parameters
    ----------
    term : IndexTerm
        A term.

    Returns
    -------
    bool
        Whether it holds no variable, sum, product or instantiation.
    """
    if isinstance(term, IndexLiteral):
        return True
    if isinstance(term, IndexConstructor):
        return all(_is_closed(argument) for argument in term.arguments)
    return False


def substitute_bound(
    term: IndexTerm,
    sort: UserIndexSort,
    replace: Callable[[int, int, BinderDepths], int | IndexTerm],
    crossed: BinderDepths | None = None,
) -> IndexTerm:
    """Rebuild a closed term, replacing each free variable.

    A free variable occurs as a variable term or as the value of a
    reference field (`quivers.qiec.kinds.UserIndexSort.reference_fields`).
    A reference field names a variable of an index sort, whose replacement
    is the index of another.

    Parameters
    ----------
    term : IndexTerm
        A closed term of ``sort`` (`_is_closed`).
    sort : UserIndexSort
        Its sort with binders.
    replace : Callable[[int, int, BinderDepths], int | IndexTerm]
        Given the space of a free variable, its index counted outside the
        term, and the variables bound between the term's root and the
        occurrence, the index of the variable to put there or, at a variable
        term, the term to put there.
    crossed : BinderDepths | None
        The variables bound around ``term`` so far, none when omitted.

    Returns
    -------
    IndexTerm
        The term with every free variable replaced, a bound variable
        kept.
    """
    if crossed is None:
        crossed = sort.empty_scope
    found = _variable_index(term, sort)
    if found is not None:
        assert isinstance(term, IndexConstructor)
        space, index = found
        if index < crossed[space]:
            return term
        image = replace(space, index - crossed[space], crossed)
        return _variable_at(term, image) if isinstance(image, int) else image
    if not isinstance(term, IndexConstructor) or term.sort != sort:
        return term
    arguments: list[IndexTerm] = []
    for argument, bound, own in zip(
        term.arguments, sort.binds(term.name), sort.references(term.name), strict=True
    ):
        inner = tuple(map(int.__add__, crossed, bound))
        rebuilt: IndexTerm
        if own is None:
            rebuilt = substitute_bound(argument, sort, replace, inner)
        elif (
            isinstance(argument, IndexLiteral)
            and isinstance(argument.value, int)
            and argument.value >= inner[own]
        ):
            image = replace(own, argument.value - inner[own], inner)
            assert isinstance(image, int)
            rebuilt = argument.with_(value=image)
        else:
            rebuilt = argument
        arguments.append(rebuilt)
    return term.with_(arguments=tuple(arguments))


def _variable_at(variable: IndexConstructor, index: int) -> IndexConstructor:
    """A variable of the same sort and constructor at another index.

    Parameters
    ----------
    variable : IndexConstructor
        A variable term.
    index : int
        The new index.

    Returns
    -------
    IndexConstructor
        The variable at ``index``.
    """
    return variable.with_(arguments=(IndexLiteral(value=index, sort=NAT),))


def instantiate_indices(
    body: IndexTerm,
    values: tuple[IndexTerm, ...],
    parameters: tuple[str, ...],
    depth: BinderDepths,
    sort: UserIndexSort,
) -> IndexTerm:
    """Instantiate a body at values, computing it when every part is closed.

    The canonical form of `IndexInstantiation`: a body at no values under
    no binders is the body; a body instantiated at the variables of the
    scope it was matched in, in order, under that scope alone, is the body
    (the identity renaming, so ``All(x. A[x])`` is ``All(A)``); and a
    closed body at closed values is the substituted term.

    Parameters
    ----------
    body : IndexTerm
        The body, whose innermost variables of each sort are its
        parameters of that sort.
    values : tuple[IndexTerm, ...]
        One term per parameter, outermost first.
    parameters : tuple[str, ...]
        The variable constructor of each parameter's type.
    depth : BinderDepths
        The variables bound around the occurrence.
    sort : UserIndexSort
        The sort.

    Returns
    -------
    IndexTerm
        The canonical term.
    """
    spaces = tuple(sort.variable_space(parameter) for parameter in parameters)
    places = tuple(
        (space, sum(later == space for later in spaces[position + 1 :]))
        for position, space in enumerate(spaces)
    )
    counts = tuple(spaces.count(space) for space in range(len(depth)))
    if depth == counts and all(
        _variable_index(value, sort) == place
        for value, place in zip(values, places, strict=True)
    ):
        return body
    if _is_closed(body) and all(_is_closed(value) for value in values):
        named = dict(zip(places, values, strict=True))

        def replace(space: int, index: int, crossed: BinderDepths) -> int | IndexTerm:
            """The value of one free variable of the body.

            Parameters
            ----------
            space : int
                The variable's space.
            index : int
                Its index counted outside the body.
            crossed : BinderDepths
                The variables bound between the body's root and the
                occurrence.

            Returns
            -------
            int | IndexTerm
                A parameter's value moved under those binders, or the index
                of a further variable moved under the occurrence's binders.
            """
            value = named.get((space, index))
            if value is None:
                return index - counts[space] + depth[space] + crossed[space]
            return shift_bound(value, crossed, sort)

        return substitute_bound(body, sort, replace)
    return IndexInstantiation(
        body=body, values=values, parameters=parameters, depth=depth, sort=sort
    )


def shift_bound(
    term: IndexTerm, amount: BinderDepths, sort: UserIndexSort
) -> IndexTerm:
    """Move a closed term under more binders.

    Parameters
    ----------
    term : IndexTerm
        A closed term.
    amount : BinderDepths
        The variables bound around it anew.
    sort : UserIndexSort
        Its sort.

    Returns
    -------
    IndexTerm
        The term with every free variable's index raised by the number of
        new variables of its sort.
    """
    if not any(amount):
        return term
    return substitute_bound(
        term,
        sort,
        lambda space, index, crossed: index + amount[space] + crossed[space],
    )


def add_indices(*terms: IndexTerm) -> IndexTerm:
    """Add Nat indices, folding constants and flattening nested sums.

    Parameters
    ----------
    *terms : IndexTerm
        Natural-number indices. An empty sum denotes zero.

    Returns
    -------
    IndexTerm
        A canonical literal, variable, product, or `IndexSum`. Rigid
        identities survive.

    Raises
    ------
    TypeError
        If a term is not a Nat literal, variable, product, or sum.
    """
    total: dict[_Monomial, int] = {}
    for term in terms:
        for monomial, coefficient in _polynomial(term).items():
            total[monomial] = total.get(monomial, 0) + coefficient
    return _from_polynomial(total)


def multiply_indices(*terms: IndexTerm) -> IndexTerm:
    """Multiply Nat indices into the canonical polynomial of their product.

    The product distributes over sums and sorts each monomial's factors,
    so equal sizes are equal terms: ``nat_mul(n, m)`` is ``nat_mul(m, n)``,
    and ``nat_mul(nat_add(n, 1), m)`` is ``nat_add(nat_mul(m, n), m)``.

    Parameters
    ----------
    *terms : IndexTerm
        Natural-number indices. An empty product denotes one.

    Returns
    -------
    IndexTerm
        A canonical literal, variable, product, or `IndexSum`.

    Raises
    ------
    TypeError
        If a term is not a Nat literal, variable, product, or sum.
    """
    product: dict[_Monomial, int] = {(): 1}
    for term in terms:
        factor = _polynomial(term)
        expanded: dict[_Monomial, int] = {}
        for left, left_coefficient in product.items():
            for right, right_coefficient in factor.items():
                monomial = tuple(sorted((*left, *right), key=_summand_key))
                expanded[monomial] = (
                    expanded.get(monomial, 0) + left_coefficient * right_coefficient
                )
        product = expanded
    return _from_polynomial(product)


def guaranteed_size(term: IndexTerm) -> int:
    """The least value a ``Nat`` size takes under any instantiation.

    Every monomial of a size polynomial is zero when its variables are, and
    nonnegative otherwise, so the least value is the constant term of the
    normal form: ``1`` for ``nat_add(d, 1)``, ``0`` for ``n``. A term that is
    not a polynomial, such as an instantiated index body, has no guaranteed
    size beyond zero.

    Parameters
    ----------
    term : IndexTerm
        A ``Nat`` index term.

    Returns
    -------
    int
        Its constant term, or zero.
    """
    if not isinstance(term, IndexLiteral | IndexVariable | IndexProduct | IndexSum):
        return 0
    return _polynomial(term).get((), 0)


def divide_indices(dividend: IndexTerm, divisor: IndexTerm) -> IndexTerm | None:
    """The exact quotient of a size by a monomial size, if it exists.

    The divisor is a positive constant times a product of variables; each
    monomial of the dividend is divided by it, and the quotient exists when
    every division leaves a nonnegative integer coefficient and no negative
    power. A quotient so found is the only one, since a size polynomial is a
    product of its quotient and divisor exactly as written.

    Parameters
    ----------
    dividend : IndexTerm
        A Nat size.
    divisor : IndexTerm
        A positive Nat literal, a variable, a product, or a literal multiple
        of one, as a canonical sum of equal monomials.

    Returns
    -------
    IndexTerm or None
        The quotient, with ``multiply_indices(quotient, divisor)`` equal to
        ``dividend``; ``None`` when the division is not exact or the
        divisor is not a positive monomial.

    Raises
    ------
    TypeError
        If either term is not a Nat literal, variable, product, or sum.
    """
    terms = [
        (monomial, coefficient)
        for monomial, coefficient in _polynomial(divisor).items()
        if coefficient
    ]
    if len(terms) != 1:
        return None
    ((factors, scale),) = terms
    quotient: dict[_Monomial, int] = {}
    for monomial, coefficient in _polynomial(dividend).items():
        if not coefficient:
            continue
        remaining = list(monomial)
        for factor in factors:
            if factor not in remaining:
                return None
            remaining.remove(factor)
        if coefficient % scale:
            return None
        quotient[tuple(remaining)] = coefficient // scale
    return _from_polynomial(quotient)


def index_variables(term: IndexTerm) -> tuple[IndexVariable, ...]:
    """The Nat variables a size term mentions, each once, in canonical order.

    Parameters
    ----------
    term : IndexTerm
        An index term.

    Returns
    -------
    tuple[IndexVariable, ...]
        The variables of a variable, product, or sum; empty for any other
        term.
    """
    if isinstance(term, IndexVariable):
        return (term,)
    if isinstance(term, IndexProduct):
        return tuple(dict.fromkeys(term.factors))
    if isinstance(term, IndexSum):
        found: dict[IndexVariable, None] = {}
        for summand in term.terms:
            for variable in index_variables(summand):
                found[variable] = None
        return tuple(found)
    return ()


def map_index_variables(
    term: IndexTerm, replace: Callable[[IndexVariable], IndexTerm]
) -> IndexTerm:
    """A size term with each variable replaced, renormalized.

    Parameters
    ----------
    term : IndexTerm
        A Nat variable, product, or sum.
    replace : Callable[[IndexVariable], IndexTerm]
        The replacement of each variable, a Nat term.

    Returns
    -------
    IndexTerm
        The canonical term of the substituted polynomial.

    Raises
    ------
    TypeError
        If a replacement is not a Nat term.
    """
    if isinstance(term, IndexVariable):
        return replace(term)
    if isinstance(term, IndexProduct):
        return multiply_indices(*(replace(factor) for factor in term.factors))
    if isinstance(term, IndexSum):
        return add_indices(
            *(map_index_variables(summand, replace) for summand in term.terms),
            IndexLiteral(value=term.constant, sort=NAT),
        )
    return term


def evaluate_index(term: IndexTerm, value: Callable[[IndexVariable], int]) -> int:
    """The number a size term denotes once its variables have values.

    Parameters
    ----------
    term : IndexTerm
        A Nat literal, variable, product, or sum.
    value : Callable[[IndexVariable], int]
        Each variable's value.

    Returns
    -------
    int
        The term's value.

    Raises
    ------
    TypeError
        If the term is not a Nat size term.
    """
    total = 0
    for monomial, coefficient in _polynomial(term).items():
        product = coefficient
        for factor in monomial:
            product *= value(factor)
        total += product
    return total


def shift_index(term: IndexTerm, offset: int) -> IndexTerm:
    """Shift a Nat extent, removing only a provably present constant part.

    Parameters
    ----------
    term : IndexTerm
        A natural-number extent.
    offset : int
        Integer shift. A negative shift must be absorbed by a literal or the
        existing constant part of a sum; no unconstrained predecessor exists.

    Returns
    -------
    IndexTerm
        The canonical shifted extent, retaining every symbolic identity.

    Raises
    ------
    TypeError
        If the extent is not Nat or the offset is not an integer.
    ValueError
        If a negative shift cannot be proved nonnegative.
    """
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise TypeError("an index offset must be an integer")
    canonical = add_indices(term)
    if offset >= 0:
        return add_indices(canonical, IndexLiteral(value=offset, sort=NAT))
    if isinstance(canonical, IndexLiteral) and int(canonical.value) + offset >= 0:
        return IndexLiteral(value=int(canonical.value) + offset, sort=NAT)
    if isinstance(canonical, IndexSum) and canonical.constant + offset >= 0:
        return add_indices(
            *canonical.terms, IndexLiteral(value=canonical.constant + offset, sort=NAT)
        )
    raise ValueError("cannot remove an unproved natural-number extent offset")


class ShapeIndex(QiecModel):
    """A shape given by its dimensions.

    Parameters
    ----------
    dimensions
        One index term per dimension, outermost first.
    tag
        The serialization discriminator; always ``"shape_index"``.
    """

    dimensions: tuple[IndexTerm, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["shape_index"] = "shape_index"


type IndexTerm = (
    IndexVariable
    | IndexLiteral
    | AxisExtent
    | AbstractAxisExtent
    | IndexConstructor
    | IndexInstantiation
    | IndexSum
    | IndexProduct
    | ShapeIndex
)
"""A static index: a variable, a literal, a constructor application, an
instantiation of a body with binders, a size polynomial, or a shape."""


class TypeVariable(QiecModel):
    """A variable standing for a type or effect-kinded static argument.

    Parameters
    ----------
    name
        The variable's display name.
    kind
        The kind of the arguments it stands for.
    identity
        The rigid identity of a case branch's skolem, or ``None`` for a
        declaration binder matched by name.
    tag
        The serialization discriminator; always ``"type_variable"``.
    """

    name: str
    kind: Kind = dx.field(default=TYPE, opaque=True, extras=OPAQUE_BY_VALUE)
    identity: StaticVariableId | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["type_variable"] = "type_variable"

    def _local_key(self) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Key the fields that define this kernel object's identity.

        Returns
        -------
        tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]
            Its nominal fields and recursively compared children.
        """
        return self._comparison_key(
            self.kind, self.identity if self.identity is not None else self.name
        )


class TypeConstructorRef(QiecModel):
    """A fully qualified type constructor and its kinding telescope.

    Parameters
    ----------
    id
        The constructor's stable identity, which alone determines equality.
    name
        The constructor's display name.
    telescope
        The binders the constructor's arguments instantiate, in order.
    """

    id: TypeId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    telescope: Telescope = dx.field(default=(), opaque=True, extras=OPAQUE_BY_VALUE)

    @classmethod
    def builtin(cls, name: str) -> TypeConstructorRef:
        """A constructor for one of the language's own types.

        Parameters
        ----------
        name : str
            The builtin's name.

        Returns
        -------
        TypeConstructorRef
            A nullary constructor whose identity derives from the
            ``builtin`` namespace, so `Int` means the same type in every
            module without being declared in any of them.
        """
        return cls(id=TypeId.derive("builtin", name), name=name)

    def _local_key(self) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Key the fields that define this kernel object's identity.

        Returns
        -------
        tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]
            Its nominal fields and recursively compared children.
        """
        return self._comparison_key(self.id)


class TypeApplication(QiecModel):
    """A type constructor applied to static arguments.

    Parameters
    ----------
    constructor
        The constructor applied.
    arguments
        The arguments instantiating the constructor's telescope, in order;
        empty for a nullary constructor.
    tag
        The serialization discriminator; always ``"type_application"``.
    """

    constructor: TypeConstructorRef = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    arguments: tuple[StaticArgument, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["type_application"] = "type_application"


class FunctionType(QiecModel):
    """The type of a function value, with the row its application performs.

    A function value is a closure: building one performs nothing, and
    applying one runs its body, which may request the instances of
    ``effects``. The value stratum stays first order in the sense that
    applying is a computation, never a value.

    Parameters
    ----------
    parameter
        The argument type.
    result
        The result type.
    effects
        The effect row an application of the function may perform; the
        empty row for a pure function.
    tag
        The serialization discriminator; always ``"function_type"``.
    """

    parameter: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    effects: EffectRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["function_type"] = "function_type"


class EqualityType(QiecModel):
    """The proposition that two static arguments are equal.

    Parameters
    ----------
    kind
        The kind or index sort both sides inhabit.
    left
        The left side of the equation.
    right
        The right side of the equation.
    tag
        The serialization discriminator; always ``"equality_type"``.
    """

    kind: Kind | IndexSort = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    left: StaticArgument = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    right: StaticArgument = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["equality_type"] = "equality_type"


class RowField(QiecModel):
    """One labelled entry of a row of types.

    Parameters
    ----------
    label
        The entry's label, unique within its row.
    type
        The type the label carries: a field's type in a record, an
        alternative's payload type in a variant.
    """

    label: str
    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Reject an empty label.

        Raises
        ------
        ValueError
            If the label is empty.
        """
        if not self.label:
            raise ValueError("a row label cannot be empty")


class TypeRow(QiecModel):
    """A finite map from labels to types, closed or open in a row variable.

    Labels are unique: a row is a set of labelled types, not a list with
    shadowing, so ``{a : Int | r}`` asserts that ``r`` has no ``a``.
    Fields are sorted by label at construction, which makes equality
    insensitive to the order a row is written in and fixes the canonical
    field order every first-order encoding uses.

    Parameters
    ----------
    fields
        The explicit entries, in any order.
    tail
        A variable of the data-row kind standing for further entries, or
        ``None`` for a closed row.
    tag
        The serialization discriminator; always ``"type_row"``.
    """

    fields: tuple[RowField, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tail: TypeVariable | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["type_row"] = "type_row"

    @dx.model_validator()
    def _validate_record(self) -> None:
        """Sort the fields and reject a malformed row.

        Raises
        ------
        ValueError
            If a label repeats, or the tail is not a row variable.
        """
        ordered = tuple(sorted(self.fields, key=lambda field: field.label))
        labels = [field.label for field in ordered]
        if len(set(labels)) != len(labels):
            repeated = sorted({label for label in labels if labels.count(label) > 1})
            raise ValueError(f"a row repeats the label(s) {repeated}")
        if self.tail is not None and self.tail.kind != DATA_ROW:
            raise ValueError("the tail of a row must be a variable of kind Row")
        self._normalize_field("fields", ordered)

    @property
    def labels(self) -> tuple[str, ...]:
        """The explicit labels, in canonical order.

        Returns
        -------
        tuple[str, ...]
            The sorted labels of the explicit fields.
        """
        return tuple(field.label for field in self.fields)

    @property
    def closed(self) -> bool:
        """Whether the row has no tail.

        Returns
        -------
        bool
            True for a closed row, whose labels are exactly its fields.
        """
        return self.tail is None

    def lookup(self, label: str) -> TypeExpr | None:
        """The type an explicit label carries.

        Parameters
        ----------
        label : str
            The label to resolve.

        Returns
        -------
        TypeExpr or None
            The type, or None when no explicit field has the label. The
            tail is not consulted.
        """
        return next((field.type for field in self.fields if field.label == label), None)

    def position(self, label: str) -> int:
        """The canonical position of an explicit label.

        Parameters
        ----------
        label : str
            The label to locate.

        Returns
        -------
        int
            Its zero-based position among the sorted explicit labels,
            which is its offset in a closed row's first-order encoding.

        Raises
        ------
        KeyError
            If no explicit field has the label.
        """
        try:
            return self.labels.index(label)
        except ValueError as error:
            raise KeyError(label) from error


class RecordType(QiecModel):
    """The type of records whose fields are the entries of a row.

    Parameters
    ----------
    row
        The fields: one value of each labelled type.
    tag
        The serialization discriminator; always ``"record_type"``.
    """

    row: TypeRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["record_type"] = "record_type"


class VariantType(QiecModel):
    """The type of variants whose alternatives are the entries of a row.

    Parameters
    ----------
    row
        The alternatives: a value is one label with a payload of its type.
    tag
        The serialization discriminator; always ``"variant_type"``.
    """

    row: TypeRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["variant_type"] = "variant_type"


type TypeExpr = (
    TypeVariable
    | TypeApplication
    | FunctionType
    | EqualityType
    | RecordType
    | VariantType
)
"""A type: a variable, an application, a function, an equality, a record, or a variant."""


type AxisType = TypeExpr
"""What a named tensor axis ranges over: a finite type.

A finite index sort is no axis type of its own: in a type position it
denotes the type of its elements, the closed family of its nullary
constructors, and an axis written with its name ranges over that type."""


def is_type(argument: StaticArgument) -> TypeIs[TypeExpr]:
    """Whether a static argument is a type, rather than an index, row or effect.

    Parameters
    ----------
    argument : StaticArgument
        A static argument.

    Returns
    -------
    TypeIs[TypeExpr]
        True for an instance of one of the kernel's type classes.
    """
    return isinstance(
        argument,
        TypeVariable
        | TypeApplication
        | FunctionType
        | EqualityType
        | RecordType
        | VariantType,
    )


class AxisExtent(IndexLiteral):
    """The extent of a tensor axis named by a finite type.

    The inherited `value` gives the axis's cardinality and `sort` is
    always `Nat`. The dimension ranges over the elements of `axis` in
    their canonical order. Positional dimensions are plain literals and variables,
    which is the ``Fin n`` case. Because the name is part of the
    dimension, every computation on shapes (slicing, broadcasting, a
    comprehension's extent, a plate's size) carries it unchanged, and two
    tensors over different finite types of one cardinality have different
    types.

    A record type is known by its fields, so the name an axis is written
    with, such as a declared record's, is kept as a display label: data
    and transpile targets name the axis by it. The label is not part of
    the type: two extents over one type are equal whatever their labels,
    and content hashes drop it.

    Parameters
    ----------
    axis
        The finite type the axis ranges over.
    label
        The name the axis is written with where it is used, or ``None``
        for an axis written as a type expression.
    tag
        The serialization discriminator; always ``"axis_extent"``.
    """

    axis: AxisType = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    label: str | None = None
    tag: Literal["axis_extent"] = "axis_extent"  # type: ignore[assignment]

    def _local_key(self) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Key the fields that define the axis, leaving out its label.

        Returns
        -------
        tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]
            The cardinality, sort, and type ranged over.
        """
        return self._comparison_key(self.value, self.sort, self.axis, self.tag)

    @dx.model_validator()
    def _validate_axis(self) -> None:
        """Reject an extent that is not a natural-number count.

        Raises
        ------
        ValueError
            If the sort is not `Nat` or the value is not a nonnegative
            integer.
        """
        if not isinstance(self.sort, NatSort):
            raise ValueError("an axis extent has the Nat sort")
        if isinstance(self.value, bool) or not isinstance(self.value, int):
            raise ValueError("an axis extent is an integer cardinality")


class AbstractAxisExtent(QiecModel):
    """A dimension over a finite type whose cardinality is not a number here.

    The type either reaches an abstract alphabet, such as a variant over
    two alphabets of a functor's parameters, whose cardinality only the
    module realizing it fixes; or it is built from ``Fin`` types whose
    extents are static variables, such as ``Fin n * Bool``. Either way its
    cardinality is a size polynomial, in the static variables and in the
    sizes of the abstract alphabets it reaches, each an atom
    (`size_atom`). The checking program compares the nominal axis. The
    linked program elaborates the same authored types with a concrete
    extent and coordinates, and an instantiation that makes a size
    polynomial a number makes the dimension an
    [`AxisExtent`][quivers.qiec.types.AxisExtent] (`settled_dimension`).

    Parameters
    ----------
    axis
        The type ranged over: an abstract alphabet, or a family, record,
        variant, product, or sum that reaches one or a symbolic ``Fin``.
    size
        The cardinality as a size polynomial. It is determined by the
        axis, so it is not part of the dimension's identity.
    label
        The axis's source name when it differs from the alphabet's name.
    sort
        The kind of the extent, always Nat.
    tag
        The serialization discriminator.
    """

    axis: TypeApplication | RecordType | VariantType = dx.field(
        opaque=True, extras=OPAQUE_BY_VALUE
    )
    size: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    label: str | None = None
    sort: NatSort = dx.field(default=NAT, opaque=True, extras=OPAQUE_BY_VALUE)
    tag: Literal["abstract_axis_extent"] = "abstract_axis_extent"

    def _local_key(self) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Key the nominal axis independently of how it was written.

        Returns
        -------
        tuple
            The comparison keys for the nominal axis and extent tag.
        """
        return self._comparison_key(self.axis, self.tag)


def settled_dimension(dimension: IndexTerm) -> IndexTerm:
    """A dimension with a size polynomial that is a number, made closed.

    Parameters
    ----------
    dimension : IndexTerm
        A tensor dimension, typically just instantiated.

    Returns
    -------
    IndexTerm
        The [`AxisExtent`][quivers.qiec.types.AxisExtent] of an abstract
        dimension whose size is now a literal; the dimension itself
        otherwise.
    """
    if (
        isinstance(dimension, AbstractAxisExtent)
        and isinstance(dimension.size, IndexLiteral)
        and not isinstance(dimension.size, AxisExtent)
        and isinstance(dimension.size.value, int)
    ):
        return AxisExtent(
            value=dimension.size.value,
            sort=NAT,
            axis=dimension.axis,
            label=dimension.label,
        )
    return dimension


def size_atom(family: TypeApplication) -> IndexVariable:
    """The size of an abstract family, as an atom of the size polynomials.

    The number of elements of a family a module leaves abstract is fixed
    only by the module realizing it, so where it is abstract the size is a
    variable that no binder introduces and no substitution replaces. It is
    keyed by the family itself: two atoms are one exactly when their
    families are one type, so sizes reached by two paths to one family
    agree, and sizes of two families never do.

    Parameters
    ----------
    family : TypeApplication
        The abstract family, applied to no arguments.

    Returns
    -------
    IndexVariable
        The atom, named ``|F|`` after the family's stored name ``F``.
    """
    return IndexVariable(name=f"|{family.constructor.name}|", sort=NAT, size_of=family)


def size_atoms(term: IndexTerm) -> tuple[IndexVariable, ...]:
    """The atoms standing for abstract families' sizes in a size term.

    Parameters
    ----------
    term : IndexTerm
        A ``Nat`` index term.

    Returns
    -------
    tuple[IndexVariable, ...]
        Each atom the term mentions, once, in order of first mention.
    """
    found: dict[IndexVariable, None] = {}
    pending: list[IndexTerm] = [term]
    while pending:
        current = pending.pop()
        if isinstance(current, IndexVariable):
            if current.size_of is not None:
                found[current] = None
        elif isinstance(current, IndexProduct):
            pending.extend(reversed(current.factors))
        elif isinstance(current, IndexSum):
            pending.extend(reversed(current.terms))
        elif isinstance(current, AbstractAxisExtent):
            pending.append(current.size)
    return tuple(found)


class EffectVariable(QiecModel):
    """A variable standing for an effect interface application.

    Parameters
    ----------
    name
        The variable's display name.
    identity
        The rigid identity of a case branch's skolem, or ``None`` for a
        declaration binder matched by name.
    tag
        The serialization discriminator; always ``"effect_variable"``.
    """

    name: str
    identity: StaticVariableId | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["effect_variable"] = "effect_variable"

    def _local_key(self) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Key the fields that define this kernel object's identity.

        Returns
        -------
        tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]
            Its nominal fields and recursively compared children.
        """
        return self._comparison_key(
            self.identity if self.identity is not None else self.name
        )


class EffectRef(QiecModel):
    """One closed effect interface application.

    Parameters
    ----------
    id
        The stable identity of the interface declaration.
    name
        The interface's display name.
    arguments
        The arguments instantiating the interface's telescope, in order.
    tag
        The serialization discriminator; always ``"effect_ref"``.
    """

    id: EffectId = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    name: str
    arguments: tuple[StaticArgument, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tag: Literal["effect_ref"] = "effect_ref"

    def _local_key(self) -> tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]:
        """Key the fields that define this kernel object's identity.

        Returns
        -------
        tuple[tuple[Hashable, ...], tuple[ValueModel, ...]]
            Its nominal fields and recursively compared children.
        """
        return self._comparison_key(self.id, self.arguments)


type StaticArgument = TypeExpr | TypeRow | IndexTerm | EffectRef | EffectVariable
"""Anything a telescope binder may be instantiated at: a type, a row, an index, or an effect."""


UNIT = TypeApplication(constructor=TypeConstructorRef.builtin("Unit"))
"""The unit type, inhabited by ``None`` alone."""
BOOL = TypeApplication(constructor=TypeConstructorRef.builtin("Bool"))
"""The Boolean type."""
INT = TypeApplication(constructor=TypeConstructorRef.builtin("Int"))
"""The integer type."""
REAL = TypeApplication(constructor=TypeConstructorRef.builtin("Real"))
"""The real-number type."""
COMPLEX = TypeApplication(constructor=TypeConstructorRef.builtin("Complex"))
"""The complex-number type, a pair of reals with the field operations of ℂ."""
STRING = TypeApplication(constructor=TypeConstructorRef.builtin("String"))
"""The string type."""


def scalar_sort_type(sort: IndexSort) -> TypeApplication | None:
    """The type of the values of a scalar index sort.

    Parameters
    ----------
    sort : IndexSort
        An index sort.

    Returns
    -------
    TypeApplication or None
        ``Int`` for a natural-number or an integer sort, ``String`` for a
        string sort, and ``None`` for a sort whose indices are terms,
        shapes or contexts.
    """
    if isinstance(sort, NatSort | IntSort):
        return INT
    if isinstance(sort, TextSort):
        return STRING
    return None


SCALAR_TYPES: Mapping[str, TypeApplication] = MappingProxyType(
    {
        "Unit": UNIT,
        "Bool": BOOL,
        "Int": INT,
        "Real": REAL,
        "Complex": COMPLEX,
        "String": STRING,
    }
)
"""The nullary builtin value types a source may name without declaring them."""


def product_type(*components: TypeExpr) -> TypeApplication:
    """Construct the canonical finite-product type of the given arity.

    Parameters
    ----------
    components : TypeExpr
        The component types, in order.

    Returns
    -------
    TypeApplication
        The product. Its constructor identity derives from the arity, so
        every two-component product in every module is the same type
        constructor and two products of different arity are different
        ones.
    """

    arity = len(components)
    constructor = TypeConstructorRef(
        id=TypeId.derive("builtin", "Product", arity),
        name=f"Product{arity}",
        telescope=tuple(
            TypeBinder(name=f"item{position}") for position in range(arity)
        ),
    )
    return TypeApplication(constructor=constructor, arguments=components)


def sum_type(*summands: TypeExpr) -> TypeApplication:
    """Construct the positional sum of finite types, in the written order.

    The sum ``A_0 + ... + A_m`` is the coproduct of its summands: an
    element is one summand's element together with that summand's
    position. Its elements are laid out summand by summand in the written
    order, so the sum is not the variant over the same types, whose
    alternatives are ordered by label.

    Parameters
    ----------
    summands : TypeExpr
        The summand types, in order; at least two.

    Returns
    -------
    TypeApplication
        The sum. Its constructor identity derives from the arity, as a
        product's does, so ``(A + B) + C`` and ``A + B + C`` are different,
        isomorphic types.

    Raises
    ------
    ValueError
        If fewer than two summands are given.
    """
    arity = len(summands)
    if arity < 2:
        raise ValueError(f"a sum has at least two summands, got {arity}")
    constructor = TypeConstructorRef(
        id=TypeId.derive("builtin", "Sum", arity),
        name=f"Sum{arity}",
        telescope=tuple(
            TypeBinder(name=f"summand{position}") for position in range(arity)
        ),
    )
    return TypeApplication(constructor=constructor, arguments=summands)


def sum_summands(type_: TypeExpr) -> tuple[StaticArgument, ...] | None:
    """The summands of a positional sum type.

    Parameters
    ----------
    type_ : TypeExpr
        A type.

    Returns
    -------
    tuple[StaticArgument, ...] or None
        The summands in order, or ``None`` when the type is not a sum.
    """
    if not isinstance(type_, TypeApplication):
        return None
    arity = len(type_.arguments)
    if arity < 2 or type_.constructor.id != TypeId.derive("builtin", "Sum", arity):
        return None
    return type_.arguments


FIN_CONSTRUCTOR = TypeConstructorRef(
    id=TypeId.derive("builtin", "Fin"),
    name="Fin",
    telescope=(IndexBinder(name="n", sort=NAT),),
)
"""``Fin n``: the naturals below ``n``, in their order."""


def fin_type(extent: IndexTerm) -> TypeApplication:
    """The finite type of the naturals below an extent.

    Parameters
    ----------
    extent : IndexTerm
        A ``Nat`` index term: a literal, a static variable, or a size
        polynomial.

    Returns
    -------
    TypeApplication
        ``Fin extent``. Two such types are equal exactly when their
        extents have one normal form.
    """
    return TypeApplication(constructor=FIN_CONSTRUCTOR, arguments=(extent,))


def fin_extent(type_: TypeExpr) -> IndexTerm | None:
    """The extent of a ``Fin`` type.

    Parameters
    ----------
    type_ : TypeExpr
        A type.

    Returns
    -------
    IndexTerm or None
        ``n`` for ``Fin n``; ``None`` for any other type.

    Raises
    ------
    TypeError
        If the type applies ``Fin`` to something other than one index
        term, which no well-formed type does.
    """
    if not isinstance(type_, TypeApplication) or type_.constructor != FIN_CONSTRUCTOR:
        return None
    if len(type_.arguments) != 1 or not isinstance(
        type_.arguments[0],
        IndexVariable | IndexLiteral | IndexSum | IndexProduct | IndexInstantiation,
    ):
        raise TypeError(f"Fin takes one Nat index, got {type_.arguments!r}")
    return type_.arguments[0]


def static_kind(term: StaticArgument) -> Kind:
    """Return the outer kind of a static term.

    Index sorts are deliberately not collapsed into ``Type``: callers that
    validate an index binder compare the term's concrete ``sort`` separately.

    Parameters
    ----------
    term : StaticArgument
        The static term to classify.

    Returns
    -------
    Kind
        The term's kind.

    Raises
    ------
    TypeError
        If the term is an index, which carries a sort rather than a kind.
        Raising rather than returning a placeholder is what keeps a
        caller from comparing an index against a kind and finding them
        equal.
    """

    if isinstance(term, (EffectRef, EffectVariable)):
        return EFFECT
    if isinstance(term, TypeVariable):
        return term.kind
    if isinstance(term, TypeRow):
        return DATA_ROW
    if isinstance(
        term, (TypeApplication, FunctionType, EqualityType, RecordType, VariantType)
    ):
        return TYPE
    raise TypeError("index terms have a sort, not a QIEC kind")


def index_sort(term: IndexTerm) -> IndexSort:
    """Return an index term's sort, checking shape dimensions.

    Parameters
    ----------
    term : IndexTerm
        The index whose sort is wanted.

    Returns
    -------
    IndexSort
        The term's sort. A shape reports its concrete rank, which is what
        lets a rank-polymorphic binder accept it while a binder of a
        fixed rank does not.

    Raises
    ------
    TypeError
        If a shape dimension is not of `Nat` sort. A dimension is a
        count, so admitting anything else would let a shape be indexed by
        a value that cannot be one.
    """

    if isinstance(term, ShapeIndex):
        for dimension in term.dimensions:
            if index_sort(dimension) != NAT:
                raise TypeError("shape dimensions must have Nat sort")
        return ShapeSort(rank=len(term.dimensions))
    return term.sort


def _sort_matches(expected: object, actual: object) -> bool:
    """Whether an index of one sort satisfies a binder of another.

    Parameters
    ----------
    expected : object
        The sort the binder declares.
    actual : object
        The sort the supplied index carries.

    Returns
    -------
    bool
        True when the index is acceptable. Sorts match exactly, except
        that a shape sort of unspecified rank accepts any rank, which is
        what makes a rank-polymorphic binder usable.
    """
    if isinstance(expected, ShapeSort) and isinstance(actual, ShapeSort):
        return expected.rank is None or expected.rank == actual.rank
    return expected == actual


def validate_static_argument(term: StaticArgument) -> None:
    """Recursively validate one intrinsically kinded static argument.

    Parameters
    ----------
    term : StaticArgument
        The static term to validate, together with everything nested in
        it.

    Raises
    ------
    TypeError
        If a term is of a class that cannot appear in a static position.
    ValueError
        If an application is ill-kinded, or an index constructor is
        applied at the wrong arity.
    """
    if isinstance(
        term,
        TypeVariable
        | EffectVariable
        | IndexVariable
        | IndexLiteral
        | AbstractAxisExtent,
    ):
        return
    if isinstance(term, TypeApplication):
        check_static_arguments(term.constructor.telescope, term.arguments)
        return
    if isinstance(term, FunctionType):
        validate_static_argument(term.parameter)
        validate_static_argument(term.result)
        if static_kind(term.parameter) != TYPE:
            raise TypeError("function parameter must have Type kind")
        if static_kind(term.result) != TYPE:
            raise TypeError("function result must have Type kind")
        for entry in term.effects.entries:
            validate_static_argument(entry.effect)
        return
    if isinstance(term, RecordType | VariantType):
        validate_static_argument(term.row)
        return
    if isinstance(term, TypeRow):
        for field in term.fields:
            validate_static_argument(field.type)
            if static_kind(field.type) != TYPE:
                raise TypeError(f"row label {field.label!r} must carry a type")
        return
    if isinstance(term, EqualityType):
        validate_static_argument(term.left)
        validate_static_argument(term.right)
        index_kinds = (
            NatSort,
            TextSort,
            IntSort,
            ShapeSort,
            ContextSort,
            UserIndexSort,
        )
        index_nodes = (
            IndexVariable,
            IndexLiteral,
            AbstractAxisExtent,
            IndexConstructor,
            IndexInstantiation,
            IndexSum,
            IndexProduct,
            ShapeIndex,
        )
        if isinstance(term.kind, index_kinds):
            if not isinstance(term.left, index_nodes) or not isinstance(
                term.right, index_nodes
            ):
                raise TypeError("index equality endpoints must be index terms")
            if not _sort_matches(term.kind, index_sort(term.left)) or not _sort_matches(
                term.kind, index_sort(term.right)
            ):
                raise TypeError("index equality endpoint has the wrong sort")
        elif (
            static_kind(term.left) != term.kind or static_kind(term.right) != term.kind
        ):
            raise TypeError("equality endpoint has the wrong kind")
        return
    if isinstance(term, EffectRef):
        for argument in term.arguments:
            validate_static_argument(argument)
        return
    if isinstance(term, IndexSum):
        for argument in term.terms:
            validate_static_argument(argument)
        return
    if isinstance(term, IndexProduct):
        for factor in term.factors:
            validate_static_argument(factor)
        return
    if isinstance(term, IndexConstructor):
        for argument in term.arguments:
            validate_static_argument(argument)
        index_sort(term)
        return
    if isinstance(term, IndexInstantiation):
        for part in (term.body, *term.values):
            validate_static_argument(part)
        return
    if isinstance(term, ShapeIndex):
        index_sort(term)
        for dimension in term.dimensions:
            validate_static_argument(dimension)
        return
    raise TypeError(f"unknown static argument {term!r}")


class StaticArgumentError(TypeError):
    """A static argument does not fit the binder it instantiates.

    Parameters
    ----------
    message : str
        What does not fit.
    code : str
        The published diagnostic code of the condition.
    """

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


def check_static_arguments(
    telescope: Telescope,
    arguments: tuple[StaticArgument, ...],
) -> tuple[
    tuple[tuple[str, TypeExpr | TypeRow], ...],
    tuple[tuple[str, IndexTerm], ...],
    tuple[tuple[str, EffectRef | EffectVariable], ...],
]:
    """Kind-check static arguments against a telescope and classify them.

    Parameters
    ----------
    telescope : Telescope
        The binders the arguments instantiate, in order.
    arguments : tuple[StaticArgument, ...]
        One argument per binder.

    Returns
    -------
    tuple[tuple[tuple[str, TypeExpr | TypeRow], ...], tuple[tuple[str, IndexTerm], ...], tuple[tuple[str, EffectRef | EffectVariable], ...]]
        The type and row, index, and effect bindings the arguments make,
        each paired with its binder's name, in telescope order.

    Raises
    ------
    StaticArgumentError
        If the counts differ, an argument is of the wrong static class
        for its binder, or an argument is of the wrong kind or index
        sort.
    ValueError
        If a nested application is ill-kinded, or an index constructor is
        applied at the wrong arity.
    """
    if len(telescope) != len(arguments):
        raise StaticArgumentError(
            f"expected {len(telescope)} static arguments, got {len(arguments)}",
            "qiec-call-arity",
        )

    types: list[tuple[str, TypeExpr | TypeRow]] = []
    indices: list[tuple[str, IndexTerm]] = []
    effects: list[tuple[str, EffectRef | EffectVariable]] = []
    for binder, argument in zip(telescope, arguments, strict=True):
        validate_static_argument(argument)
        if isinstance(binder, TypeBinder):
            if not isinstance(
                argument,
                (
                    TypeVariable,
                    TypeApplication,
                    FunctionType,
                    EqualityType,
                    RecordType,
                    VariantType,
                    TypeRow,
                ),
            ):
                raise StaticArgumentError(
                    f"{binder.name!r} expects a type argument", "qiec-kind"
                )
            if static_kind(argument) != binder.kind:
                raise StaticArgumentError(
                    f"type argument for {binder.name!r} has wrong kind", "qiec-kind"
                )
            types.append((binder.name, argument))
        elif isinstance(binder, IndexBinder):
            if not isinstance(
                argument,
                (IndexVariable, AbstractAxisExtent, IndexConstructor, ShapeIndex),
            ) and not hasattr(argument, "sort"):
                raise StaticArgumentError(
                    f"{binder.name!r} expects an index argument", "qiec-kind"
                )
            actual_sort = index_sort(argument)  # type: ignore[arg-type]
            if not _sort_matches(binder.sort, actual_sort):
                raise StaticArgumentError(
                    f"index argument for {binder.name!r} has sort {actual_sort!r}, "
                    f"expected {binder.sort!r}",
                    "qiec-index",
                )
            indices.append((binder.name, argument))  # type: ignore[arg-type]
        elif isinstance(binder, EffectBinder):
            if not isinstance(argument, (EffectRef, EffectVariable)):
                raise StaticArgumentError(
                    f"{binder.name!r} expects an effect argument", "qiec-kind"
                )
            effects.append((binder.name, argument))
        else:  # pragma: no cover - closed binder union
            raise TypeError(f"unknown telescope binder {binder!r}")
    return tuple(types), tuple(indices), tuple(effects)


def as_stored(name: str) -> str:
    """A name as it is stored, the spelling a rendering uses by default.

    Parameters
    ----------
    name : str
        A name.

    Returns
    -------
    str
        The name unchanged.
    """
    return name


def _stored_row(row: EffectRow) -> str:
    """An effect row with each instance written as its stable identifier.

    Parameters
    ----------
    row : EffectRow
        The row to render.

    Returns
    -------
    str
        The row's entries and tail in ``!{`` and ``}``.
    """
    return "!{" + render_row_entries(row) + "}"


def render_static(
    term: StaticArgument,
    spell: Callable[[str], str] = as_stored,
    arrow_row: Callable[[EffectRow], str] = _stored_row,
) -> str:
    """Render a static term in the surface spelling.

    Parameters
    ----------
    term : StaticArgument
        The type, index, or effect term to render.
    spell : Callable[[str], str]
        How a type, constructor, index sort, or variable name is written;
        the name as stored by default.
    arrow_row : Callable[[EffectRow], str]
        How a function type's effect row is written, its
        instances by their stable identifiers by default.

    Returns
    -------
    str
        A readable rendering: a constructor applied to its arguments in
        brackets, with shape arguments in parentheses after them; an
        arrow for a function type; an equality with ``~``; a shape as a
        bracketed dimension list; an index constructor as a call.

    Raises
    ------
    TypeError
        If the term is not a static term.
    """
    if isinstance(term, IndexVariable) and term.size_of is not None:
        return f"|{render_axis(term.size_of, spell, arrow_row)}|"
    if isinstance(term, TypeVariable | EffectVariable | IndexVariable):
        return spell(term.name)
    if isinstance(term, AxisExtent | AbstractAxisExtent):
        return render_axis(term.axis, spell, arrow_row)
    if isinstance(term, IndexLiteral):
        return str(term.value)
    if isinstance(term, IndexProduct):
        rendered = render_static(term.factors[0], spell, arrow_row)
        for factor in term.factors[1:]:
            rendered = f"nat_mul({rendered}, {render_static(factor, spell, arrow_row)})"
        return rendered
    if isinstance(term, IndexSum):
        parts = [render_static(variable, spell, arrow_row) for variable in term.terms]
        if term.constant:
            parts.append(str(term.constant))
        rendered = parts[0]
        for part in parts[1:]:
            rendered = f"nat_add({rendered}, {part})"
        return rendered
    if isinstance(term, IndexConstructor):
        if not term.arguments:
            return spell(term.name)
        inner = ", ".join(
            render_static(argument, spell, arrow_row) for argument in term.arguments
        )
        return f"{spell(term.name)}({inner})"
    if isinstance(term, IndexInstantiation):
        body = render_static(term.body, spell, arrow_row)
        if not term.values:
            return body
        inner = ", ".join(
            render_static(value, spell, arrow_row) for value in term.values
        )
        return f"{body}[{inner}]"
    if isinstance(term, ShapeIndex):
        inner = ", ".join(
            render_static(dimension, spell, arrow_row) for dimension in term.dimensions
        )
        return f"[{inner}]"
    if isinstance(term, TypeApplication) and term.constructor == FIN_CONSTRUCTOR:
        (extent,) = term.arguments
        return f"Fin {render_static(extent, spell, arrow_row)}"
    summands = sum_summands(term) if isinstance(term, TypeApplication) else None
    if summands is not None:
        return (
            "("
            + " + ".join(_render_part(item, spell, arrow_row) for item in summands)
            + ")"
        )
    if (
        isinstance(term, TypeApplication)
        and term.constructor.id == _TENSOR_ID
        and len(term.arguments) == 2
        and isinstance(term.arguments[1], ShapeIndex)
        and term.arguments[1].dimensions
    ):
        element = term.arguments[0]
        rendered = render_static(element, spell, arrow_row)
        if isinstance(element, FunctionType | EqualityType) or (
            isinstance(element, TypeApplication)
            and element.constructor == FIN_CONSTRUCTOR
        ):
            rendered = f"({rendered})"
        axes = ", ".join(
            _render_dimension(item, spell, arrow_row)
            for item in term.arguments[1].dimensions
        )
        return f"{rendered}[{axes}]"
    if isinstance(term, TypeApplication | EffectRef):
        name = spell(
            term.constructor.name if isinstance(term, TypeApplication) else term.name
        )
        statics = [
            render_static(argument, spell, arrow_row)
            for argument in term.arguments
            if not isinstance(argument, ShapeIndex)
        ]
        shapes = [
            render_static(argument, spell, arrow_row)
            for argument in term.arguments
            if isinstance(argument, ShapeIndex)
        ]
        rendered = name
        if statics:
            rendered += f"[{', '.join(statics)}]"
        if shapes:
            rendered += f"({', '.join(shapes)})"
        return rendered
    if isinstance(term, FunctionType):
        parameter = render_static(term.parameter, spell, arrow_row)
        if isinstance(term.parameter, FunctionType):
            parameter = f"({parameter})"
        rendered = f"{parameter} -> {render_static(term.result, spell, arrow_row)}"
        if term.effects.entries or term.effects.tail is not None:
            rendered += " " + arrow_row(term.effects)
        return rendered
    if isinstance(term, TypeRow):
        return render_row_fields(term, ", ", spell, arrow_row)
    if isinstance(term, RecordType):
        return "{" + render_row_fields(term.row, ", ", spell, arrow_row) + "}"
    if isinstance(term, VariantType):
        return "<" + render_row_fields(term.row, ", ", spell, arrow_row) + ">"
    if isinstance(term, EqualityType):
        return f"{render_static(term.left, spell, arrow_row)} ~ {render_static(term.right, spell, arrow_row)}"
    raise TypeError(f"not a static term: {term!r}")


def render_sort(sort: IndexSort, spell: Callable[[str], str] = as_stored) -> str:
    """Render an index sort in the surface spelling.

    Parameters
    ----------
    sort : IndexSort
        The sort.
    spell : Callable[[str], str]
        How the name of a declared sort or signature is written; the name
        as stored by default.

    Returns
    -------
    str
        ``Nat``, ``Int``, ``String``, ``Shape`` with its rank in brackets
        when it is fixed, ``Context[signature]``, or a declared sort's name.

    Raises
    ------
    TypeError
        If the value is not an index sort.
    """
    if isinstance(sort, NatSort):
        return "Nat"
    if isinstance(sort, IntSort):
        return "Int"
    if isinstance(sort, TextSort):
        return "String"
    if isinstance(sort, ShapeSort):
        return "Shape" if sort.rank is None else f"Shape[{sort.rank}]"
    if isinstance(sort, ContextSort):
        return f"Context[{spell(sort.signature)}]"
    if isinstance(sort, UserIndexSort):
        return spell(sort.name)
    raise TypeError(f"not an index sort: {sort!r}")


def render_telescope(
    telescope: Telescope, spell: Callable[[str], str] = as_stored
) -> str:
    """Render a static telescope as a bracketed binder list.

    Parameters
    ----------
    telescope : Telescope
        The binders, in order.
    spell : Callable[[str], str]
        How the name of a declared sort is written; the name as stored by
        default.

    Returns
    -------
    str
        ``[a : Type, n : Nat]``, or the empty string for no binders. An
        arrow kind is written ``Type -> Type`` and an effect binder
        ``e : Effect``.
    """
    rendered = []
    for binder in telescope:
        if isinstance(binder, IndexBinder):
            sort = render_sort(binder.sort, spell)
        elif isinstance(binder, TypeBinder):
            sort = "Type"
            kind = binder.kind
            while isinstance(kind, ArrowKind):
                sort = f"Type -> {sort}"
                kind = kind.codomain
        else:
            sort = "Effect"
        rendered.append(f"{binder.name} : {sort}")
    return f"[{', '.join(rendered)}]" if rendered else ""


_TENSOR_ID = TypeId.derive("builtin", "Tensor")
"""The identity of the builtin tensor constructor, which renders as axes."""


def axis_name(dimension: IndexTerm, spell: Callable[[str], str] = as_stored) -> str:
    """The name of one dimension as data and targets spell it.

    Parameters
    ----------
    dimension : IndexTerm
        A tensor dimension.
    spell : Callable[[str], str]
        How a stored label, type or sort name in the dimension's rendering
        is written (see `render_static`); the name as stored by default.

    Returns
    -------
    str
        The name a named axis is written with, else the rendering of its
        type, or ``Fin n`` for a positional one.
    """
    if isinstance(dimension, AxisExtent | AbstractAxisExtent):
        if dimension.label is not None:
            return spell(dimension.label)
        return render_axis(dimension.axis, spell)
    return f"Fin {render_static(dimension, spell)}"


def render_axis(
    axis: AxisType,
    spell: Callable[[str], str] = as_stored,
    arrow_row: Callable[[EffectRow], str] = _stored_row,
) -> str:
    """Render what a named axis ranges over, as a tensor type spells it.

    Parameters
    ----------
    axis : AxisType
        A finite type.
    spell : Callable[[str], str]
        How a name is written (see `render_static`).
    arrow_row : Callable[[EffectRow], str]
        How a function type's effect row is written, its
        instances by their stable identifiers by default.

    Returns
    -------
    str
        The type's rendering; a product renders with
        ``*`` and a sum with ``+`` between its parts, parenthesized.
    """
    if (
        isinstance(axis, TypeApplication)
        and axis.constructor.id
        == TypeId.derive("builtin", "Product", len(axis.arguments))
        and len(axis.arguments) >= 2
    ):
        return (
            "("
            + " * ".join(
                _render_part(item, spell, arrow_row) for item in axis.arguments
            )
            + ")"
        )
    return render_static(axis, spell, arrow_row)


def _render_part(
    part: StaticArgument,
    spell: Callable[[str], str],
    arrow_row: Callable[[EffectRow], str],
) -> str:
    """Render one part of a compound axis type.

    Parameters
    ----------
    part : StaticArgument
        A component of a product or a summand of a sum.
    spell : Callable[[str], str]
        How a name is written (see `render_static`).
    arrow_row : Callable[[EffectRow], str]
        How a function type's effect row is written (see
        `render_static`).

    Returns
    -------
    str
        A compound part as an axis, anything else as a static term.
    """
    if isinstance(part, TypeApplication):
        return render_axis(part, spell, arrow_row)
    return render_static(part, spell, arrow_row)


def _render_dimension(
    dimension: IndexTerm,
    spell: Callable[[str], str],
    arrow_row: Callable[[EffectRow], str],
) -> str:
    """Render one tensor dimension as the axis it is written as.

    Parameters
    ----------
    dimension : IndexTerm
        A named axis's extent, or a positional extent.
    spell : Callable[[str], str]
        How a name is written (see `render_static`).
    arrow_row : Callable[[EffectRow], str]
        How a function type's effect row is written (see
        `render_static`).

    Returns
    -------
    str
        The axis's type for a named dimension, ``Fin n`` for a positional
        one.
    """
    if isinstance(dimension, AxisExtent | AbstractAxisExtent):
        return render_axis(dimension.axis, spell, arrow_row)
    return f"Fin {render_static(dimension, spell, arrow_row)}"


def render_row_entries(row: EffectRow) -> str:
    """Render an effect row's instances and tail without delimiters.

    Parameters
    ----------
    row : EffectRow
        The row to render.

    Returns
    -------
    str
        Each instance's stable identifier, then ``| tail`` for an open row.
    """
    entries = ", ".join(str(entry.instance) for entry in row.entries)
    if row.tail is None:
        return entries
    return f"{entries} | {row.tail.name}" if entries else f"| {row.tail.name}"


def render_row_fields(
    row: TypeRow,
    separator: str,
    spell: Callable[[str], str] = as_stored,
    arrow_row: Callable[[EffectRow], str] = _stored_row,
) -> str:
    """Render a row's entries and tail without delimiters.

    Parameters
    ----------
    row : TypeRow
        The row to render.
    separator : str
        What separates two entries.
    spell : Callable[[str], str]
        How a name inside an entry's type is written (see `render_static`).
    arrow_row : Callable[[EffectRow], str]
        How a function type's effect row is written, its
        instances by their stable identifiers by default.

    Returns
    -------
    str
        ``label : type`` per entry in canonical order, then ``| tail`` for
        an open row; a ``Unit`` payload is written as the bare label.
    """
    entries = separator.join(
        field.label
        if field.type == UNIT
        else f"{field.label} : {render_static(field.type, spell, arrow_row)}"
        for field in row.fields
    )
    if row.tail is None:
        return entries
    return f"{entries} | {row.tail.name}" if entries else f"| {row.tail.name}"


__all__ = [
    "BOOL",
    "fin_extent",
    "fin_type",
    "sum_summands",
    "sum_type",
    "COMPLEX",
    "EffectRef",
    "EffectVariable",
    "EqualityType",
    "FunctionType",
    "INT",
    "IndexConstructor",
    "IndexInstantiation",
    "instantiate_indices",
    "shift_bound",
    "substitute_bound",
    "IndexProduct",
    "IndexSum",
    "add_indices",
    "shift_index",
    "IndexLiteral",
    "AxisExtent",
    "AbstractAxisExtent",
    "AxisType",
    "IndexTerm",
    "IndexVariable",
    "REAL",
    "RecordType",
    "RowField",
    "SCALAR_TYPES",
    "STRING",
    "ShapeIndex",
    "StaticArgument",
    "TypeApplication",
    "TypeConstructorRef",
    "TypeExpr",
    "TypeRow",
    "TypeVariable",
    "UNIT",
    "VariantType",
    "check_static_arguments",
    "index_sort",
    "index_variables",
    "map_index_variables",
    "divide_indices",
    "multiply_indices",
    "product_type",
    "bind_effect_rows",
    "render_row_entries",
    "axis_name",
    "render_axis",
    "render_row_fields",
    "render_sort",
    "render_static",
    "render_telescope",
    "static_kind",
    "validate_static_argument",
]


def bind_effect_rows(row_class: type[EffectRow]) -> None:
    """Make the forward reference to the effect row resolvable.

    The effect calculus imports this module, so the row a function type
    carries is named here by a forward reference, which
    :mod:`quivers.qiec.effects` resolves once it has defined the class.

    Parameters
    ----------
    row_class : type[EffectRow]
        The effect-row record class.
    """
    globals()["EffectRow"] = row_class
