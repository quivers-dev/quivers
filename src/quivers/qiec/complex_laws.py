"""Complex families drawn through the real families they are built from.

A complex normal vector ``z`` in ``C^n`` is a real normal vector in
``R^{2n}``: its real parts and then its imaginary parts, the coordinates
`ComplexVectorTransform` maps onto ``z``, are jointly normal with mean
``(Re mu, Im mu)`` and covariance

    1/2 [[Re(G + C), Im(C - G)], [Im(G + C), Re(G - C)]]

for the covariance ``G`` and pseudo-covariance ``C``, and the complex
density is that real density, since both are stated against Lebesgue
measure on the parts. `real_constructions` rewrites a checked module so
every draw from and every density of such a family reads the real family
instead:

- a draw ``z <- sample ComplexNormal(...)`` becomes a draw of the
  coordinates from ``MultivariateNormal`` at the same site, and ``z`` the
  complex vector they make;
- the density of ``ComplexNormal(...)`` at a value becomes the density of
  the ``MultivariateNormal`` at the value's coordinates.

The rewritten module computes the same joint density in the same
coordinates, and every target that draws a multivariate normal draws it.
A family with no real construction is left as stated, for the target's
own refusal.
"""

from __future__ import annotations

from collections.abc import Callable

from quivers.qiec.canonical import (
    sampleable_type,
    sampled_element,
    site_type,
    tensor_shape,
    tensor_type,
)
from quivers.qiec.elimination import annotated_type, nodes, rewrite, substitute_locals
from quivers.qiec.families import family
from quivers.qiec.identifiers import SourceOrigin
from quivers.qiec.kinds import NAT
from quivers.qiec.module import QiecModule
from quivers.qiec.primitives import primitive
from quivers.qiec.terms import (
    Bind,
    Comprehension,
    Computation,
    DistributionValue,
    Gather,
    LetBinding,
    LiteralValue,
    Local,
    LogDensity,
    Perform,
    PlateShape,
    PrimitiveApplication,
    Reduction,
    Return,
    SiteValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    COMPLEX,
    INT,
    REAL,
    IndexLiteral,
    IndexTerm,
    TypeExpr,
)

#: The real family a complex family's coordinates are drawn from.
_MULTIVARIATE_NORMAL = family("MultivariateNormal")


class ComplexLawError(Exception):
    """A complex family whose real construction a call cannot state.

    Parameters
    ----------
    kind : str
        The refusal's kind, ``family:<name>``.
    reason : str
        Why the construction cannot be stated.
    """

    def __init__(self, kind: str, reason: str) -> None:
        super().__init__(f"{kind}: {reason}")
        self.kind = kind
        self.reason = reason


def real_constructions(module: QiecModule) -> QiecModule:
    """A module whose complex families are drawn through real ones.

    Parameters
    ----------
    module : QiecModule
        A checked, first-order module.

    Returns
    -------
    QiecModule
        The module itself when no draw or density reads a family with a
        real construction, else the module with each one rewritten.

    Raises
    ------
    ComplexLawError
        If a construction's extents are not literals.
    """
    names = {
        node.name
        for computation in module.computations
        for node in nodes(computation)
        if isinstance(node, Local)
    }
    constructions = _Constructions(names)
    computations = tuple(
        rewrite(computation, constructions.rule) for computation in module.computations
    )
    if computations == module.computations:
        return module
    return module.with_(computations=computations)


def _extent(term: IndexTerm, construct: str) -> int:
    """A literal extent as an integer.

    Parameters
    ----------
    term : IndexTerm
        The extent.
    construct : str
        The family, for the refusal.

    Returns
    -------
    int
        The extent.

    Raises
    ------
    ComplexLawError
        If the extent is not a literal.
    """
    if not isinstance(term, IndexLiteral):
        raise ComplexLawError(
            construct,
            "its real construction doubles the event axis, whose extent must "
            "be a literal",
        )
    return int(term.value)


class _Terms:
    """Scalar and tensor terms of one construction.

    Parameters
    ----------
    fresh : Callable[[str, TypeExpr], Local]
        A local of a name no binder of the module has.
    origin : SourceOrigin
        The origin each primitive application states.
    """

    def __init__(
        self, fresh: Callable[[str, TypeExpr], Local], origin: SourceOrigin
    ) -> None:
        self.fresh = fresh
        self._origin = origin
        self.bindings: list[LetBinding] = []

    def apply(self, name: str, *arguments: Value) -> PrimitiveApplication:
        """A primitive applied to scalars.

        Parameters
        ----------
        name : str
            The primitive.
        *arguments : Value
            Its scalar arguments.

        Returns
        -------
        PrimitiveApplication
            The application.
        """
        signature = primitive(name)
        return PrimitiveApplication(
            primitive=signature.id,
            name=name,
            arguments=arguments,
            result_type=signature.result,
            origin=self._origin,
        )

    @staticmethod
    def real(value: float) -> LiteralValue:
        """A real literal.

        Parameters
        ----------
        value : float
            The number.

        Returns
        -------
        LiteralValue
            The literal.
        """
        return LiteralValue(value=value, type=REAL)

    @staticmethod
    def integer(value: int) -> LiteralValue:
        """An integer literal.

        Parameters
        ----------
        value : int
            The number.

        Returns
        -------
        LiteralValue
            The literal.
        """
        return LiteralValue(value=value, type=INT)

    def share(self, value: Value) -> Value:
        """A value bound once around the construction and read by name.

        Parameters
        ----------
        value : Value
            The value.

        Returns
        -------
        Value
            A variable standing for it, or the value itself when it is a
            variable already.
        """
        if isinstance(value, Var):
            return value
        type_ = annotated_type(value)
        assert type_ is not None
        local = self.fresh("law", type_)
        self.bindings.append(LetBinding(binder=local, value=value))
        return Var(local=local)

    def entry(
        self, value: Value, extents: tuple[int, ...], indices: tuple[Value, ...]
    ) -> Value:
        """The scalar of a tensor at trailing-aligned indices.

        Parameters
        ----------
        value : Value
            A tensor whose dimensions align with the last of the indices.
        extents : tuple[int, ...]
            The extents the indices range over.
        indices : tuple[Value, ...]
            One index per extent.

        Returns
        -------
        Value
            The entry; an axis of extent one where the index ranges wider
            reads its only entry.
        """
        type_ = annotated_type(value)
        assert type_ is not None
        split = tensor_shape(type_)
        if split is None:
            return value
        element, dimensions = split
        own = tuple(_extent(term, "entry") for term in dimensions)
        offset = len(indices) - len(own)
        current = value
        for position, size in enumerate(own):
            index = indices[offset + position]
            if size == 1 and extents[offset + position] != 1:
                index = self.integer(0)
            rest = dimensions[position + 1 :]
            current = Gather(
                value=current,
                index=index,
                result_type=tensor_type(element, rest) if rest else element,
            )
        return current

    def tensor(
        self,
        element: TypeExpr,
        extents: tuple[int, ...],
        body: Callable[[tuple[Value, ...]], Value],
    ) -> Value:
        """A tensor of the given extents by its entry at each index.

        Parameters
        ----------
        element : TypeExpr
            The entries' type.
        extents : tuple[int, ...]
            The tensor's extents.
        body : Callable[[tuple[Value, ...]], Value]
            The entry at each index.

        Returns
        -------
        Value
            One comprehension per axis.
        """
        binders = tuple(self.fresh("axis", INT) for _ in extents)
        value = body(tuple(Var(local=binder) for binder in binders))
        for depth in range(len(extents) - 1, -1, -1):
            rest = tuple(IndexLiteral(value=size, sort=NAT) for size in extents[depth:])
            value = Comprehension(
                binder=binders[depth],
                extent=IndexLiteral(value=extents[depth], sort=NAT),
                body=value,
                result_type=tensor_type(element, rest),
            )
        return value

    def parts(self, value: Value) -> tuple[Value, Value]:
        """The real and imaginary parts of a scalar.

        Parameters
        ----------
        value : Value
            A real or complex scalar.

        Returns
        -------
        tuple[Value, Value]
            Its parts; a real scalar's imaginary part is zero.
        """
        if annotated_type(value) == COMPLEX:
            return self.apply("re", value), self.apply("im", value)
        return value, self.real(0.0)


#: The part (0 real, 1 imaginary) and sign each block of a real block
#: matrix reads, top-left, top-right, bottom-left and bottom-right.
type _Quadrants = tuple[
    tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]
]

#: Steps a computation takes before its own: each binds a local to the
#: computation's value, in order.
type _Steps = tuple[tuple[Local, Computation], ...]


class _Constructions:
    """The rewrite of each draw and density of a complex family.

    A draw from a complex family becomes the lets of its construction's
    arguments, the draw of the coordinates, and the vector they make; a
    request or return reading the density of one becomes the lets of the
    construction's arguments and of the coordinates of the value, and
    then itself. Each rewritten computation is recorded with its steps, so
    the bind that reads it takes them in sequence.

    Parameters
    ----------
    taken : set[str]
        The names the module's locals already have.
    """

    def __init__(self, taken: set[str]) -> None:
        self._taken = taken
        self._count = 0
        self._sequenced: dict[int, tuple[_Steps, Computation, bool]] = {}
        self._pending: list[tuple[Local, Computation]] = []

    def _fresh(self, role: str, type_: TypeExpr) -> Local:
        """A local of a name no binder of the module has.

        Parameters
        ----------
        role : str
            What the local holds.
        type_ : TypeExpr
            Its type.

        Returns
        -------
        Local
            The local.
        """
        while True:
            name = f"complex_{role}{self._count}"
            self._count += 1
            if name not in self._taken:
                self._taken.add(name)
                return Local(name=name, type=type_)

    def rule(self, original: object, rebuilt: object) -> object:
        """The rewrite of one node.

        Parameters
        ----------
        original : object
            The node as the module states it.
        rebuilt : object
            The node over its rewritten children.

        Returns
        -------
        object
            A draw of the coordinates for a draw from a complex family, the
            coordinates' density for its density, the steps a rewritten
            computation takes in sequence before it, else the node.
        """
        del original
        if isinstance(rebuilt, LogDensity) and isinstance(
            rebuilt.sampleable, DistributionValue
        ):
            return self._density(rebuilt)
        if isinstance(rebuilt, Perform | Return):
            return self._computation(rebuilt)
        if isinstance(rebuilt, Bind) and id(rebuilt.first) in self._sequenced:
            steps, last, drawn = self._sequenced[id(rebuilt.first)]
            binder, then = rebuilt.binder, rebuilt.then
            if drawn:
                # The site's coordinates take the drawn local's name, as a
                # target names a draw after its site, so the vector they
                # make is read under a name of its own.
                binder = self._fresh("vector", rebuilt.binder.type)
                then = substitute_locals(then, {rebuilt.binder: Var(local=binder)})
            return _sequence(steps, Bind(binder=binder, first=last, then=then))
        return rebuilt

    def _density(self, density: LogDensity) -> LogDensity:
        """The density of a complex family as its coordinates' density.

        Parameters
        ----------
        density : LogDensity
            A density of a family construction.

        Returns
        -------
        LogDensity
            The density itself unless the family has a real construction;
            else the real family's density at the value's coordinates, the
            lets it reads left pending for the enclosing computation.
        """
        assert isinstance(density.sampleable, DistributionValue)
        built = self._construction(density.sampleable)
        if built is None:
            return density
        law, terms, extents = built
        coordinates = _coordinates(terms, density.value, extents)
        named = self._named(terms, coordinates, "point")
        self._pending.extend(_lets(terms))
        return density.with_(sampleable=law, value=named)

    def _computation(self, computation: Perform | Return) -> Computation:
        """A request or return with the steps its rewrite needs first.

        Parameters
        ----------
        computation : Perform | Return
            The computation over rewritten values.

        Returns
        -------
        Computation
            The computation itself when nothing in it was rewritten; else
            its steps and then it, recorded for the enclosing bind.
        """
        steps: list[tuple[Local, Computation]] = list(self._pending)
        self._pending.clear()
        last: Computation = computation
        drawn = self._draw(computation) if isinstance(computation, Perform) else None
        if drawn is not None:
            draw_steps, last = drawn
            steps.extend(draw_steps)
        if not steps:
            return computation
        sequenced = _sequence(tuple(steps), last)
        self._sequenced[id(sequenced)] = (tuple(steps), last, drawn is not None)
        return sequenced

    def _draw(self, perform: Perform) -> tuple[_Steps, Computation] | None:
        """A draw from a complex family as a draw of its coordinates.

        Parameters
        ----------
        perform : Perform
            A request.

        Returns
        -------
        tuple[_Steps, Computation] | None
            ``None`` unless the request draws from a family with a real
            construction; else the lets of the construction's arguments and
            the draw of the coordinates, and the return of the vector they
            make.
        """
        arguments = perform.request.arguments
        if not (
            len(arguments) == 2
            and isinstance(arguments[0], SiteValue)
            and isinstance(arguments[1], DistributionValue)
        ):
            return None
        site, law = arguments
        built = self._construction(law)
        if built is None:
            return None
        real_law, terms, extents = built
        coordinates_type = _coordinates_type(extents)
        draw = Perform(
            request=perform.request.with_(
                static_arguments=(coordinates_type,),
                arguments=(
                    SiteValue(
                        label=site.label, result_type=site_type(coordinates_type)
                    ),
                    real_law,
                ),
                result_type=coordinates_type,
            )
        )
        # A target names the draw after its site, so the coordinates are
        # bound under the site's label.
        coordinates = Local(name=site.label, type=coordinates_type)
        vector = _vector(terms, Var(local=coordinates), extents)
        return (*_lets(terms), (coordinates, draw)), Return(value=vector)

    def _named(self, terms: _Terms, value: Value, role: str) -> Var:
        """A value bound by a let of the construction and read by name.

        Parameters
        ----------
        terms : _Terms
            The construction's terms.
        value : Value
            The value.
        role : str
            What it holds.

        Returns
        -------
        Var
            The name.
        """
        type_ = annotated_type(value)
        assert type_ is not None
        local = self._fresh(role, type_)
        terms.bindings.append(LetBinding(binder=local, value=value))
        return Var(local=local)

    def _construction(
        self, law: DistributionValue
    ) -> tuple[DistributionValue, _Terms, tuple[int, ...]] | None:
        """The real family a complex family's coordinates are drawn from.

        Parameters
        ----------
        law : DistributionValue
            A family construction.

        Returns
        -------
        tuple[DistributionValue, _Terms, tuple[int, ...]] | None
            The real construction over named arguments, the terms whose
            lets bind them, and the complex vector's extents; ``None`` for
            a family without one.

        Raises
        ------
        ComplexLawError
            If the family's draw is not a tensor of literal extents.
        """
        construct = _CONSTRUCTIONS.get(law.name)
        if construct is None:
            return None
        element = sampled_element(law.result_type)
        split = tensor_shape(element) if element is not None else None
        if split is None:
            raise ComplexLawError(
                f"family:{law.name}", "its draw is not a vector of complex numbers"
            )
        extents = tuple(_extent(term, f"family:{law.name}") for term in split[1])
        origin = SourceOrigin(
            module="complex-laws",
            structural_path=("family", law.name),
            role="primitive",
            source_protocol="qiec-lowering",
        )
        terms = _Terms(self._fresh, origin)
        arguments = tuple(
            (name, self._named(terms, value, name))
            for name, value in construct(terms, dict(law.arguments), extents)
        )
        real_law = DistributionValue(
            family=_MULTIVARIATE_NORMAL.id,
            name=_MULTIVARIATE_NORMAL.name,
            arguments=arguments,
            result_type=sampleable_type(_coordinates_type(extents)),
            origin=law.origin,
            plate=PlateShape(batch=law.plate.batch, event=()),
        )
        return real_law, terms, extents


def _coordinates_type(extents: tuple[int, ...]) -> TypeExpr:
    """The type of a complex vector's coordinates.

    Parameters
    ----------
    extents : tuple[int, ...]
        The vector's extents, the event axis last.

    Returns
    -------
    TypeExpr
        A real tensor with the event axis twice as long.
    """
    return tensor_type(
        REAL, tuple(IndexLiteral(value=size, sort=NAT) for size in _doubled(extents))
    )


def _doubled(extents: tuple[int, ...]) -> tuple[int, ...]:
    """The extents of a complex vector's coordinates.

    Parameters
    ----------
    extents : tuple[int, ...]
        The vector's extents, the event axis last.

    Returns
    -------
    tuple[int, ...]
        The extents with the event axis twice as long.
    """
    return (*extents[:-1], 2 * extents[-1])


def _lets(terms: _Terms) -> _Steps:
    """The lets of a construction's terms, as steps.

    Parameters
    ----------
    terms : _Terms
        The construction's terms.

    Returns
    -------
    _Steps
        One step returning each bound value, in order.
    """
    return tuple(
        (binding.binder, Return(value=binding.value)) for binding in terms.bindings
    )


def _sequence(steps: _Steps, last: Computation) -> Computation:
    """Steps and then a computation.

    Parameters
    ----------
    steps : _Steps
        The steps, in order.
    last : Computation
        The computation after them.

    Returns
    -------
    Computation
        One bind per step around the computation.
    """
    sequenced = last
    for binder, first in reversed(steps):
        sequenced = Bind(binder=binder, first=first, then=sequenced)
    return sequenced


def _vector(terms: _Terms, coordinates: Value, extents: tuple[int, ...]) -> Value:
    """The complex vector of its coordinates.

    Parameters
    ----------
    terms : _Terms
        The construction's terms.
    coordinates : Value
        The real parts and then the imaginary parts along the last axis.
    extents : tuple[int, ...]
        The vector's extents.

    Returns
    -------
    Value
        ``x[..., k] + i x[..., n + k]``.
    """
    size = extents[-1]
    doubled = _doubled(extents)

    def entry(indices: tuple[Value, ...]) -> Value:
        """Read a complex vector entry from stacked real coordinates.

        Parameters
        ----------
        indices : tuple[Value, ...]
            The batch indices followed by the vector index.

        Returns
        -------
        Value
            The complex value formed from the two coordinate halves.
        """
        lead, k = indices[:-1], indices[-1]
        real = terms.entry(coordinates, doubled, (*lead, k))
        imaginary = terms.entry(
            coordinates,
            doubled,
            (*lead, terms.apply("add_int", k, terms.integer(size))),
        )
        return terms.apply("complex", real, imaginary)

    return terms.tensor(COMPLEX, extents, entry)


def _coordinates(terms: _Terms, vector: Value, extents: tuple[int, ...]) -> Value:
    """The coordinates of a complex vector: its real parts, then imaginary.

    Parameters
    ----------
    terms : _Terms
        The construction's terms.
    vector : Value
        A complex (or real) tensor.
    extents : tuple[int, ...]
        Its extents.

    Returns
    -------
    Value
        The real tensor with the event axis doubled.
    """
    size = extents[-1]

    def entry(indices: tuple[Value, ...]) -> Value:
        """Read an entry of the stacked real coordinates of a complex vector.

        Parameters
        ----------
        indices : tuple[Value, ...]
            The batch indices followed by the doubled coordinate index.

        Returns
        -------
        Value
            The selected real or imaginary part.
        """
        lead, k = indices[:-1], indices[-1]
        top, first, second = _halves(terms, k, size)
        real, _ = terms.parts(terms.entry(vector, extents, (*lead, first)))
        _, imaginary = terms.parts(terms.entry(vector, extents, (*lead, second)))
        return terms.apply("select_real", top, real, imaginary)

    return terms.tensor(REAL, _doubled(extents), entry)


def _halves(terms: _Terms, k: Value, size: int) -> tuple[Value, Value, Value]:
    """Where a coordinate index falls, and its index in each half.

    The index into each half is clamped rather than reduced, so each is in
    range at every coordinate and is a literal once a target unrolls the
    coordinate, which a one-based target needs of a subscript.

    Parameters
    ----------
    terms : _Terms
        The construction's terms.
    k : Value
        A coordinate index, in ``[0, 2 n)``.
    size : int
        ``n``.

    Returns
    -------
    tuple[Value, Value, Value]
        Whether ``k`` is in the first half, ``min(k, n - 1)`` and
        ``max(k - n, 0)``.
    """
    return (
        terms.apply("lt_int", k, terms.integer(size)),
        terms.apply("min_int", k, terms.integer(size - 1)),
        terms.apply(
            "max_int",
            terms.apply("sub_int", k, terms.integer(size)),
            terms.integer(0),
        ),
    )


def _complex_normal(
    terms: _Terms, arguments: dict[str, Value], extents: tuple[int, ...]
) -> tuple[tuple[str, Value], ...]:
    """The coordinates' multivariate normal of a complex normal vector.

    Parameters
    ----------
    terms : _Terms
        The construction's terms.
    arguments : dict[str, Value]
        The complex normal's arguments.
    extents : tuple[int, ...]
        The vector's extents.

    Returns
    -------
    tuple[tuple[str, Value], ...]
        The mean of the coordinates and their covariance.
    """
    size = extents[-1]
    lead = extents[:-1]
    if "covariance_matrix" in arguments:
        covariance = terms.share(arguments["covariance_matrix"])
    else:
        covariance = terms.share(_gram(terms, arguments["scale_tril"], extents))
    pseudo = (
        terms.share(arguments["pseudo_covariance"])
        if "pseudo_covariance" in arguments
        else None
    )
    square = (*lead, size, size)
    half = terms.real(0.5)

    def block(indices: tuple[Value, ...]) -> Value:
        """Select an entry of the real block covariance.

        Parameters
        ----------
        indices : tuple[Value, ...]
            The batch indices followed by the row and column.

        Returns
        -------
        Value
            The real entry for the indicated block and offsets.
        """
        *batch, k, l = indices
        top, row, shifted_row = _halves(terms, k, size)
        left, column, shifted_column = _halves(terms, l, size)

        def quadrants(matrix: Value, parts: _Quadrants) -> Value:
            """The entry at ``(k, l)`` of the real block matrix of a matrix.

            ``parts`` names, for the top-left, top-right, bottom-left and
            bottom-right blocks in turn, the part each reads (0 real, 1
            imaginary) and its sign.

            Parameters
            ----------
            matrix : Value
                The source complex matrix.
            parts : _Quadrants
                The part and sign of each of the four blocks.

            Returns
            -------
            Value
                The signed real term of the selected block.
            """
            chosen: list[Value] = []
            for (rows, columns), (part, sign) in zip(
                (
                    (row, column),
                    (row, shifted_column),
                    (shifted_row, column),
                    (shifted_row, shifted_column),
                ),
                parts,
                strict=True,
            ):
                entry = terms.entry(matrix, square, (*batch, rows, columns))
                value = terms.parts(entry)[part]
                chosen.append(terms.apply("neg_real", value) if sign < 0 else value)
            return terms.apply(
                "select_real",
                top,
                terms.apply("select_real", left, chosen[0], chosen[1]),
                terms.apply("select_real", left, chosen[2], chosen[3]),
            )

        # [[Re G, -Im G], [Im G, Re G]] / 2 is the circular law's covariance.
        value = quadrants(covariance, ((0, 1), (1, -1), (1, 1), (0, 1)))
        if pseudo is not None:
            # [[Re C, Im C], [Im C, -Re C]] / 2 is the pseudo-covariance's.
            value = terms.apply(
                "add_real", value, quadrants(pseudo, ((0, 1), (1, 1), (1, 1), (0, -1)))
            )
        return terms.apply("mul_real", half, value)

    doubled = 2 * size
    covariance_of_coordinates = terms.tensor(REAL, (*lead, doubled, doubled), block)
    mean = _coordinates(terms, terms.share(arguments["loc"]), extents)
    return (("loc", mean), ("covariance_matrix", covariance_of_coordinates))


def _gram(terms: _Terms, factor: Value, extents: tuple[int, ...]) -> Value:
    """``L L^H`` of a lower factor.

    Parameters
    ----------
    terms : _Terms
        The construction's terms.
    factor : Value
        ``L``, real or complex, ``(..., n, n)``.
    extents : tuple[int, ...]
        The vector's extents, the event axis last.

    Returns
    -------
    Value
        The complex covariance.
    """
    shared = terms.share(factor)
    size = extents[-1]
    square = (*extents[:-1], size, size)
    complex_factor = tensor_shape(annotated_type(shared) or REAL)
    is_complex = complex_factor is not None and complex_factor[0] == COMPLEX

    def entry(indices: tuple[Value, ...]) -> Value:
        """Form one entry of the Hermitian covariance from its factor.

        Parameters
        ----------
        indices : tuple[Value, ...]
            The batch indices followed by the covariance row and column.

        Returns
        -------
        Value
            The contraction of the indicated rows of the factor.
        """
        *batch, i, j = indices
        inner = terms.fresh("axis", INT)
        m = Var(local=inner)
        left = terms.entry(shared, square, (*batch, i, m))
        right = terms.entry(shared, square, (*batch, j, m))
        if is_complex:
            product = terms.apply("mul_complex", left, terms.apply("conj", right))
            element: TypeExpr = COMPLEX
        else:
            product = terms.apply(
                "real_to_complex", terms.apply("mul_real", left, right)
            )
            element = COMPLEX
        return Reduction(
            operator="sum",
            value=Comprehension(
                binder=inner,
                extent=IndexLiteral(value=size, sort=NAT),
                body=product,
                result_type=tensor_type(element, (IndexLiteral(value=size, sort=NAT),)),
            ),
            result_type=element,
        )

    return terms.tensor(COMPLEX, square, entry)


#: The real construction of each complex family: the arguments of the
#: multivariate normal its coordinates are drawn from.
_CONSTRUCTIONS: dict[
    str,
    Callable[
        [_Terms, dict[str, Value], tuple[int, ...]], tuple[tuple[str, Value], ...]
    ],
] = {
    "ComplexNormal": _complex_normal,
}


__all__ = ["ComplexLawError", "real_constructions"]
