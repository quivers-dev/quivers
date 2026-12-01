"""Tensor types are written with their axes: ``A[Fin n, Fin m]`` and ``A[T]``.

At v0.72.0 a tensor type was the builtin application
``Tensor[A]([d1, ..., dk])``, its shape a list of natural-number extents read
by position. At the target a tensor type is its element type applied to its
axes: an axis is ``Fin n``, the positions ``0`` to ``n - 1``, or any finite
type (an index sort, a closed family of finite fields, ``Bool``, a product,
a record), whose elements index the axis by value. ``Tensor`` is no longer
a source type, and ``Fin`` and ``for`` are new words.

Hop kind: rewriting. Each ``Tensor[A]([d1, ..., dk])`` becomes
``A[Fin d1, ..., Fin dk]`` by two edits: ``Tensor[`` is deleted and
``]([d1, ..., dk])`` is replaced by ``[Fin d1, ..., Fin dk]``, each extent's
text kept as written. An element type other than a name or a parenthesized
type is parenthesized, ``(Pair[Int])[Fin 3]``, since only those take axes
directly. The rewrite is recursive: a tensor type nested anywhere in a type
(an element, an effect's or a request's static argument, a parameter or
result type, a program parameter) is its own vertex and gets its own edits,
which lie inside the element's span and so never overlap the enclosing
ones. The rewrite needs no type information and keeps the meaning exactly:
``Fin d`` lowers to the extent ``d`` itself, so the elaborated kernel type
is ``Tensor[A]([d1, ..., dk])`` as before, byte for byte, and every
computation, entry, and type keeps its hash. The feature is declared
semantic only because a program's structure declaration records its
parameter types as written, so its hash follows the spelling. A file that declares its own family named ``Tensor`` keeps
its spelling, since there ``Tensor[...]`` applies that family.

Probe: ``qiec_type_application`` and ``qiec_shape_index`` survive unchanged
in shape; their meaning changes only for the head ``Tensor``. Every shape
form of the transpile fixtures was migrated and parsed at the target:
literal extents (``[3]``, ``[3, 2]``, ``[2, 2, 2]``), object extents
(``[Row]``, ``[Row, Coordinate]``, written with and without spaces), mixed
(``[Row, 2]``, ``[n, d]``), static extent variables (``[n]``), computed
extents (``[nat_add(n, 1)]``), every element type used there (``Real``,
``Int``, ``Bool``, ``String``, ``LogWeight``, a qualified name, a type
variable), tensor types as effect and request static arguments
(``Compute[Unit, Tensor[LogWeight]([6])]``,
``params.get[Tensor[Real]([4])]``), and in handler signatures before an
option block. Identity probes show that ``over`` still names an option
key and a local.

Keywords: ``Fin`` (keyword in type positions) and ``for`` (starts a
tabulation in expression positions) are reserved, renamed ``Fin_`` and
``for_`` in released source; neither occurs as a name in the corpus or the
fenced doc blocks (``keyword_collisions.py``: 0 hits each). ``over``
(``op over x : T. e``) is contextual: its 204 corpus occurrences are option
keys (``[over=State]``) and theory sums, which it already spelled.

Cuts: a ``Tensor`` application that is not ``Tensor[A]([d1, ..., dk])`` with
at least one extent (a shape variable ``Tensor[A](s)``, an empty shape, a
missing element) is refused at ``Tensor``: a rank-polymorphic tensor has no
axis spelling, and an empty shape has no axes to write.
"""

from __future__ import annotations

from collections.abc import Iterable

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    Keyword,
    RewriteExample,
    refusal,
)

__all__: list[str] = []

_DIRECT_ELEMENTS = frozenset({"qiec_type_name", "qiec_type_paren"})
"""Element types written directly before their axes; others are parenthesized."""


def _declares_tensor(view: SchemaView) -> bool:
    """Whether the file declares its own family named ``Tensor``.

    Parameters
    ----------
    view : SchemaView
        The released parse of the file.

    Returns
    -------
    bool
        True when a top-level family declaration is named ``Tensor``.
    """
    for declaration in view.top_level_decls():
        if view.kind(declaration) != "indexed_family_decl":
            continue
        name = view.field(declaration, "name")
        if name is not None and view.text(name) == "Tensor":
            return True
    return False


def _collect_tensor(view: SchemaView, vid: str) -> Iterable[Edit]:
    """Rewrite one ``Tensor[A]([d1, ..., dk])`` to ``A[Fin d1, ..., Fin dk]``.

    Parameters
    ----------
    view : SchemaView
        The released parse of the file.
    vid : str
        A ``qiec_type_application`` vertex.

    Returns
    -------
    Iterable[Edit]
        No edit for another constructor; otherwise the two edits around
        the element type.

    Raises
    ------
    MigrationError
        If the application is not a static shape of at least one extent.
    """
    constructor = view.field(vid, "constructor")
    if constructor is None or view.text(constructor) != "Tensor":
        return ()
    if _declares_tensor(view):
        return ()
    start, end = view.span(vid)
    arguments = view.fields(vid, "arguments")
    indices = view.fields(vid, "indices")
    element = view.field(arguments[0], "value") if len(arguments) == 1 else None
    shape = indices[0] if len(indices) == 1 else None
    dimensions = (
        view.fields(shape, "dimensions")
        if shape is not None and view.kind(shape) == "qiec_shape_index"
        else []
    )
    if element is None or not dimensions:
        raise refusal(
            view,
            start,
            "a tensor type is written with its axes, and this one has no element "
            "type and static extents to write them from",
            "A[Fin n1, ..., Fin nk] for a tensor of A with extents n1 to nk",
        )
    element_start, element_end = view.span(element)
    wrap = view.kind(element) not in _DIRECT_ELEMENTS
    axes = ", ".join(f"Fin {view.text(dimension)}" for dimension in dimensions)
    return (
        Edit(start=start, end=element_start, replacement="(" if wrap else ""),
        Edit(
            start=element_end,
            end=end,
            replacement=(")" if wrap else "") + f"[{axes}]",
        ),
    )


_PROGRAM = b"""# Observation power weights over the rows.
object Row : FinSet 3
object Out : Real 1
program weighted(w : Tensor[Real]([Row]), y : Tensor[Real]([Row])) : Row -> Out
    let slope <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Normal(loc=slope, scale=1.0) [weights=w]
    return slope
export weighted
"""

_PROGRAM_EXPECTED = b"""# Observation power weights over the rows.
object Row : FinSet 3
object Out : Real 1
program weighted(w : Real[Fin Row], y : Real[Fin Row]) : Row -> Out
    let slope <- sample Normal(loc=0.0, scale=1.0)
    observe y : Row <- Normal(loc=slope, scale=1.0) [weights=w]
    return slope
export weighted
"""

_LITERAL = b"""define row_dot(design : Tensor[Real]([4, 3]), coefs : Tensor[Real]([4, 3])) : Tensor[Real]([4]) !{} =
    return map([0, 1, 2, 3], i -> design[i, 0] * coefs[i, 0])

define cube(x : Tensor[Int]([2, 2, 2]), mask : Tensor[Bool]([2])) : Tensor[String]([1]) !{} =
    return ["x"]
"""

_LITERAL_EXPECTED = b"""define row_dot(design : Real[Fin 4, Fin 3], coefs : Real[Fin 4, Fin 3]) : Real[Fin 4] !{} =
    return map([0, 1, 2, 3], i -> design[i, 0] * coefs[i, 0])

define cube(x : Int[Fin 2, Fin 2, Fin 2], mask : Bool[Fin 2]) : String[Fin 1] !{} =
    return ["x"]
"""

_EXTENTS = b"""object Row : FinSet 4
object Coordinate : FinSet 2
object Out : Real 1
program mixed[n : Nat, d : Nat](x : Tensor[Real]([Row,Coordinate]), z : Tensor[Real]([Row, 2]), a : Tensor[Real]([n, d]), b : Tensor[Real]([nat_add(n, 1)])) : Row -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    return mu
export mixed
"""

_EXTENTS_EXPECTED = b"""object Row : FinSet 4
object Coordinate : FinSet 2
object Out : Real 1
program mixed[n : Nat, d : Nat](x : Real[Fin Row, Fin Coordinate], z : Real[Fin Row, Fin 2], a : Real[Fin n, Fin d], b : Real[Fin nat_add(n, 1)]) : Row -> Out
    let mu <- sample Normal(loc=0.0, scale=1.0)
    return mu
export mixed
"""

_EFFECTS = b"""instance edits : Compute[Unit, Tensor[LogWeight]([6])]
handler scores for Compute[Unit, Tensor[LogWeight]([6])] : Tensor[LogWeight]([6]) -> Tensor[LogWeight]([6]) [coverage=total, forwards=none, implementation=foreign]
    apply resumes 1

instance params : Param

define network() : Tensor[Real]([4]) !{params} =
    perform params.get[Tensor[Real]([4])]("encoder.response")
"""

_EFFECTS_EXPECTED = b"""instance edits : Compute[Unit, LogWeight[Fin 6]]
handler scores for Compute[Unit, LogWeight[Fin 6]] : LogWeight[Fin 6] -> LogWeight[Fin 6] [coverage=total, forwards=none, implementation=foreign]
    apply resumes 1

instance params : Param

define network() : Real[Fin 4] !{params} =
    perform params.get[Real[Fin 4]]("encoder.response")
"""

_ELEMENTS = b"""family Pair[A : Type] : Type
    constructor MkPair : A * A -> Pair[A]

define first[A : Type, n : Nat](xs : Tensor[A]([n]), ps : Tensor[Pair[Int]]([n]), q : Tensor[Item]([n])) : Tensor[Tensor[Real]([2])]([3]) !{} =
    return xs[0]
"""

_ELEMENTS_EXPECTED = b"""family Pair[A : Type] : Type
    constructor MkPair : A * A -> Pair[A]

define first[A : Type, n : Nat](xs : A[Fin n], ps : (Pair[Int])[Fin n], q : Item[Fin n]) : (Real[Fin 2])[Fin 3] !{} =
    return xs[0]
"""

_OWN_TENSOR = b"""family Tensor[A : Type](n : Nat) : Type
    constructor Scalar : A -> Tensor[A](0)

define size(x : Tensor[Real](0)) : Real !{} =
    return 0.0
"""

_RESERVED = b"""define shift(Fin : Int, for : Int) : Int !{} =
    return Fin + for
"""

_RESERVED_EXPECTED = b"""define shift(Fin_ : Int, for_ : Int) : Int !{} =
    return Fin_ + for_
"""

_OVER = b"""object State : FinSet 3
object Symbol : FinSet 4

program hmm : Symbol -> State
    let start <- sample Dirichlet(concentration=1.0) [over=State]
    let transition : State <- sample Dirichlet(concentration=1.0) [over=State, iid_over=State]
    return start

define over_one(over : Real) : Real !{} =
    let total = over + 1.0
    return total * over

export hmm
"""

_SHAPE_VARIABLE = b"""define flat[s : Shape](x : Tensor[Real](s)) : Real !{} =
    return 0.0
"""

_EMPTY_SHAPE = b"""define scalar(x : Tensor[Real]([])) : Real !{} =
    return 0.0
"""


FEATURE = Feature(
    name="tensor_axes",
    vertex_collectors={"qiec_type_application": _collect_tensor},
    source_rule_coverage=frozenset(),
    semantic=(
        "a program's structure declaration records its parameter types as "
        "written, so respelling Tensor[A]([n]) as A[Fin n] changes that "
        "record's hash although the elaborated computations, entries, and "
        "types are unchanged"
    ),
    probes=(
        IdentityProbe(name="over-as-option-key-and-local", source=_OVER),
        IdentityProbe(name="own-tensor-family", source=_OWN_TENSOR),
    ),
    rewrites=(
        RewriteExample(
            name="program-parameters", source=_PROGRAM, expected=_PROGRAM_EXPECTED
        ),
        RewriteExample(
            name="literal-extents", source=_LITERAL, expected=_LITERAL_EXPECTED
        ),
        RewriteExample(
            name="object-variable-and-computed-extents",
            source=_EXTENTS,
            expected=_EXTENTS_EXPECTED,
        ),
        RewriteExample(
            name="effect-and-request-arguments",
            source=_EFFECTS,
            expected=_EFFECTS_EXPECTED,
        ),
        RewriteExample(
            name="compound-and-nested-elements",
            source=_ELEMENTS,
            expected=_ELEMENTS_EXPECTED,
        ),
        RewriteExample(
            name="reserved-words-renamed", source=_RESERVED, expected=_RESERVED_EXPECTED
        ),
    ),
    cuts=(
        Cut(
            name="shape-variable",
            source=_SHAPE_VARIABLE,
            line=1,
            column=28,
            replacement="A[Fin n1, ..., Fin nk]",
        ),
        Cut(
            name="empty-shape",
            source=_EMPTY_SHAPE,
            line=1,
            column=19,
            replacement="A[Fin n1, ..., Fin nk]",
        ),
    ),
    keywords=(
        Keyword(word="Fin", policy="reserved", rename_to="Fin_"),
        Keyword(word="for", policy="reserved", rename_to="for_"),
    ),
)
