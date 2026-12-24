"""One catalogue states every sized space an object may be declared by.

The parser, the syntax tree and the compiler read the constructor names,
arity, options and runtime model of each space from
`quivers.dsl.spaces.SPACES`, so adding a space is one row. Objects may
also be declared by a declared type of values; a type with unboundedly
many values declares a `ValueSet`, which is never an axis.
"""

from __future__ import annotations

from typing import get_args

import pytest
import torch

from quivers.continuous.spaces import ComplexEuclidean, ContinuousSpace, Euclidean
from quivers.core.objects import EnumSet, ValueSet
from quivers.dsl import parse
from quivers.dsl.ast_nodes import ContinuousConstructor
from quivers.dsl.compiler import Compiler
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl.compiler.resolution import _ResolutionMixin
from quivers.dsl.spaces import SPACE_NAMES, SPACES, SpaceName, coordinate_width


class _Resolver(_ResolutionMixin):
    """The resolution mixin over an empty object environment."""

    def __init__(self) -> None:
        self._objects = {}
        self._spaces = {}
        self._qiec_source = None
        self.qiec_module = None


def _sizes(name: str) -> tuple[str, ...]:
    """Size arguments a space accepts, as written."""
    return ("3", "2") if len(SPACES[name].size_fields) == 2 else ("3",)


def test_the_syntax_tree_spells_exactly_the_catalogue() -> None:
    """`ContinuousConstructor.constructor` admits the catalogue's names."""
    assert SPACE_NAMES == frozenset(SPACES)
    assert frozenset(get_args(SpaceName)) == SPACE_NAMES
    assert {"Real", "Complex"} <= SPACE_NAMES


@pytest.mark.parametrize("name", sorted(SPACES))
def test_each_row_builds_its_runtime_model(name: str) -> None:
    """A row's sizes bind the keyword fields of the model it names."""
    spec = SPACES[name]
    model = ContinuousSpace.__variants__[spec.space_kind]
    space = _Resolver()._resolve_continuous_constructor(
        ContinuousConstructor(constructor=name, args=_sizes(name))  # type: ignore[arg-type]
    )
    assert type(space) is model
    for field_name, size in zip(spec.size_fields, _sizes(name), strict=True):
        assert getattr(space, field_name) == int(size)


def test_a_coordinate_space_is_as_wide_as_its_fused_sizes() -> None:
    """`Real 4 8` and `Complex 4 8` have 32 coordinates; a manifold has none."""
    assert coordinate_width("Real", (4, 8)) == 32
    assert coordinate_width("Complex", (4, 8)) == 32
    assert coordinate_width("Simplex", (4,)) is None
    resolver = _Resolver()
    real = resolver._resolve_continuous_constructor(
        ContinuousConstructor(constructor="Real", args=("4", "8"))
    )
    complex_ = resolver._resolve_continuous_constructor(
        ContinuousConstructor(constructor="Complex", args=("4", "8"))
    )
    assert isinstance(real, Euclidean) and real.dim == 32
    assert isinstance(complex_, ComplexEuclidean) and complex_.dim == 32


def test_complex_points_are_finite_complex_vectors() -> None:
    """Membership in `Complex 2` asks for complex entries, not reals."""
    space = ComplexEuclidean(name="C", dim=2)
    points = torch.tensor([[1 + 2j, 0j], [complex("nan"), 1j]])
    assert space.contains(points).tolist() == [True, False]
    assert space.contains(torch.ones(3, 2)).tolist() == [False, False, False]
    assert space.contains(torch.ones(3, 3, dtype=torch.cfloat)).tolist() == [False] * 3


@pytest.mark.parametrize(
    ("constructor", "args", "kwargs", "message"),
    [
        (
            "Stiefel",
            ("2", "3"),
            {},
            "Stiefel: cols=3 must not exceed rows=2; a Stiefel manifold needs "
            "at least as many ambient dimensions as frame vectors",
        ),
        (
            "Complex",
            ("2",),
            {"low": 0.0},
            "Complex: unknown option 'low'; accepted options: none",
        ),
        (
            "Stiefel",
            ("3",),
            {},
            "Stiefel takes exactly 2 size argument(s) (rows cols); got 1",
        ),
        ("Complex", ("0",), {}, "Complex: dimension must be at least 1, got 0"),
    ],
)
def test_a_row_refuses_what_its_space_does_not_take(
    constructor: str,
    args: tuple[str, ...],
    kwargs: dict[str, float],
    message: str,
) -> None:
    """Arity, options, sizes and the model's own rule are located refusals."""
    with pytest.raises(CompileError) as raised:
        _Resolver()._resolve_continuous_constructor(
            ContinuousConstructor(
                constructor=constructor,  # type: ignore[arg-type]
                args=args,
                kwargs=kwargs,
                line=4,
                col=12,
            )
        )
    assert message in str(raised.value)
    assert (raised.value.line, raised.value.col) == (4, 12)


_SHAPES = """object Row : FinSet 2

family Shape : Type
    constructor Circle : Real -> Shape
    constructor Rect : Real * Real -> Shape

family Light : Type
    constructor Red : Light
    constructor Green : Light

object Shapes : Shape
object Lights : Light

define area(s : Shape) : Real !{} =
    case s
        Circle(r) =>
            return 3.0 * r * r
        Rect(w, h) =>
            return w * h

define go(l : Light) : Bool !{} =
    case l
        Red =>
            return false
        Green =>
            return true
"""


def test_a_declared_type_declares_the_set_of_its_values() -> None:
    """An unbounded type gives a `ValueSet`; a finite one its elements."""
    compiler = Compiler(parse(_SHAPES))
    compiler.compile()
    assert compiler._objects["Shapes"] == ValueSet(name="Shapes", type_name="Shape")
    assert compiler._objects["Lights"] == EnumSet(
        name="Light", elements=("Red", "Green")
    )


def test_a_value_set_is_never_an_axis() -> None:
    """The values of `Shape` have no cardinality, so no plate ranges over them."""
    values = ValueSet(name="Shapes", type_name="Shape")
    with pytest.raises(TypeError, match="the values of Shape are not finitely many"):
        values.size
    with pytest.raises(TypeError, match="no finite tensor shape"):
        values.shape
