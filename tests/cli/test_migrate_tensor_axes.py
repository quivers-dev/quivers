"""The release hop's rewrite of tensor types to their axes."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.cli._migration_support import (
    assert_identity,
    assert_migrates,
    assert_refused,
    migrate_feature,
    parse_at,
)

FIXTURES = Path(__file__).resolve().parents[1] / "transpile" / "fixtures"

_AXES = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_.]*)\[((?:Fin [^,\]\[]+(?:\[[^\]]*\])?(?:, )?)+)\]"
)


def _released_spelling(element: str, axes: str) -> str:
    """The released spelling of a tensor type written with positional axes.

    Parameters
    ----------
    element : str
        The element type.
    axes : str
        The ``Fin d`` axes as written.

    Returns
    -------
    str
        ``Tensor[element]([d1, ..., dk])``.
    """
    extents = [axis.removeprefix("Fin ") for axis in axes.split(", ")]
    return f"Tensor[{element}]([{', '.join(extents)}])"


def _fixture_tensor_types() -> list[tuple[str, str]]:
    """Every distinct positional tensor type of the transpile fixtures.

    Returns
    -------
    list[tuple[str, str]]
        Pairs of the released spelling and the target spelling.
    """
    found: dict[str, str] = {}
    for path in sorted(FIXTURES.rglob("*.qvr")):
        for match in _AXES.finditer(path.read_text()):
            target = match.group(0)
            found[target] = _released_spelling(match.group(1), match.group(2))
    return sorted((released, target) for target, released in found.items())


def test_the_fixtures_have_tensor_types_to_probe() -> None:
    assert len(_fixture_tensor_types()) >= 2


@pytest.mark.parametrize(("released", "target"), _fixture_tensor_types())
def test_every_fixture_tensor_shape_migrates_to_its_axes(
    released: str, target: str
) -> None:
    source = f"define probe(x : {released}) : {released} !{{}} =\n    return x\n"
    expected = f"define probe(x : {target}) : {target} !{{}} =\n    return x\n"
    assert_migrates(source.encode(), expected.encode(), feature="tensor_axes")


def test_crlf_comments_and_several_tensors_on_a_line() -> None:
    source = (
        b"# weights, then the matrix\r\n"
        b"define f(w : Tensor[Real]([3]), m : Tensor[Real]([3, 2])) : Tensor[Int]([2]) !{} = # done\r\n"
        b"    return [0, 1]\r\n"
    )
    expected = (
        b"# weights, then the matrix\r\n"
        b"define f(w : Real[Fin 3], m : Real[Fin 3, Fin 2]) : Int[Fin 2] !{} = # done\r\n"
        b"    return [0, 1]\r\n"
    )
    assert_migrates(source, expected, feature="tensor_axes")


def test_nesting_parenthesizes_every_compound_element() -> None:
    source = (
        b"define f(x : Tensor[Tensor[Tensor[Real]([2])]([3])]([4])) : Real !{} =\n"
        b"    return 0.0\n"
    )
    expected = (
        b"define f(x : ((Real[Fin 2])[Fin 3])[Fin 4]) : Real !{} =\n    return 0.0\n"
    )
    assert_migrates(source, expected, feature="tensor_axes")
    parse_at("HEAD", expected)


def test_a_product_element_is_parenthesized() -> None:
    source = b"define f(x : Tensor[(Real * Int)]([2]), y : Tensor[Real * Int]([2])) : Real !{} =\n    return 0.0\n"
    expected = b"define f(x : (Real * Int)[Fin 2], y : (Real * Int)[Fin 2]) : Real !{} =\n    return 0.0\n"
    assert_migrates(source, expected, feature="tensor_axes")


def test_a_file_declaring_its_own_tensor_family_keeps_its_spelling() -> None:
    assert_identity(
        b"family Tensor[A : Type](n : Nat) : Type\n"
        b"    constructor Scalar : A -> Tensor[A](0)\n\n"
        b"define size(x : Tensor[Real](0)) : Real !{} =\n    return 0.0\n"
    )


def test_a_shape_variable_is_refused_at_the_tensor() -> None:
    assert_refused(
        b"define g(n : Int) : Int !{} =\n    return n\n\n"
        b"define flat[s : Shape](x : Tensor[Real](s)) : Real !{} =\n    return 0.0\n",
        line=4,
        column=28,
        contains="A[Fin n1, ..., Fin nk]",
        feature="tensor_axes",
    )


def test_the_rewrite_is_the_only_change_to_untouched_source() -> None:
    source = b"define f(x : Real) : Real !{} =\n    return x\n"
    assert migrate_feature("tensor_axes", source) == source
