"""Parentheses group the factors of a product type.

A product type is flat and n-ary in its written factors: ``A * B * C`` has
three components, and a parenthesized product is one component, so
``(A * B) * C`` has two, the first itself a product. At v0.97.0 the
surface reader spliced a product operand's components into the enclosing
product whether or not it was parenthesized, so ``(A * B) * C``,
``A * (B * C)`` and ``A * B * C`` were one flat product of three
components. The texts parse at both revisions with different meanings, so
the hop drops every parenthesis that encloses a product written as an
operand of a product, at any depth: the written factors are then exactly
the components v0.97.0 read. The rewrite needs no types, since the
reader's flattening was by syntax alone.

A parenthesized product elsewhere keeps its parentheses and its meaning:
an argument of a family constructor or an effect operation, a tensor axis,
a parameter, a type argument. In particular a released arity
``C : (A * B) * D -> T`` declared two arguments, the product ``A * B`` and
``D``: its outer ``*`` separated arguments (the feature ``arity_lists``
rewrites it to ``C : (A * B), D -> T``), and the parenthesized product is
an argument, not an operand. A product that reaches an operand through an
instance, as ``S.Rows * C`` with ``S.Rows`` realized by ``A * B``, was
already nested at v0.97.0, since the splice read the written syntax, and
keeps its text. A type did not span lines at v0.97.0, so
dropping parentheses never leaves a line break inside a type.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
)

__all__: list[str] = []


def operand_parentheses(view: SchemaView, vid: str) -> list[Edit]:
    """Drop the parentheses around each product operand of a product.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``qiec_product_type``.

    Returns
    -------
    list[Edit]
        For each operand that is a product inside one or more parenthesis
        pairs, the deletion of every pair; nothing for an operand that is
        not a parenthesized product.
    """
    edits: list[Edit] = []
    for name in ("left", "right"):
        operand = view.field(vid, name)
        layers: list[str] = []
        while operand is not None and view.kind(operand) == "qiec_type_paren":
            layers.append(operand)
            operand = view.field(operand, "type")
        if not layers or operand is None:
            continue
        if view.kind(operand) != "qiec_product_type":
            continue
        for layer, inner in zip(layers, [*layers[1:], operand]):
            start, end = view.span(layer)
            inner_start, inner_end = view.span(inner)
            edits.append(Edit(start=start, end=inner_start, replacement=""))
            edits.append(Edit(start=inner_end, end=end, replacement=""))
    return edits


FEATURE = Feature(
    name="flat_products",
    vertex_collectors={"qiec_product_type": operand_parentheses},
    probes=(
        IdentityProbe(
            name="instance-product-under-a-written-product",
            source=b"""signature Shape
    family Rows : Type

object C : {c0, c1}

module Same(S : Shape)
    export define total(t : Real[S.Rows * C]) : Real !{} =
        return sum(t)
""",
        ),
        IdentityProbe(
            name="parenthesized-products-that-are-not-operands",
            source=b"""family Pair : Type
    constructor Both : (Int * Bool) -> Pair

define swap(p : (Int * Bool), t : Real[(Bool * Bool)]) : Real !{} =
    return 0.0
""",
        ),
    ),
    rewrites=(
        RewriteExample(
            name="tensor-axes-and-tabulation-binders",
            source=b"""object A : {a0, a1}
object B : {b0, b1, b2}
object C : {c0, c1}

define cross(t : Real[(A * B) * C]) : Real[A * (B * C)] !{} =
    let u = for p : (A * B) * C. 1.0
    return t
""",
            expected=b"""object A : {a0, a1}
object B : {b0, b1, b2}
object C : {c0, c1}

define cross(t : Real[A * B * C]) : Real[A * B * C] !{} =
    let u = for p : A * B * C. 1.0
    return t
""",
        ),
        RewriteExample(
            name="operands-at-every-depth",
            source=b"""define first(p : (Int * Bool) * Real, q : Int * ( Bool * Real ), r : ((Int * Bool) * Real) * String) : Int !{} =
    return 0
""",
            expected=b"""define first(p : Int * Bool * Real, q : Int * Bool * Real, r : Int * Bool * Real * String) : Int !{} =
    return 0
""",
        ),
        RewriteExample(
            name="arguments-and-function-results",
            source=b"""family Triple : Type
    constructor Mk : ((Int * Bool) * Real) -> Triple
    constructor Nested : (Real -> (Int * Bool) * Real) -> Triple
""",
            expected=b"""family Triple : Type
    constructor Mk : (Int * Bool * Real) -> Triple
    constructor Nested : (Real -> Int * Bool * Real) -> Triple
""",
        ),
    ),
)
