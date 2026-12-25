"""Arities are comma lists, and ``*`` is only the product type.

What precedes ``->`` in a family constructor, an effect operation, or a
deduction item constructor is an arity: the list of the sorts the
constructor or operation takes, as in a theory's operations and a syntax's
constructors, which already separate it by commas. The working grammar
separates every arity by commas, and a ``*`` in an arity entry is the
product type, so ``constructor C : A * B -> T`` declares one field of type
``A * B``, the constructor ``constructor C : (A * B) -> T`` declares.

At v0.97.0 the same text declared two fields, ``A`` and ``B``. The text
parses at both revisions with different meanings, so the hop rewrites
every arity separator. The rewrite needs no types: at v0.97.0 an arity
entry is a value type, which holds no unparenthesized ``*``, so every
``*`` among a declaration's own tokens between its first entry and its
``->`` separates two entries, and every product written inside an entry
is inside a parenthesized, applied or tensor type, a node of its own the
rewrite never reads. The separator ``A * B`` becomes ``A, B``: the
spaces before the ``*`` go, and one space follows the comma when none
did. Nothing else changes, so each declaration keeps its fields, their
types and its result, and so its content hash.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import Edit, Feature, RewriteExample

__all__: list[str] = []

_DECLARATIONS = (
    "qiec_constructor_decl",
    "qiec_operation_decl",
    "deduction_item_constructor",
)
"""The declarations whose arity this feature rewrites."""


def separator_edits(view: SchemaView, vid: str) -> list[Edit]:
    """Rewrite each ``*`` that separates two arity entries to a comma.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.
    vid : str
        A ``qiec_constructor_decl``, ``qiec_operation_decl`` or
        ``deduction_item_constructor``.

    Returns
    -------
    list[Edit]
        One edit per separator, each replacing the spaces before the
        ``*`` and the ``*`` itself by a comma, followed by a space when no
        whitespace follows the ``*``. Every ``*`` among the declaration's
        own tokens is a separator, since an entry's products are nodes of
        their own.
    """
    edits: list[Edit] = []
    for run_start, text in view.interstitials(vid):
        index = text.find("*")
        while index >= 0:
            offset = run_start + len(text[:index].encode("utf-8"))
            begin = index
            while begin > 0 and text[begin - 1] in " \t":
                begin -= 1
            after = text[index + 1 : index + 2] or view.source[
                offset + 1 : offset + 2
            ].decode("utf-8", errors="replace")
            edits.append(
                Edit(
                    start=run_start + len(text[:begin].encode("utf-8")),
                    end=offset + 1,
                    replacement="," if after in (" ", "\t", "\n", "\r") else ", ",
                )
            )
            index = text.find("*", index + 1)
    return edits


FEATURE = Feature(
    name="arity_lists",
    vertex_collectors={kind: separator_edits for kind in _DECLARATIONS},
    rewrites=(
        RewriteExample(
            name="family-constructors",
            source=b"""family Pair : Type
    constructor Both : Int * Int -> Pair
    constructor Three : Int*Bool  *  String -> Pair
    constructor Nested : (Int * Int) * Vec[Int * Bool](2) -> Pair  # one product each
    constructor Single : (Int * Int) -> Pair
    constructor Leaf : Pair
""",
            expected=b"""family Pair : Type
    constructor Both : Int, Int -> Pair
    constructor Three : Int, Bool,  String -> Pair
    constructor Nested : (Int * Int), Vec[Int * Bool](2) -> Pair  # one product each
    constructor Single : (Int * Int) -> Pair
    constructor Leaf : Pair
""",
        ),
        RewriteExample(
            name="indexed-family-constructor",
            source=b"""index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A * Vec[A](m) -> Vec[A](S(m))
""",
            expected=b"""index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A, Vec[A](m) -> Vec[A](S(m))
""",
        ),
        RewriteExample(
            name="effect-operations",
            source=b"""effect Choose
    pick : Bool * Bool * Bool -> Bool
    local : (Real -> Real) * (Unit -> Real !{}) -> Real
""",
            expected=b"""effect Choose
    pick : Bool, Bool, Bool -> Bool
    local : (Real -> Real), (Unit -> Real !{}) -> Real
""",
        ),
        RewriteExample(
            name="deduction-item-constructors",
            source=b"""import std.semiring

object Word : FinSet 4

deduction G[W = std.semiring.Boolean] : Word -> Word [start=S]
    atoms S
    constructor hold : Int * Int * Item -> Item
    constructor mark : Item -> Item
    rule r : span(I, K, S) |- span(I, K, S)
""",
            expected=b"""import std.semiring

object Word : FinSet 4

deduction G[W = std.semiring.Boolean] : Word -> Word [start=S]
    atoms S
    constructor hold : Int, Int, Item -> Item
    constructor mark : Item -> Item
    rule r : span(I, K, S) |- span(I, K, S)
""",
        ),
    ),
)
