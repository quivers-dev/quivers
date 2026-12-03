"""Typed holes: ``?name`` in value, type, and declaration positions.

The release adds the token ``?`` and three rules that start with it: a value
hole ``?x`` or ``?x : T`` (``let_hole``, an atom of the shared expression
tree), a type hole ``?A`` (``qiec_type_hole``, a QIEC type expression), and
a declaration hole ``?f[..](..) : T !{e}`` (``typed_hole_decl``, a
top-level declaration, the header of a ``define`` without its body). A
module with holes checks and runs on the reference machine; every export
path refuses it.

Hop kind: identity. ``?`` lexed nowhere at v0.72.0, so no v0.72.0 file can
contain any of the three forms, and every new rule begins with it. Adding
an alternative to ``_let_atom``, ``_qiec_type_expr``, ``_qiec_value_type``,
and ``_declaration`` cannot change the parse of a file that has no ``?``,
and the elaboration of every other form is unchanged.

Probe: every tracked ``.qvr`` file and every fenced ``qvr`` block of every
tracked Markdown file (686 sources) parsed with the v0.72.0 grammar: 0
occurrences of ``?``, inside or outside comments and strings
(``probe_question_mark.py``). The declared probes below exercise each rule
the new alternatives join: value positions (returns, pure and monadic
bindings, call arguments, operators), type positions (parameter, result,
binder-bound, and nested type applications), and a ``define`` header,
parsing to identical trees at both revisions and passing through the hop
unchanged.

Keywords: none (``?`` is punctuation).

Cuts: none.
"""

from __future__ import annotations

from quivers.cli.migrations._features import Feature, IdentityProbe

__all__: list[str] = []

_VALUES = b"""define clamp(x : Int, lo : Int, hi : Int) : Int !{} =
    if x < lo then
        return lo
    else
        let y = x + 1
        let z <- clamp(y, lo, hi)
        return z * 2
"""

_TYPES = b"""family Pair[A : Type] : Type
    constructor MkPair : A * A -> Pair[A]

define first[A : Type](p : Pair[A], fallback : A) : A !{} =
    return fallback

define nested(xs : Pair[Pair[Int]]) : Pair[Pair[Int]] !{} =
    return xs
"""

_DECLARATIONS = b"""define identity[A : Type](x : A) : A !{} =
    return x

define seed() : Int !{} =
    return 7
"""

FEATURE = Feature(
    name="typed_holes",
    vertex_collectors={},
    file_collectors=(),
    source_rule_coverage=frozenset(),
    probes=(
        IdentityProbe(name="value-positions", source=_VALUES),
        IdentityProbe(name="type-positions", source=_TYPES),
        IdentityProbe(name="define-headers", source=_DECLARATIONS),
    ),
    rewrites=(),
    cuts=(),
    keywords=(),
)
