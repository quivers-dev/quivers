"""A binder over ``Fin e`` ranges over elements, read as integers by ``int``.

In ``for i : Fin n. body`` (and in a reduction ``op over i : Fin n.
body``) the binder ``i`` is an element of the finite type ``Fin n``. At
v0.97.0 it was the ``Int`` position itself, so ``i + 1``, ``i < j``,
``real(i)`` and ``f(i)`` read an ``Int``; ``Fin n`` is not closed under
arithmetic, and the hop rewrites each such use to ``int(i)``, the element's
position, which is the value v0.97.0 read. Three uses keep their spelling,
since they read the same either way: a direct index of a selection
(``m[i]``, ``m[i, j]``), which a later feature reconciles where the two
releases choose different axes; an equality or inequality between two
binders over the same written ``Fin e``, which compares positions; and an
argument already passed to ``int``. The rewrite reads only the binders'
scopes: a nested binder, a lambda parameter, a case binder or a factor
variable of the same name shadows the outer binder in its body.
"""

from __future__ import annotations

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    insert_at,
)

__all__: list[str] = []

type Scope = dict[str, str | None]
"""Each name in scope: the written extent of a ``Fin`` binder, or ``None``
for a name that shadows one."""

_COMPARISONS = frozenset({"==", "!="})


def _normal(view: SchemaView, vid: str) -> str:
    return " ".join(view.text(vid).split())


def _binder_scope(view: SchemaView, vid: str, scope: Scope) -> Scope:
    """The scope of a tabulation's or reduction's body."""
    inner = dict(scope)
    for binder in view.fields(vid, "binders"):
        name = view.field(binder, "name")
        axis = view.field(binder, "axis")
        if name is None:
            continue
        written = None
        if axis is not None and view.kind(axis) == "qiec_fin_type":
            extent = view.field(axis, "extent")
            written = _normal(view, extent if extent is not None else axis)
        inner[view.text(name)] = written
    return inner


def _shadowing(view: SchemaView, vid: str) -> tuple[str, ...]:
    """The fields of a binding expression that name what its body binds."""
    kind = view.kind(vid)
    if kind == "let_lambda":
        return ("param",)
    if kind == "let_case_branch":
        return ("binder",)
    if kind == "let_factor_binder":
        return ("var",)
    return ()


class _Walk:
    """One file's ``Fin`` binder uses, collected in a scoped walk."""

    def __init__(self, view: SchemaView) -> None:
        self.view = view
        self.parents = {edge.tgt: edge.src for edge in view.schema.edges}
        self.edits: list[Edit] = []

    def visit(self, vid: str, scope: Scope) -> None:
        view = self.view
        kind = view.kind(vid)
        if kind == "let_var":
            self._use(vid, scope)
            return
        if kind in ("let_tabulation", "let_reduction"):
            inner = _binder_scope(view, vid, scope)
            for child in view.outgoing_vids(vid):
                self.visit(child, inner if child == view.field(vid, "body") else scope)
            return
        if kind == "let_factor":
            inner = dict(scope)
            for binder in view.fields(vid, "binders"):
                name = view.field(binder, "var")
                if name is not None:
                    inner[view.text(name)] = None
            for child in view.outgoing_vids(vid):
                self.visit(
                    child, scope if child in view.fields(vid, "binders") else inner
                )
            return
        shadowed = _shadowing(view, vid)
        if shadowed:
            inner = dict(scope)
            for field in shadowed:
                name = view.field(vid, field)
                if name is not None:
                    inner[view.text(name)] = None
            for child in view.outgoing_vids(vid):
                self.visit(child, inner)
            return
        for child in view.outgoing_vids(vid):
            self.visit(child, scope)

    def _use(self, vid: str, scope: Scope) -> None:
        view = self.view
        extent = scope.get(view.text(vid))
        if extent is None:
            return
        parent = self.parents.get(vid)
        if parent is not None:
            if view.kind(parent) == "let_index" and vid in view.fields(
                parent, "indices"
            ):
                return
            if view.kind(parent) == "let_call":
                head = view.field(parent, "func")
                if head is not None and view.text(head) == "int":
                    if view.fields(parent, "args") == [vid]:
                        return
            if (
                view.kind(parent) == "let_binop"
                and view.consts(parent).get("field:op") in _COMPARISONS
            ):
                operands = [item for item in view.outgoing_vids(parent) if item != vid]
                if (
                    len(operands) == 1
                    and view.kind(operands[0]) == "let_var"
                    and scope.get(view.text(operands[0])) == extent
                ):
                    return
        start, end = view.span(vid)
        self.edits.append(insert_at(start, "int("))
        self.edits.append(insert_at(end, ")"))


def integer_uses(view: SchemaView) -> list[Edit]:
    """Wrap each use of a ``Fin`` binder as an integer in ``int``.

    Parameters
    ----------
    view : SchemaView
        The parse of a released file.

    Returns
    -------
    list[Edit]
        An ``int(`` before and a ``)`` after each such use.
    """
    walk = _Walk(view)
    for declaration in view.top_level_decls():
        walk.visit(declaration, {})
    return walk.edits


FEATURE = Feature(
    name="fin_binder_positions",
    file_collectors=(integer_uses,),
    probes=(
        IdentityProbe(
            name="indices-equalities-and-named-binders",
            source=b"""object Side : {left, right}

define f(m : Real[Fin 3, Fin 3], s : Real[Side]) : Real[Fin 3, Fin 3] !{} =
    return for i : Fin 3, j : Fin 3. select(i == j, m[i, j], int(i) * sum(for w : Side. s[w]))
""",
        ),
    ),
    rewrites=(
        RewriteExample(
            name="arithmetic-calls-and-comparisons",
            source=b"""define f(m : Real[Fin 4]) : Real[Fin 3, Fin 3] !{} =
    return for i : Fin 3, j : Fin 3. select(i < j, m[i + 1], real(i) + real(j))
""",
            expected=b"""define f(m : Real[Fin 4]) : Real[Fin 3, Fin 3] !{} =
    return for i : Fin 3, j : Fin 3. select(int(i) < int(j), m[int(i) + 1], real(int(i)) + real(int(j)))
""",
        ),
        RewriteExample(
            name="reductions-and-shadowing",
            source=b"""define g(x : Real[Fin 3]) : Real !{} =
    return sum over k : Fin 3. x[k] * real(k) + sum(map(k -> k * 2.0, x))
""",
            expected=b"""define g(x : Real[Fin 3]) : Real !{} =
    return sum over k : Fin 3. x[k] * real(int(k)) + sum(map(k -> k * 2.0, x))
""",
        ),
        RewriteExample(
            name="comparison-across-extents",
            source=b"""define h(n : Real[Fin 3, Fin 2]) : Real[Fin 3, Fin 2] !{} =
    return for i : Fin 3, j : Fin 2. select(i == j, 1.0, 0.0)
""",
            expected=b"""define h(n : Real[Fin 3, Fin 2]) : Real[Fin 3, Fin 2] !{} =
    return for i : Fin 3, j : Fin 2. select(int(i) == int(j), 1.0, 0.0)
""",
        ),
    ),
)
