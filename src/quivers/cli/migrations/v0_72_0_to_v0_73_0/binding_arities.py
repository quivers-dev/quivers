"""Per-argument binding arities replace signature ``binders`` blocks.

A released signature declared binders in their own block, each binding one
variable list across all of its scoped arguments:

    binders
        Lam : binds (x : Term : ty : Type) in (body : Term) -> Term

The surface now gives every constructor argument its own binding arity, so
a constructor may mix bound and unbound arguments (``Let : Term, (x :
Term).Term -> Term``), and binders are ordinary constructors:

    constructors
        Lam : (ty : Type), (x : Term : ty).Term -> Term

Hop kind: rewriting. Each ``binder_decl`` becomes a constructor whose
arguments are, in order, one labeled argument ``(a : S)`` per annotated
variable (the annotation arguments the binder took first) and one argument
``(x_1 : S_1 [: a_1], ..., x_n : S_n).T`` per scoped argument ``(arg :
T)``, binding the same variables. Positional arguments, de Bruijn indices,
the encoder's and decoder's per-argument functions, and the variable
initializers are therefore unchanged; the scoped argument names were
display names and are dropped. Two annotations spelled alike get distinct
labels (``ty``, ``ty1``). The ``binders`` keyword becomes ``constructors``.
A signature lists binders after its constructors (the released runtime
ordered constructors before binders whatever the source order), so a
``binders`` block followed by a ``constructors`` block is moved after the
last one, keeping the order of the decoder's choices and of parameter
initialization.

Probe: a signature without binders parses at v0.72.0 and at HEAD to the
same declaration; ``constructor_decl`` is a reshaped survivor whose domain
sorts are now wrapped in ``constructor_argument`` nodes (recorded below).
The deduction ``binders`` entry keeps its syntax.

Keywords: none new (``binds`` is no longer a keyword).

Cuts: a ``binder_decl`` with a comment inside its variable or argument
lists is refused with its location, since the rewrite replaces those lists.
"""

from __future__ import annotations

from collections.abc import Iterable

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    RewriteExample,
    refusal,
    token_edit,
)


def _converted(view: SchemaView, binder: str) -> str:
    """The new argument list of one released binder declaration.

    Parameters
    ----------
    view : SchemaView
        The released parse.
    binder : str
        The ``binder_decl`` vertex.

    Returns
    -------
    str
        The arguments, comma separated, as the new surface writes them.
    """
    labels: list[str] = []
    variables: list[str] = []
    taken: set[str] = set()
    for variable in view.fields(binder, "binds"):
        name = view.text(view.field(variable, "var") or "")
        sort = view.text(view.field(variable, "sort") or "")
        annotation = view.field(variable, "annot")
        annotation_sort = view.field(variable, "annot_sort")
        if annotation is None or annotation_sort is None:
            variables.append(f"{name} : {sort}")
            continue
        label = view.text(annotation)
        suffix = 1
        while label in taken:
            label = f"{view.text(annotation)}{suffix}"
            suffix += 1
        taken.add(label)
        labels.append(f"({label} : {view.text(annotation_sort)})")
        variables.append(f"{name} : {sort} : {label}")
    bound = ", ".join(variables)
    scoped = [
        f"({bound}).{view.text(view.field(argument, 'sort') or '')}"
        for argument in view.fields(binder, "scoped")
    ]
    return ", ".join([*labels, *scoped])


def _argument_span(view: SchemaView, binder: str) -> tuple[int, int]:
    """The bytes from ``binds`` to the end of the scoped argument list.

    Parameters
    ----------
    view : SchemaView
        The released parse.
    binder : str
        The ``binder_decl`` vertex.

    Returns
    -------
    tuple of int
        The span to replace.

    Raises
    ------
    MigrationError
        If a comment lies inside it.
    """
    binds = token_edit(view, binder, "binds", "")
    arrow = token_edit(view, binder, "->", "")
    end = arrow.start
    while end > binds.start and view.source[end - 1 : end] in (b" ", b"\t"):
        end -= 1
    text = view.source[binds.start : end]
    if b"#" in text:
        raise refusal(
            view,
            binds.start + text.index(b"#"),
            "a comment inside a binder's variable or argument lists has no place "
            "in the per-argument form",
            f"`{view.text(view.field(binder, 'name') or '')} : "
            f"{_converted(view, binder)} -> ...` with the comment on its own line",
        )
    return binds.start, end


def _binder_lines(view: SchemaView, block: str) -> str:
    """A released ``binders`` block written as a ``constructors`` block.

    Parameters
    ----------
    view : SchemaView
        The released parse.
    block : str
        The ``signature_binders`` vertex.

    Returns
    -------
    str
        The block's text with ``binders`` replaced and every declaration
        converted, starting at the keyword.
    """
    start, end = view.span(block)
    pieces: list[str] = []
    cursor = start
    keyword = token_edit(view, block, "binders", "")
    pieces.append(view.source[cursor : keyword.start].decode("utf-8"))
    pieces.append("constructors")
    cursor = keyword.end
    for child in view.positional(block):
        if view.kind(child) != "binder_decl":
            continue
        low, high = _argument_span(view, child)
        pieces.append(view.source[cursor:low].decode("utf-8"))
        pieces.append(_converted(view, child))
        cursor = high
    pieces.append(view.source[cursor:end].decode("utf-8"))
    return "".join(pieces)


def _collect_signature(view: SchemaView, vid: str) -> Iterable[Edit]:
    """Rewrite every ``binders`` block of one signature.

    Parameters
    ----------
    view : SchemaView
        The released parse.
    vid : str
        The ``signature_decl`` vertex.

    Returns
    -------
    Iterable of Edit
        The edits.
    """
    children = view.positional(vid)
    kinds = [view.kind(child) for child in children]
    last_constructors = max(
        (i for i, kind in enumerate(kinds) if kind == "signature_constructors"),
        default=-1,
    )
    edits: list[Edit] = []
    moved: list[str] = []
    for position, (child, kind) in enumerate(zip(children, kinds, strict=True)):
        if kind != "signature_binders":
            continue
        if position < last_constructors:
            start, end = view.span(child)
            line_start = view.source.rfind(b"\n", 0, start) + 1
            moved.append(view.source[line_start:start].decode("utf-8"))
            moved.append(_binder_lines(view, child))
            edits.append(Edit(start=line_start, end=end, replacement=""))
            continue
        edits.append(token_edit(view, child, "binders", "constructors"))
        for binder in view.positional(child):
            if view.kind(binder) != "binder_decl":
                continue
            low, high = _argument_span(view, binder)
            edits.append(
                Edit(start=low, end=high, replacement=_converted(view, binder))
            )
    if moved:
        _, anchor = view.span(children[last_constructors])
        text = "".join(moved)
        if not text.endswith("\n"):
            text += "\n"
        edits.append(Edit(start=anchor, end=anchor, replacement=text))
    return edits


_PLAIN = b"""signature Tree
    sorts
        Node : object [dim=8]
        Label : data [vocab=["a", "b"]]
    constructors
        Leaf : Label -> Node
        Branch : Node, Node -> Node
        Empty : -> Node
"""

_DEDUCTION_BINDERS = b"""object Term : FinSet 4

deduction Logic : Term -> Term [semiring=Boolean, start=S, depth=3]
    atoms S, NP, every, dog
    binders Lam
    rule app : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "every" : NP = Lam(x, every)
        "dog" : S = dog
"""

_ANNOTATED = b"""signature STLC
    sorts
        Term : object
        Type : object
        Name : data
    constructors
        App   : Term, Term -> Term
        Base  : Name -> Type
    binders
        Lam : binds (x : Term : ty : Type) in (body : Term) -> Term
"""

_ANNOTATED_AFTER = b"""signature STLC
    sorts
        Term : object
        Type : object
        Name : data
    constructors
        App   : Term, Term -> Term
        Base  : Name -> Type
    constructors
        Lam : (ty : Type), (x : Term : ty).Term -> Term
"""

_SEVERAL = b"""signature Pairs
    sorts
        T : object
        U : object
    constructors
        Pair : T, U -> T
    binders
        Split : binds (x : T : a : U, y : U : a : U) in (left : T, right : U) -> T
        Exists : binds (x : T) in (body : T) -> T
"""

_SEVERAL_AFTER = b"""signature Pairs
    sorts
        T : object
        U : object
    constructors
        Pair : T, U -> T
    constructors
        Split : (a : U), (a1 : U), (x : T : a, y : U : a1).T, (x : T : a, y : U : a1).U -> T
        Exists : (x : T).T -> T
"""

_BEFORE = b"""signature Q
    sorts
        F : object
    binders
        All : binds (x : F) in (body : F) -> F
    constructors
        Not : F -> F
"""

_BEFORE_AFTER = b"""signature Q
    sorts
        F : object
    constructors
        Not : F -> F
    constructors
        All : (x : F).F -> F
"""

_COMMENTED = b"""signature C
    sorts
        F : object
    binders
        All : binds (
            x : F,  # the bound variable
        ) in (body : F) -> F
"""

FEATURE = Feature(
    name="binding_arities",
    vertex_collectors={"signature_decl": _collect_signature},
    source_rule_coverage=frozenset(
        {"signature_binders", "binder_decl", "binder_var_decl", "binder_arg_decl"}
    ),
    probes=(
        IdentityProbe(
            name="first_order_signature",
            source=_PLAIN,
            reshaped=(
                "constructor_decl wraps each domain sort in a constructor_argument "
                "node with no bound variables; the sorts, their order, and the "
                "codomain are the same, so the declaration means the same"
            ),
        ),
        IdentityProbe(name="deduction_binders", source=_DEDUCTION_BINDERS),
    ),
    rewrites=(
        RewriteExample(name="annotated", source=_ANNOTATED, expected=_ANNOTATED_AFTER),
        RewriteExample(name="several", source=_SEVERAL, expected=_SEVERAL_AFTER),
        RewriteExample(name="before", source=_BEFORE, expected=_BEFORE_AFTER),
    ),
    cuts=(
        Cut(
            name="comment_in_lists",
            source=_COMMENTED,
            line=6,
            column=21,
            replacement="`All : (x : F).F -> ...` with the comment on its own line",
        ),
    ),
)
