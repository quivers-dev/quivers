"""Binding signatures are ``syntax`` declarations with per-argument arities.

The declaration keyword ``signature`` is now ``syntax`` (``syntax Lambda``),
which leaves ``signature`` to module signatures; every released signature
declaration is respelled, and nothing else about it changes.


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

Probe: a signature without binders parses at v0.72.0 and, respelled
``syntax``, at HEAD to the same declaration (the rewrite example
``first_order_signature``); ``constructor_decl`` is a reshaped survivor
whose domain sorts are now wrapped in ``constructor_argument`` nodes, with
the same sorts, order, and codomain. The rules ``signature_decl``,
``signature_sorts``, ``signature_constructors``,
``signature_vertex_kinds``, ``signature_edge_kinds``, and the hidden
``_signature_body_entry`` are renamed ``syntax_*`` with unchanged bodies. The deduction ``binders`` entry keeps
its syntax.

Keywords: ``syntax`` (contextual: a keyword only where a declaration
starts; keyword_collisions.py finds 0 hits in the corpus, and the probe
``syntax_as_a_name`` uses it as a program, parameter, atom, and exported
name). ``binds`` is no
longer a keyword.

The structural generated names change with the families: a signature's
finite decoder family ``Sig__SValue`` is its sort family ``Sig.S``, whose
constructors keep their own names (``Sig__C`` becomes ``C``); a decoder's
``D__law`` and ``D__nll`` are ``D.law`` and ``D.nll``; and an encoder takes
family values itself, so ``E__encode_value`` becomes ``E``. A file
collector respells every identifier that is exactly one of these names of
a declaration in the same file.

Cuts: a ``binder_decl`` with a comment inside its variable or argument
lists is refused with its location, since the rewrite replaces those lists.
"""

from __future__ import annotations

from collections.abc import Iterable

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    _identifier_occurrences,
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    Keyword,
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
    """Respell one signature ``syntax`` and rewrite its ``binders`` blocks.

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
    edits: list[Edit] = [token_edit(view, vid, "signature", "syntax")]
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


def _generated_renames(view: SchemaView) -> dict[str, str]:
    """The released spellings of a file's structural generated names.

    Parameters
    ----------
    view : SchemaView
        The released parse.

    Returns
    -------
    dict of str to str
        Old spelling to new: ``Sig__SValue`` to ``Sig.S`` and ``Sig__C`` to
        ``C`` for every object sort and constructor of a term signature
        declared in the file, ``D__law`` and ``D__nll`` to ``D.law`` and
        ``D.nll`` for every decoder, and ``E__encode_value`` to ``E`` for
        every encoder.
    """
    renames: dict[str, str] = {}
    for declaration in view.top_level_decls():
        kind = view.kind(declaration)
        name_vid = view.field(declaration, "name")
        if name_vid is None:
            continue
        name = view.text(name_vid)
        if kind == "decoder_decl":
            renames[f"{name}__law"] = f"{name}.law"
            renames[f"{name}__nll"] = f"{name}.nll"
        elif kind == "encoder_decl":
            renames[f"{name}__encode_value"] = name
        elif kind == "signature_decl":
            for block in view.positional(declaration):
                if view.kind(block) == "signature_sorts":
                    for sort in view.positional(block):
                        if view.kind(sort) != "sort_decl":
                            continue
                        sort_name = view.text(view.field(sort, "name") or "")
                        renames[f"{name}__{sort_name}Value"] = f"{name}.{sort_name}"
                if view.kind(block) in ("signature_constructors", "signature_binders"):
                    for item in view.positional(block):
                        if view.kind(item) not in ("constructor_decl", "binder_decl"):
                            continue
                        item_name = view.text(view.field(item, "name") or "")
                        renames[f"{name}__{item_name}"] = item_name
    return renames


def _collect_generated_names(view: SchemaView) -> Iterable[Edit]:
    """Respell references to structural generated names.

    The renames are exact: an identifier is rewritten only when its whole
    spelling is a released generated name of a declaration in the same
    file. A new spelling may already occur, since a constructor's name is
    declared in its signature. Nested identifier vertices that share a
    span are rewritten once.

    Parameters
    ----------
    view : SchemaView
        The released parse.

    Returns
    -------
    Iterable of Edit
        One edit per occurrence.
    """
    renames = _generated_renames(view)
    if not renames:
        return []
    spans = {
        (start, end): text
        for start, end, text in _identifier_occurrences(view)
        if text in renames
    }
    return [
        Edit(start=start, end=end, replacement=renames[text])
        for (start, end), text in sorted(spans.items())
    ]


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

_NAMED_SYNTAX = b"""object Q : FinSet 2

program syntax(rate : Real) : Q -> Q
    let syntax_rate = rate * 2.0
    let x <- sample Bernoulli(probs=0.5)
    return x

define syntax_weight(syntax : Real) : Real !{} =
    return syntax

deduction Parse : Q -> Q [semiring=Boolean, start=S, depth=2]
    atoms S, NP, syntax
    rule app : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "x" : NP = syntax

export syntax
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

_ANNOTATED_AFTER = b"""syntax STLC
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

_SEVERAL_AFTER = b"""syntax Pairs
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

_BEFORE_AFTER = b"""syntax Q
    sorts
        F : object
    constructors
        Not : F -> F
    constructors
        All : (x : F).F -> F
"""

_GENERATED = b"""signature Tiny
    sorts
        Term : object [dim=2]
    constructors
        Red : -> Term
        Blue : -> Term

encoder E : Tiny

decoder D : Tiny [depth=1, max_candidates=2]
    body |-> recursive

instance random : Random

define draw(code : Tensor[Real]([2])) : Tiny__TermValue !{random} =
    let law <- D__law(code)
    perform random.sample[Tiny__TermValue](site("decoded"), law)

define score(point : Tiny__TermValue) : Real !{} =
    let encoded <- E__encode_value(point)
    case point motive => Real
        Tiny__Red =>
            return encoded[0]
        Tiny__Blue =>
            return encoded[1]
"""

_GENERATED_AFTER = b"""syntax Tiny
    sorts
        Term : object [dim=2]
    constructors
        Red : -> Term
        Blue : -> Term

encoder E : Tiny

decoder D : Tiny [depth=1, max_candidates=2]
    body |-> recursive

instance random : Random

define draw(code : Real[Fin 2]) : Tiny.Term !{random} =
    let law <- D.law(code)
    perform random.sample[Tiny.Term](site("decoded"), law)

define score(point : Tiny.Term) : Real !{} =
    let encoded <- E(point)
    case point motive => Real
        Red =>
            return encoded[0]
        Blue =>
            return encoded[1]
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
    file_collectors=(_collect_generated_names,),
    source_rule_coverage=frozenset(
        {
            "signature_decl",
            "_signature_body_entry",
            "signature_sorts",
            "signature_constructors",
            "signature_vertex_kinds",
            "signature_edge_kinds",
            "signature_binders",
            "binder_decl",
            "binder_var_decl",
            "binder_arg_decl",
        }
    ),
    probes=(
        IdentityProbe(name="deduction_binders", source=_DEDUCTION_BINDERS),
        IdentityProbe(name="syntax_as_a_name", source=_NAMED_SYNTAX),
    ),
    rewrites=(
        RewriteExample(
            name="first_order_signature",
            source=_PLAIN,
            expected=b"syntax" + _PLAIN.removeprefix(b"signature"),
        ),
        RewriteExample(name="annotated", source=_ANNOTATED, expected=_ANNOTATED_AFTER),
        RewriteExample(name="several", source=_SEVERAL, expected=_SEVERAL_AFTER),
        RewriteExample(name="before", source=_BEFORE, expected=_BEFORE_AFTER),
        RewriteExample(
            name="generated_names", source=_GENERATED, expected=_GENERATED_AFTER
        ),
    ),
    keywords=(Keyword(word="syntax", policy="contextual"),),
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

__all__: list[str] = []
