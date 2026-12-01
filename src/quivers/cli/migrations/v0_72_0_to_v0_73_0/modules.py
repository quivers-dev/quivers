"""Files as modules: imports, opens, exported declarations, qualified names.

The release makes each file a module. A name is a dotted path in every name
position; ``import``, ``open``, and ``export`` before a declaration are new
statements; generated declarations are named by their parent and a member
path (``G.Item``, ``G.read_goal.Outcomes``) instead of being mangled with
``__`` (``G__Item``, ``G__read_goal__Outcomes``).

Hop kind: rewriting, by token edits.

1. Mangled generated names are rewritten to qualified names. The candidate
   parents are the deductions the file declares (``deduction G`` and
   ``define G = parser(...)``, which elaborates to a deduction). An
   identifier spelled ``G__a__b`` for a candidate ``G`` becomes ``G.a.b``,
   every ``__`` being a separator a generated name introduced; no other
   identifier containing ``__`` is touched, and neither is one the file
   itself declares (an authored ``define G__helper`` keeps its name).
2. ``export NAME`` where ``NAME`` is spelled like a word that starts a
   declaration (``export encoder`` for a morphism named ``encoder``) becomes
   ``export (NAME)``: after ``export`` such a word now starts an exported
   declaration, and a parenthesized name is an export by name.

Visibility: a declaration is private to its module unless exported, and
privacy governs the module graph only. A file run with ``qvr run`` or
compiled with ``quivers.dsl.load`` is the root module and sees its whole
body, so every entry point runnable before the hop stays runnable without
an inserted ``export``, and every ``export NAME`` keeps making ``NAME`` the
compiled program's primary (or a secondary) export: the hop inserts no
``export``.

Probe: the forms whose trees change shape but not meaning parse at v0.72.0
and at HEAD and pass through unchanged: ``perform I.op(...)`` (the request's
instance and operation are one dotted target whose last segment is the
operation), ``chart.goal_weight()`` (a method call on a value is a dotted
call whose head is a local), and postfix forms on a bare morphism name
(``f.dagger``, ``f.marginalize(A)``, ``f.change_base(phi)``, read as the
postfix forms of the morphism ``f``). Each walks to the same AST at both
revisions. A parenthesized postfix (``(f >> g).dagger``) keeps its tree.

Keywords: ``import``, ``open``, ``hiding``: contextual. A statement never
started with an identifier at v0.72.0, ``import`` and ``open`` are keywords
only at a statement's start, and ``hiding`` only after an import's path or
an opened module, so each still lexes as a name everywhere v0.72.0 admits
one; ``keyword_collisions.py import open hiding module`` reports zero
corpus hits (logs/modules/keywords.txt). ``module`` is not a keyword of
this grammar. After ``export`` every declaration keyword is a keyword,
which rewrite 2 handles.

Cuts: ``export`` of a compound morphism expression (``export f >> g``) is
refused at the expression: ``export`` takes a declaration or a declared
name, so the expression is bound with ``define`` and that name exported.
The source rules ``let_method_call`` and the ``instance``/``operation``
fields of ``qiec_effect_request`` are removed at HEAD; their v0.72.0 forms
reparse as the dotted forms above with no edit, which is why
``let_method_call`` is listed in the coverage.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from functools import cache
from pathlib import Path

from quivers.cli.migrations._common import SchemaView
from quivers.cli.migrations._features import (
    Cut,
    Edit,
    Feature,
    IdentityProbe,
    Keyword,
    RewriteExample,
    insert_at,
    refusal,
)

_MANGLED = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*?)__([A-Za-z0-9][A-Za-z0-9_]*)$")

_PACKAGED_GRAMMAR = (
    Path(__file__).resolve().parents[3] / "dsl" / "_grammar_data" / "grammar.json"
)

type _GrammarRule = dict[str, "_GrammarRule"] | list["_GrammarRule"] | str


@cache
def declaration_keywords() -> frozenset[str]:
    """The words that start a declaration in the target grammar.

    They are the leading string tokens of the rules of ``_declaration``,
    read from the packaged grammar, so a declaration added by any feature
    is covered.

    Returns
    -------
    frozenset[str]
        The words.
    """
    grammar = json.loads(_PACKAGED_GRAMMAR.read_text(encoding="utf-8"))
    rules: dict[str, dict] = grammar["rules"]

    def first(rule: dict, seen: frozenset[str]) -> tuple[frozenset[str], bool]:
        kind = rule["type"]
        if kind == "STRING":
            return frozenset({rule["value"]}), False
        if kind == "BLANK":
            return frozenset(), True
        if kind == "SYMBOL":
            name = rule["name"]
            if name in seen or name not in rules or name == "doc_comment_group":
                return frozenset(), name == "doc_comment_group"
            return first(rules[name], seen | {name})
        if kind in (
            "FIELD",
            "PREC",
            "PREC_LEFT",
            "PREC_RIGHT",
            "PREC_DYNAMIC",
            "ALIAS",
        ):
            return first(rule["content"], seen)
        if kind == "CHOICE":
            words: set[str] = set()
            nullable = False
            for member in rule["members"]:
                found, empty = first(member, seen)
                words |= found
                nullable = nullable or empty
            return frozenset(words), nullable
        if kind == "SEQ":
            words = set()
            for member in rule["members"]:
                found, empty = first(member, seen)
                words |= found
                if not empty:
                    return frozenset(words), False
            return frozenset(words), True
        if kind in ("REPEAT", "REPEAT1"):
            found, _ = first(rule["content"], seen)
            return found, kind == "REPEAT"
        return frozenset(), False

    words, _ = first(rules["_declaration"], frozenset({"_declaration"}))
    # Words the grammar still reads as an exported name after ``export``
    # need no parentheses.
    if "_declaration_word" in rules:
        exported_names, _ = first(rules["_declaration_word"], frozenset())
        words = words - exported_names
    return frozenset(word for word in words if re.fullmatch(r"[A-Za-z_]\w*", word))


def _deduction_names(view: SchemaView) -> frozenset[str]:
    """The deductions a v0.72.0 file declares, parser definitions included."""
    names: set[str] = set()
    for vid in view.top_level_decls():
        kind = view.kind(vid)
        name = view.field(vid, "name")
        if name is None:
            continue
        if kind == "deduction_decl":
            names.add(view.text(name))
        elif kind == "define_decl":
            value = view.field(vid, "value")
            if value is not None and view.kind(value) == "parser_expr":
                names.add(view.text(name))
    return frozenset(names)


def _declared_names(view: SchemaView) -> frozenset[str]:
    """Every name a top-level declaration of the file binds."""
    names: set[str] = set()
    for vid in view.top_level_decls():
        for field in ("name", "names"):
            for item in view.fields(vid, field):
                if view.kind(item) == "identifier":
                    names.add(view.text(item))
    return frozenset(names)


def qualified_spelling(text: str, parents: frozenset[str]) -> str | None:
    """The qualified spelling of a mangled generated name, if it is one.

    Parameters
    ----------
    text : str
        An identifier as written at v0.72.0.
    parents : frozenset[str]
        The deductions the file declares.

    Returns
    -------
    str | None
        ``G.a.b`` for ``G__a__b`` with ``G`` a parent, else ``None``.
    """
    for parent in sorted(parents, key=len, reverse=True):
        prefix = parent + "__"
        if not text.startswith(prefix) or len(text) == len(prefix):
            continue
        members = text[len(prefix) :].split("__")
        if any(not member or member[0] == "_" for member in members):
            return None
        return ".".join((parent, *members))
    return None


def _collect_generated_names(view: SchemaView) -> Iterable[Edit]:
    """Rewrite every mangled generated name of the file to its qualified spelling.

    Parameters
    ----------
    view : SchemaView
        The v0.72.0 parse of the file.

    Returns
    -------
    Iterable[Edit]
        One edit per renamed identifier.
    """
    parents = _deduction_names(view)
    if not parents:
        return ()
    declared = _declared_names(view)
    edits: list[Edit] = []
    for vertex in view.schema.vertices:
        if vertex.kind != "identifier":
            continue
        start, end = view.span(vertex.id)
        text = view.source[start:end].decode("utf-8")
        if text in declared or _MANGLED.match(text) is None:
            continue
        spelled = qualified_spelling(text, parents)
        if spelled is not None:
            edits.append(Edit(start=start, end=end, replacement=spelled))
    edits.sort(key=lambda edit: edit.start)
    return edits


def _collect_export(view: SchemaView, vid: str) -> Iterable[Edit]:
    """Parenthesize an exported name spelled like a declaration keyword.

    Parameters
    ----------
    view : SchemaView
        The v0.72.0 parse of the file.
    vid : str
        An ``export_decl`` vertex.

    Returns
    -------
    Iterable[Edit]
        The two insertions around the name, or nothing.

    Raises
    ------
    MigrationError
        If the export is of a compound expression.
    """
    value = view.field(vid, "value")
    if value is None:
        return ()
    start, end = view.span(value)
    if view.kind(value) != "expr_ident":
        expression = view.source[start:end].decode("utf-8")
        raise refusal(
            view,
            start,
            "`export` takes a declaration or a declared name, not an expression",
            f"define exported = {expression} and export exported",
        )
    if view.text(value) in declaration_keywords():
        return (insert_at(start, "("), insert_at(end, ")"))
    return ()


_MANGLED_SOURCE = b"""object Term : FinSet 4

deduction Mix : Term -> Term [semiring=LogProb, start=S, depth=3]
    atoms S, A, B
    rule join : span(I, K, A), span(K, J, B) |- span(I, J, S)
    lexicon
        "a" : A = A
        "b" : B = B

define Mix__helper(x : Real) : Real !{} =
    return x

define keep(item : Mix__Item) : Bool !{} =
    let same <- Mix__eq(item, item)
    return same

define mass(rows : Mix__classify__Outcomes) : Real !{} =
    case rows motive => Real
        Mix__classify__outcome_end =>
            let fixed <- Mix__helper(0.0)
            return fixed
        Mix__classify__outcome_entry(key, weight, tail) =>
            return weight
"""

_MANGLED_EXPECTED = b"""object Term : FinSet 4

deduction Mix : Term -> Term [semiring=LogProb, start=S, depth=3]
    atoms S, A, B
    rule join : span(I, K, A), span(K, J, B) |- span(I, J, S)
    lexicon
        "a" : A = A
        "b" : B = B

define Mix__helper(x : Real) : Real !{} =
    return x

define keep(item : Mix.Item) : Bool !{} =
    let same <- Mix.eq(item, item)
    return same

define mass(rows : Mix.classify.Outcomes) : Real !{} =
    case rows motive => Real
        Mix.classify.outcome_end =>
            let fixed <- Mix__helper(0.0)
            return fixed
        Mix.classify.outcome_entry(key, weight, tail) =>
            return weight
"""

_REQUEST_SOURCE = b"""object Term : FinSet 2

deduction G : Term -> Term [semiring=Boolean, start=S, depth=2]
    atoms S
    lexicon
        "s" : S = S

define pick(x : Bool) : Bool !{G__Search} =
    let y <- perform G__Search.choose(x)
    return y
"""

_REQUEST_EXPECTED = b"""object Term : FinSet 2

deduction G : Term -> Term [semiring=Boolean, start=S, depth=2]
    atoms S
    lexicon
        "s" : S = S

define pick(x : Bool) : Bool !{G.Search} =
    let y <- perform G.Search.choose(x)
    return y
"""

_KEYWORD_EXPORT_SOURCE = b"""object Obs : FinSet 4
object Code : FinSet 2

morphism encoder : Obs -> Code
morphism decoder : Code -> Obs

define reconstruct = encoder >> decoder

export reconstruct
export encoder
export decoder
"""

_KEYWORD_EXPORT_EXPECTED = b"""object Obs : FinSet 4
object Code : FinSet 2

morphism encoder : Obs -> Code
morphism decoder : Code -> Obs

define reconstruct = encoder >> decoder

export reconstruct
export (encoder)
export (decoder)
"""

_DOTTED_FORMS = b"""object A : FinSet 2
object B : FinSet 3

morphism f : A -> B
morphism g : B -> A

define d = f.dagger
define m = f.marginalize(B)
define c = f.change_base(g)
define h = (f >> g).dagger
"""

_REQUESTS = b"""effect Counter
    tick : Int -> Int

instance count : Counter

define step(n : Int) : Int !{count} =
    let next <- perform count.tick(n)
    return next
"""

_METHODS = b"""object Term : FinSet 4
object Weight : Real 1

deduction AB : Term -> Term [semiring=LogProb, start=S, depth=4]
    atoms S, NP, Fwd, the, dog
    rule fwd : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    lexicon
        "the" : Fwd(S, NP) = the
        "dog" : NP = dog

program fit : Term -> Weight
    let chart = parse(AB, sentence)
    score evidence = chart.goal_weight()
    return evidence

export fit
"""

_WORDS = b"""define import(open : Real, hiding : Real) : Real !{} =
    let module = open + hiding
    let total <- import(module, open)
    return total
"""

_RESHAPED = (
    "the dotted name is one identifier token at HEAD; the walker reads the "
    "request target's last segment as the operation, a call whose head is a "
    "local value as a method call, and the trailing segments after a "
    "morphism name as its postfix forms, so each form walks to the AST it "
    "walked to at v0.72.0"
)

_EXPRESSION_EXPORT = b"""object A : FinSet 2

morphism f : A -> A
morphism g : A -> A

export f >> g
"""

FEATURE = Feature(
    name="modules",
    vertex_collectors={"export_decl": _collect_export},
    file_collectors=(_collect_generated_names,),
    source_rule_coverage=frozenset({"let_method_call", "export_decl"}),
    probes=(
        IdentityProbe(name="postfix-forms", source=_DOTTED_FORMS, reshaped=_RESHAPED),
        IdentityProbe(name="effect-requests", source=_REQUESTS, reshaped=_RESHAPED),
        IdentityProbe(name="method-calls", source=_METHODS, reshaped=_RESHAPED),
        IdentityProbe(name="words-as-names", source=_WORDS),
    ),
    rewrites=(
        RewriteExample(
            name="mangled-generated-names",
            source=_MANGLED_SOURCE,
            expected=_MANGLED_EXPECTED,
        ),
        RewriteExample(
            name="mangled-request-instance",
            source=_REQUEST_SOURCE,
            expected=_REQUEST_EXPECTED,
        ),
        RewriteExample(
            name="keyword-spelled-exports",
            source=_KEYWORD_EXPORT_SOURCE,
            expected=_KEYWORD_EXPORT_EXPECTED,
        ),
    ),
    cuts=(
        Cut(
            name="expression-export",
            source=_EXPRESSION_EXPORT,
            line=6,
            column=8,
            replacement="define exported = f >> g and export exported",
        ),
    ),
    keywords=(
        Keyword(word="import", policy="contextual"),
        Keyword(word="open", policy="contextual"),
        Keyword(word="hiding", policy="contextual"),
    ),
)

__all__: list[str] = []
