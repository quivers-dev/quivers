"""Canonical-fixed-point tests for the ``.qvr`` source emitter.

Every ``.qvr`` file in the repo corpus and every compiled fenced
```qvr block in the docs is pushed through ``parse -> emit -> parse ->
emit``. The second parse must succeed and the two emitted texts must
be byte-identical: ``module_to_source`` is a canonical fixed point of
the parse/emit pair.

Run with::

    pytest tests/test_emit_roundtrip.py

QVR corpus
----------

* ``docs/examples/source/**/*.qvr``
* ``tests/benchmarks/models/**/*.qvr``
* ``regression.qvr`` at the repo root

Doc blocks
----------

The round-trip suite uses the source collected by ``tests/test_doc_blocks.py``.
Illustrative fragments are excluded, cumulative blocks are joined, and
source includes are expanded before parsing.

Statement kinds
---------------

Every kind of statement the grammar has is written once, at the top level
of a file, in the body of a functor, and in the body of a signature. A
kind the grammar gains fails here by name until it has a sample, a
reader, and a printer. `parse` reads a file by itself and `loads` reads
it through the module system; each statement is read by both or refused
by both for the same reason.
"""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import textwrap

import pytest

from quivers.dsl import CompileError, loads, parse
from quivers.dsl.ast_nodes import Module
from quivers.dsl.ast_nodes.module_language import ModuleDecl
from quivers.dsl.emit import module_to_source
from quivers.dsl.modules.errors import ModuleError
from quivers.dsl.parser import ParseError
from quivers.dsl.parser.core import parse_tree
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.incremental.migration_gate import corpus_files
from quivers.program import Program
from quivers.qiec.serialization import JsonValue
from tests.test_doc_blocks import _QVR_BLOCKS

_REPO_ROOT = Path(__file__).resolve().parent.parent
_QVR_ROOTS = (
    _REPO_ROOT / "docs" / "examples" / "source",
    _REPO_ROOT / "tests" / "benchmarks" / "models",
)
_QVR_FILES = (_REPO_ROOT / "regression.qvr",)


def _collect_qvr_files() -> list[Path]:
    files = list(corpus_files(str(root) for root in _QVR_ROOTS))
    files.extend(f for f in _QVR_FILES if f.is_file())
    return files


_CORPUS_FILES = _collect_qvr_files()


def _assert_roundtrip(source: str) -> None:
    """parse -> emit -> parse -> emit; the second parse must succeed
    and the two emitted texts must be byte-identical."""
    first = module_to_source(parse(source))
    second = module_to_source(parse(first))
    assert second == first


@pytest.mark.parametrize(
    "path",
    _CORPUS_FILES,
    ids=[str(p.relative_to(_REPO_ROOT)) for p in _CORPUS_FILES],
)
def test_qvr_file_roundtrip(path: Path) -> None:
    _assert_roundtrip(path.read_text())


@pytest.mark.parametrize(
    "source",
    [source for _, _, _, source in _QVR_BLOCKS],
    ids=[f"{path}:blk{index}" for path, index, _, _ in _QVR_BLOCKS],
)
def test_qvr_doc_block_roundtrip(source: str) -> None:
    _assert_roundtrip(source)


def _grammar_statement_kinds() -> frozenset[str]:
    """The node kinds the grammar's statement rule derives."""
    rules = json.loads(
        (_REPO_ROOT / "grammars" / "qvr" / "src" / "grammar.json").read_text()
    )["rules"]
    kinds: set[str] = set()
    pending = [rules["_statement"]]
    seen: set[str] = set()
    while pending:
        node = pending.pop()
        if node["type"] == "SYMBOL":
            name = node["name"]
            if not name.startswith("_"):
                kinds.add(name)
            elif name in rules and name not in seen:
                seen.add(name)
                pending.append(rules[name])
        pending.extend(node.get("members", ()))
        if "content" in node:
            pending.append(node["content"])
    return frozenset(kinds)


_STATEMENT_KINDS = sorted(_grammar_statement_kinds())

_REFUSED_IN_A_FILE = {
    "pragma_inner": ("#![depth = 3]\n", "a pragma inner is no declaration"),
    "pragma_outer": (
        "#[depth = 3]\nobject A : FinSet 2\n",
        "a pragma outer is no declaration",
    ),
}
"""The kinds the reader refuses at the top level, with the refusal."""

_REFUSED_IN_A_BODY = {
    "experiment_decl": "an experiment is declared at the top level of a file",
    "exported_decl": "`import` belongs at the top of a file",
    "import_decl": "`import` belongs at the top of a file",
}
"""The kinds whose sample the reader refuses in a body, with the refusal."""

_SAMPLES = {
    "bijector_decl": r"""
bijector Cube(scale : Real) [scale=positive] : Real -> Real
    define forward(x : Real) : Real !{} =
        return scale * x * x * x
    define inverse(y : Real) : Real !{} =
        return sign(y) * pow(abs(y) / scale, 1.0 / 3.0)
    define log_abs_det_jacobian(x : Real) : Real !{} =
        return log(3.0 * scale * x * x)
""",
    "bundle_decl": r"""
bundle lp_rules : [fwd_app, bwd_app, perm]
""",
    "category_decl": r"""
category A, B
""",
    "composition_decl": r"""
composition real [level=algebra]
""",
    "computation_decl": r"""
define invoke() : Real !{} =
    pair()
""",
    "computation_spec": r"""
define zero() : T !{}
""",
    "contraction_decl": r"""
contraction mul (
    f : A -> B,
    g : A -> B,
) : A -> B [rule=real]
""",
    "decoder_decl": r"""
decoder D : LF [depth=8]
    body |-> recursive
""",
    "deduction_decl": r"""
deduction B[W = std.semiring.Boolean] : Domain -> Domain
    extends Steps
""",
    "deduction_signature_decl": r"""
deduction signature English
    atoms S, span
""",
    "deduction_spec": r"""
deduction G : A -> B
""",
    "define_decl": r"""
define g = f >> f
""",
    "deriving_decl": r"""
deriving (Ord, Hash) for Term
""",
    "distribution_spec": r"""
distribution Shifted(loc : Real, scale : Real) [scale=positive] : Real
""",
    "distribution_decl": r"""
distribution Shifted(loc : Real, scale : Real) [scale=positive] : Real
    define log_density(y : Real) : Real !{} =
        let z = (y - loc) / scale
        return -0.5 * z * z - log(scale) - 0.9189385332046727
    define log_cdf(y : Real) : Real !{} =
        return log_ndtr((y - loc) / scale)
    define log_ccdf(y : Real) : Real !{} =
        return log_ndtr((loc - y) / scale)
    define sample() : Real !{random} =
        let e <- perform random.sample[Real](site("e"), Normal(loc=0.0, scale=1.0))
        return loc + scale * e
""",
    "effect_decl": r"""
effect Env
    ask : Real
""",
    "effect_instance_decl": r"""
instance tap : Tap
""",
    "effect_law_decl": r"""
effect_law stable_reading [instance=world, operations=[holds], left=read_twice, right=agreed]
""",
    "effect_law_owner_decl": r"""
effect_law for toss
    estimator coin_gradient at "coin" = score
""",
    "encoder_decl": r"""
encoder bow_enc : Seq0 [factory=bow_encoder]
""",
    "example_decl": r"""
example "doubling three" =
    expect double(3) == 6
""",
    "experiment_decl": r"""
experiment recordings
    program levels
    fix k = 2
    infer sample
    seed 1
""",
    "export_decl": r"""
export r
""",
    "exported_decl": r"""
export import std.fn
""",
    "family_spec": r"""
family T : Type
""",
    "handler_decl": r"""
handler draw for Random : Real -> Real [coverage=total, implementation=foreign]
    sample[A : Type] resumes 1
""",
    "hole_decl": r"""
hole Lex : Lexicon
""",
    "implicit_decl": r"""
implicit module IntEq : Eq with family T = Int
    export family T : Type = Int
    export define eq(x : Int, y : Int) : Bool !{} =
        return x == y
""",
    "import_decl": r"""
import Lex
""",
    "index_decl": r"""
index Dir = Fwd | Bwd
""",
    "index_map_decl": r"""
index map Dual : Dir -> Dir
    Fwd => Bwd
    Bwd => Fwd
""",
    "indexed_family_decl": r"""
family Item : Type
    constructor Num : Int -> Item
""",
    "interpretation_decl": r"""
interpret evaluate [structure=cartesian] : Scope -> Real
    rule Bind = choose
""",
    "judgment_decl": r"""
judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out)
    rule var : lookup(ctx, i, A) |- Ty(ctx, Term.var(i), A)
    rule lam : Ty((ctx, x : A), M[x], B) |- Ty(ctx, Lam(x. M[x]), Arr(A, B))
    rule app : Ty(ctx, F, Arr(A, B)), Ty(ctx, N, A) |- Ty(ctx, App(F, N), B)
    rule c : |- Ty(ctx, Const("c"), Base("o"))
    rule id[a] : |- Ty(ctx, Const("id"), Arr(a, a))
""",
    "lexicon_decl": r"""
lexicon Verbals for CCGCore
    atoms barks
    "barks" : Bwd(S, NP) = barks
""",
    "link_decl": r"""
link Lex = lexicon.core
""",
    "loss_decl": r"""
loss completed [weight=0.01, on=chart(Parse)]
    -chart.goal_weight()
""",
    "meta_decl": r"""
meta define square(x : Int) : Int !{} =
    return x * x
""",
    "model_decl": r"""
model Disjunction = reduct Booleans along additive
""",
    "module_decl": r"""
module B = Model(Zero)
""",
    "module_spec": r"""
module M : S
""",
    "morphism_decl": r"""
morphism s : X -> Y
""",
    "notation_decl": r"""
notation LambdaNotation for Lambda
    lam : "λ" x ". " M => Lam(x. M)
    app : M " " N [assoc=left] => App(M, N)
    pair : "⟨" A ", " B "⟩" => Pair(A, B)
    let_ : "let " x " = " A " in " B => Let(A, x. B)
    const : n => Const(n)
    app > lam
    lam = let_
""",
    "object_decl": r"""
object B : {b1}
""",
    "open_decl": r"""
open M
""",
    "open_notation_decl": r"""
open notation L
""",
    "pattern_synonym_decl": r"""
pattern Redex(body, arg) = App(Lam(body), arg)
""",
    "program_decl": r"""
program ssm : Driver -> State
    let h <- apply run_all
    return h
""",
    "program_spec": r"""
program draw(scale : Real) : Row -> Values [effects = [Sample]] returns Real
""",
    "property_decl": r"""
property "every word is short" [cases=60, seed=5] forall (xs : Bits) =
    expect size(xs) < 3
""",
    "record_decl": r"""
record Weights {copy : Real[Fin 3]}
""",
    "relation_compose_decl": r"""
relation channel = compose(typo, normalize)
""",
    "relation_decl": r"""
relation typo [algebra=markov, states=2]
    input Letters
    output Letters
    initial 0 [weight=one]
    arc 0 -> 1 [labels=(0, 1), weight=error]
    final 1 [weight=one]
""",
    "relation_transform_decl": r"""
relation read = invert(perceive)
""",
    "rule_decl": r"""
rule app[X, Y] : X / Y, Y |- X
""",
    "schema_decl": r"""
schema perm[X Y : Cat] : X / Y -> X \ Y
""",
    "scoped_operation_decl": r"""
scoped_operation local_binding [instance=scoping, elaborator=local_elaboration]
""",
    "score_binding_decl": r"""
define mass : Real = pair_weight(joint)
""",
    "semiring_decl": r"""
semiring Best : Idempotent = algebra MaxPlus on LogWeight
    assume plus_idem
""",
    "share_decl": r"""
share B.fit.prior with A.fit.prior
""",
    "signature_decl": r"""
signature Layout
    family Row : FinSet
""",
    "splice_decl": r"""
$gen()
""",
    "static_assert_decl": r"""
static assert keeps(rules)
""",
    "string_graph_decl": r"""
string_graph chain
    variable source : Letters
    variable observed : Letters [observed=(1)]
    factor edit(source, observed)
""",
    "syntax_decl": r"""
syntax Scope
    sorts
        Expr : object
    constructors
        Bind : (x : Expr).Expr -> Expr
""",
    "test_decl": r"""
test "unchecked runs" =
    expect unchecked(true) > 0
""",
    "theory_decl": r"""
theory Left
    sorts S
""",
    "typed_hole_decl": r"""
?helper(n : Int) : Int
""",
    "view_decl": r"""
view additive : Monoid -> Semiring
    unit => zero
    mul => plus
""",
}
"""One statement of each kind a file may hold."""


def _kinds(source: str) -> list[str]:
    """The statement kinds of a source's tree, in order of name."""
    tree = parse_tree(source)
    return sorted(
        kind for vid in tree.vertices if (kind := tree.kind(vid)) in _STATEMENT_KINDS
    )


def _without_places(value: JsonValue) -> JsonValue:
    """A dumped tree without the lines and columns of its nodes."""
    if isinstance(value, dict):
        return {
            key: _without_places(item)
            for key, item in value.items()
            if key not in ("line", "col")
        }
    if isinstance(value, list):
        return [_without_places(item) for item in value]
    return value


def _tree(source: str) -> JsonValue:
    """A source's statements, tests, and experiments, places aside."""
    return _without_places(json.loads(parse(source).model_dump_json()))


def _assert_statement_roundtrip(kind: str, source: str) -> None:
    """The source holds the kind, and printing it loses nothing."""
    assert kind in _kinds(source)
    _assert_roundtrip(source)
    assert _tree(module_to_source(parse(source))) == _tree(source)


@pytest.mark.parametrize("kind", _STATEMENT_KINDS)
def test_statement_kind_roundtrip(kind: str) -> None:
    if kind in _REFUSED_IN_A_FILE:
        source, refusal = _REFUSED_IN_A_FILE[kind]
        assert kind in _kinds(source)
        with pytest.raises(ParseError, match=refusal):
            parse(source)
        return
    assert kind in _SAMPLES, f"the grammar's statement {kind!r} has no sample"
    _assert_statement_roundtrip(kind, _SAMPLES[kind].lstrip("\n"))


@pytest.mark.parametrize("kind", sorted(_SAMPLES))
def test_statement_kind_roundtrip_in_a_module_body(kind: str) -> None:
    source = "module F(M : S)\n" + textwrap.indent(_SAMPLES[kind].lstrip("\n"), "    ")
    if kind in _REFUSED_IN_A_BODY:
        with pytest.raises(ParseError, match=_REFUSED_IN_A_BODY[kind]):
            parse(source)
        return
    _assert_statement_roundtrip(kind, source)


def _read_refusal(read: Callable[[str], Module | Program], source: str) -> str | None:
    """The reason a source is not read, ``None`` when every statement is.

    The samples name declarations no file here makes, so the module
    system may refuse what it has read; only a `ParseError` says that a
    statement was not read.
    """
    try:
        read(source)
    except ParseError as error:
        return str(error)
    except ModuleError, CompileError, QiecDiagnosticError:
        return None
    return None


_CONTEXTS = {
    "file": "",
    "functor": "signature S\n    family T : Type\n\nmodule F(M : S)\n",
    "module": "module N\n",
    "signature": "signature S\n",
}
"""What precedes a statement in each place a file may hold one."""


@pytest.mark.parametrize("context", sorted(_CONTEXTS))
@pytest.mark.parametrize("kind", _STATEMENT_KINDS)
def test_both_readers_agree_on_a_statement(kind: str, context: str) -> None:
    sample = (
        _REFUSED_IN_A_FILE[kind][0]
        if kind in _REFUSED_IN_A_FILE
        else _SAMPLES[kind].lstrip("\n")
    )
    opening = _CONTEXTS[context]
    source = opening + textwrap.indent(sample, "    " if opening else "")
    assert _read_refusal(parse, source) == _read_refusal(loads, source)


def test_an_exported_index_in_a_module_body_exports_its_constructors() -> None:
    body = "export index Dir = Fwd | Bwd\n"
    (module,) = parse("module N\n" + textwrap.indent(body, "    ")).statements
    assert isinstance(module, ModuleDecl)
    # Lines and columns differ between the two places, so the printed
    # statements are compared.
    assert module_to_source(Module(statements=module.body)) == module_to_source(
        parse(body)
    )


def test_a_doc_example_in_a_module_body_is_printed_once() -> None:
    source = """module N
    object A : FinSet 2
    #! Twice a number.
    #! example "three":
    #!     expect double(3) == 6
    define double(n : Int) : Int !{} =
        return n + n
"""
    (module,) = parse(source).statements
    assert isinstance(module, ModuleDecl)
    assert [test.subject for test in module.tests] == ["double"]
    assert module_to_source(parse(source)).count("expect double(3)") == 1
    _assert_roundtrip(source)


def test_an_exported_declaration_roundtrips_in_a_module_body() -> None:
    _assert_statement_roundtrip(
        "exported_decl", "module F(M : S)\n    export family T : Type = Int\n"
    )


def test_the_tests_of_a_module_body_keep_their_place_and_docs() -> None:
    source = """module F(M : S)
    define one() : Int !{} =
        return 1
    #! One is one.
    test "one" =
        let x = one()
        expect x == 1
    define two() : Int !{} =
        return 2
    property "reflexive" [cases=5] forall (n : Int in [1, 2]) =
        expect n == n
"""
    printed = module_to_source(parse(source))
    order = [
        printed.index(text)
        for text in (
            "define one",
            "#! One is one.",
            'test "one"',
            "define two",
            "property",
        )
    ]
    assert order == sorted(order)
    (module,) = parse(printed).statements
    assert isinstance(module, ModuleDecl)
    assert [(test.kind, test.name) for test in module.tests] == [
        ("test", "one"),
        ("property", "reflexive"),
    ]


def test_a_module_body_of_tests_alone_roundtrips() -> None:
    _assert_statement_roundtrip(
        "test_decl", 'module F(M : S)\n    test "t" =\n        expect M.x == 1\n'
    )
