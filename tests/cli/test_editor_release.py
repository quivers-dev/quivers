"""Regression gates for distributable QVR editor support."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
import re
import runpy
import tomllib

import pytest


ROOT = Path(__file__).resolve().parents[2]
VSCODE = ROOT / "editors" / "vscode-qvr"
ZED = ROOT / "editors" / "zed-extension-qvr"
COUNT_FAMILIES = (
    "ZeroInflatedNegativeBinomial",
    "ZeroInflatedBinomial",
    "ZeroInflatedBetaBinomial",
    "HurdleNegativeBinomial",
)
SHAPE_FAMILIES = (
    "SkewNormal",
    "ShiftedLogNormal",
    "Frechet",
    "GeneralizedExtremeValue",
)


def _repository() -> dict[str, object]:
    grammar = json.loads((VSCODE / "syntaxes/qvr.tmLanguage.json").read_text())
    return grammar["repository"]


def test_textmate_module_inclusion_scopes_keywords_and_module_names() -> None:
    blocks = _repository()["module-inclusion"]
    pattern = re.compile(blocks["match"])
    imported = pattern.match("import std.syntax.typed_lambda as Terms (Term)")
    assert imported is not None
    assert imported.groups() == (
        "import",
        "std.syntax.typed_lambda",
        "as",
        "Terms",
        None,
    )
    opened = pattern.match("open Terms hiding (Term)")
    assert opened is not None
    assert opened.groups() == ("open", "Terms", None, None, "hiding")
    assert pattern.match("define f(import : Bool) : Bool !{} =") is None
    assert pattern.match("    let open = value") is None
    for group in ("1", "3", "5"):
        assert blocks["captures"][group]["name"] == "keyword.control.import.qvr"
    for group in ("2", "4"):
        assert blocks["captures"][group]["name"] == "entity.name.namespace.qvr"


def test_textmate_deduction_guard_is_contextual() -> None:
    guard = _repository()["deduction-guard"]
    match = re.compile(guard["match"])
    result = match.match(
        "    rule different : item(X), item(Y) |- distinct(X,Y) when X != Y"
    )
    assert result is not None and result.groups() == ("when",)
    assert match.match("    rule name : X |- when #[learnable]") is None
    assert match.match("define when(value : Bool) : Bool !{} =") is None


def test_editors_highlight_local_arrow_composition() -> None:
    import tree_sitter

    from quivers.dsl.pygments_lexer import _load_parser

    source = b"""program composed : A -> C
    let forward = a >> b
    let reverse = b << a
    return forward
"""
    pattern = next(
        entry["match"]
        for entry in _repository()["keyword-operator"]["patterns"]
        if entry["name"] == "keyword.operator.qvr" and ">>" in entry["match"]
    )
    assert re.findall(pattern, source.decode()) == ["->", ">>", "<<"]

    parser, language, _ = _load_parser()
    tree = parser.parse(source)
    assert not tree.root_node.has_error
    highlights = (ZED / "languages/qvr/highlights.scm").read_text()
    query = tree_sitter.Query(language, highlights)
    captures = tree_sitter.QueryCursor(query).captures(tree.root_node)
    assert {(node.start_point.row, node.text) for node in captures["operator"]} >= {
        (1, b">>"),
        (2, b"<<"),
    }


def test_editors_highlight_local_tensor_and_postfix_calls() -> None:
    import tree_sitter

    from quivers.dsl.pygments_lexer import _load_parser

    source = b"""program arrows : A -> B
    let reversed = (f @ g).trace(A).dagger
    let paired = fan(f, g)
    return paired
"""
    repository = _repository()
    operators = [entry["match"] for entry in repository["keyword-operator"]["patterns"]]
    assert any(re.fullmatch(pattern, "@") for pattern in operators)
    builtins = repository["builtin-function"]["match"]
    assert re.findall(builtins, source.decode()) == ["trace", "dagger", "fan"]

    parser, language, _ = _load_parser()
    tree = parser.parse(source)
    assert not tree.root_node.has_error
    highlights = (ZED / "languages/qvr/highlights.scm").read_text()
    query = tree_sitter.Query(language, highlights)
    captures = tree_sitter.QueryCursor(query).captures(tree.root_node)
    assert b"@" in {node.text for node in captures["operator"]}
    assert b"trace" in {node.text for node in captures["function.method"]}
    assert b"dagger" in {node.text for node in captures["property"]}
    assert b"fan" in {node.text for node in captures["function.builtin"]}


def test_textmate_effect_law_keyword_is_contextual() -> None:
    declaration = re.compile(_repository()["effect-law-declaration"]["match"])
    law = declaration.match("effect_law read_after_write [instance=cell]")
    assert law is not None
    assert law.groups() == ("effect_law", "read_after_write")
    assert declaration.match("define effect_law(value : Bool)") is None


def test_textmate_site_estimator_tokens_are_contextual() -> None:
    repository = _repository()
    owner = re.compile(repository["site-estimator-owner"]["match"])
    row = re.compile(repository["site-estimator-row"]["match"])
    match = owner.match("effect_law for for")
    assert match is not None and match.groups() == ("effect_law", "for", "for")
    assert owner.match("effect_law for [primal=subject, jvp=push]") is None
    match = row.match('    estimator at at "coin" = score')
    assert match is not None and match.groups() == ("estimator", "at", "at")
    assert row.match("    let estimator = at") is None


def test_textmate_recognizes_index_maps_and_reindexed_interpretations() -> None:
    repository = _repository()
    header = repository["index-map-declaration"]
    map_match = re.match(header["begin"], "    export index map Sem : G.Term -> Ty")
    assert map_match is not None
    assert map_match.groups()[1:] == (
        "export",
        "index",
        "map",
        "Sem",
        ":",
        "G.Term",
        "->",
        "Ty",
    )
    assert header["beginCaptures"]["4"]["name"] == "keyword.declaration.qvr"
    assert header["beginCaptures"]["5"]["name"] == "entity.name.function.qvr"
    assert header["beginCaptures"]["7"]["name"] == "entity.name.type.qvr"
    assert re.match(header["begin"], "index map = Stop") is None
    sort = repository["index-sort-declaration"]
    old = re.match(sort["match"], "index map = Stop")
    assert old is not None and old.group(3) == "map"
    assert sort["captures"]["3"]["name"] == "entity.name.type.qvr"

    clause = repository["index-map-clause"]
    clause_match = re.match(
        clause["begin"], "    Fwd(result, argument) => Arr(argument, result)"
    )
    assert clause_match is not None and clause_match.group(1) == "Fwd"
    parameters = clause["patterns"][0]["patterns"][0]
    assert parameters["name"] == "variable.parameter.qvr"
    assert re.findall(parameters["match"], "result, argument") == [
        "result",
        "argument",
    ]

    interpretation = repository["interpretation-declaration"]
    start = re.match(
        interpretation["begin"],
        "export interpret meaning [reindex=L.Sem, mapped=semantic_type] : G -> Expr(semantic_type)",
    )
    assert start is not None and start.groups()[1:] == (
        "export",
        "interpret",
        "meaning",
    )
    options = repository["interpretation-options"]
    assert re.match(options["begin"], "[reindex=L.Sem, mapped=semantic_type]")
    assert re.match(options["begin"], "[mapped=semantic_type, reindex=L.Sem]")
    assert re.match(options["begin"], "[mapped]") is None
    reindex, mapped = options["patterns"][:2]
    option = re.match(reindex["match"], "reindex = L.Sem")
    assert option is not None and option.groups() == ("reindex", "=", "L.Sem")
    assert reindex["captures"]["3"]["name"] == "entity.name.function.qvr"
    option = re.match(mapped["match"], "mapped = semantic_type")
    assert option is not None and option.groups() == ("mapped", "=", "semantic_type")
    assert mapped["captures"]["3"]["name"] == "variable.parameter.qvr"
    variables = repository["identifier"]["patterns"][1]
    assert re.fullmatch(variables["match"], "semantic_type")
    assert variables["name"] == "variable.other.qvr"
    assignment = repository["interpretation-clause"]
    axiom = re.match(assignment["match"], "    axiom jo_word = jo_meaning")
    assert axiom is not None and axiom.group(2) == "jo_word"
    assert assignment["captures"]["2"]["name"] == "entity.name.label.qvr"

    named_entry = next(
        rule
        for rule in repository["pragma"]["patterns"]
        if "3" in rule.get("captures", {})
    )
    entry = re.match(named_entry["match"], "entry=jo_word, learnable")
    assert entry is not None and entry.group(3) == "jo_word"
    assert named_entry["captures"]["3"]["name"] == "entity.name.label.qvr"
    assert re.match(named_entry["match"], "learnable=yes") is None


def test_tree_sitter_highlights_reindexed_proof_syntax() -> None:
    import tree_sitter

    from quivers.dsl.pygments_lexer import _load_parser

    source = b"""\
index map = Stop
export index map Sem : G.Term -> Ty
    NP => E
    Fwd(result, argument) => Arr(argument, result)
lexicon Names for S
    "jo" : NP #[entry=jo_word, learnable]
interpret meaning [reindex=Sem, mapped=semantic_type] : G -> Expr(semantic_type)
    axiom jo_word = jo_meaning
    rule apply = apply_right
define identity(mapped : Int) : Int !{} =
    return mapped
"""
    parser, language, _ = _load_parser()
    tree = parser.parse(source)
    assert not tree.root_node.has_error
    highlights = (ROOT / "grammars/qvr/queries/highlights.scm").read_text()
    assert highlights == (ZED / "languages/qvr/highlights.scm").read_text()
    query = tree_sitter.Query(language, highlights)
    captures = tree_sitter.QueryCursor(query).captures(tree.root_node)
    roles = {
        (node.start_point.row, node.text, role)
        for role, nodes in captures.items()
        for node in nodes
    }
    assert (0, b"map", "keyword") not in roles
    assert (9, b"mapped", "attribute") not in roles
    assert (10, b"mapped", "attribute") not in roles
    interpretation = source.splitlines()[6]
    assert {
        (node.start_point.column, role)
        for role, nodes in captures.items()
        for node in nodes
        if node.start_point.row == 6 and node.text == b"semantic_type"
    } == {
        (interpretation.index(b"semantic_type"), "variable.parameter"),
        (interpretation.rindex(b"semantic_type"), "variable"),
    }
    assert {
        (0, b"map", "type"),
        (1, b"map", "keyword"),
        (1, b"Sem", "function"),
        (1, b"G.Term", "type"),
        (1, b"Ty", "type"),
        (2, b"NP", "constructor"),
        (2, b"E", "constructor"),
        (3, b"Fwd", "constructor"),
        (3, b"Arr", "constructor"),
        (3, b"argument", "variable.parameter"),
        (3, b"result", "variable.parameter"),
        (3, b"argument", "variable"),
        (3, b"result", "variable"),
        (5, b"entry", "attribute"),
        (5, b"jo_word", "label"),
        (6, b"reindex", "attribute"),
        (6, b"Sem", "function"),
        (6, b"mapped", "attribute"),
        (7, b"jo_word", "constructor"),
        (7, b"jo_meaning", "function.call"),
        (8, b"apply", "constructor"),
        (8, b"apply_right", "function.call"),
    } <= roles


def test_textmate_recognizes_the_complete_qiec_vocabulary() -> None:
    repository = _repository()
    source = (
        "index Nat = Z | S(Nat)\n"
        "family Vec[A : Type](n : Nat) : Type\n"
        "effect State[S : Type]\n"
        "instance cell : State[Int]\n"
        "handler run for State[Int] : Int -> Int [coverage=total, implementation=foreign]\n"
        "define read() : Int !{cell} = handle cell with run in\n"
        "    let x <- perform cell.get()\n"
        "    return x\n"
    )
    declaration = re.compile(repository["keyword-declaration"]["match"])
    control = re.compile(repository["keyword-control"]["match"])
    modifier = re.compile(repository["keyword-qiec-modifier"]["match"])
    assert {
        "index",
        "family",
        "effect",
        "instance",
        "handler",
        "define",
    } <= set(declaration.findall(source))
    assert {"handle", "with", "let", "perform", "return"} <= set(
        control.findall(source)
    )
    assert {"Type", "coverage", "total"} <= set(modifier.findall(source))


def test_textmate_recognizes_every_distribution_family() -> None:
    from quivers.dsl.family_schemas import DISTRIBUTION_FAMILIES

    pattern = re.compile(_repository()["distribution-family"]["match"])
    assert all(pattern.fullmatch(name) for name in DISTRIBUTION_FAMILIES)


def test_textmate_recognizes_every_checked_pure_builtin() -> None:
    from quivers.dsl.pure_builtins import PURE_BUILTINS

    pattern = re.compile(_repository()["builtin-function"]["match"])
    assert all(pattern.fullmatch(name) for name in PURE_BUILTINS)


@pytest.mark.parametrize(
    "name",
    [
        "observation_weight",
        "scale_weight",
        "log_probability",
        "log1mexp",
        "log_ndtr",
        "positive_parameter",
    ],
)
def test_checked_builtins_are_repl_completion_candidates(name: str) -> None:
    from quivers.cli.repl_complete import all_completions
    from quivers.cli.repl_session import ReplSession

    assert any(
        item.text == name and item.kind == "function"
        for item in all_completions(ReplSession(), name[:5])
    )


@pytest.mark.parametrize(
    "name",
    (
        *COUNT_FAMILIES,
        *SHAPE_FAMILIES,
        "DiscreteWeibull",
        "COMPoisson",
        "Wiener",
        "Multinomial",
        "DirichletMultinomial",
        "AdditiveLogRatioNormal",
        "ZeroInflatedAsymmetricLaplace",
    ),
)
def test_response_families_are_repl_and_lsp_completion_candidates(name: str) -> None:
    from lsprotocol import types as lsp

    from quivers.cli.repl_complete import all_completions
    from quivers.cli.repl_session import ReplSession
    from quivers.lsp.server import build_server
    from tests.transpile.fixtures._generate_families import fixture_sources

    prefix = name[:10]
    assert any(
        item.text == name and item.kind == "type"
        for item in all_completions(ReplSession(), prefix)
    )
    source = fixture_sources()[name]
    fixture = ROOT / f"tests/transpile/fixtures/families/{name.lower()}.qvr"
    assert fixture.read_text() == source
    server = build_server()
    server.text_document_publish_diagnostics = lambda params: None
    uri = f"file:///tmp/{name}.qvr"
    server.protocol.fm.features[lsp.TEXT_DOCUMENT_DID_OPEN](
        lsp.DidOpenTextDocumentParams(
            text_document=lsp.TextDocumentItem(
                uri=uri, language_id="qvr", version=1, text=source
            )
        )
    )
    lines = source.splitlines()
    row = next(index for index, line in enumerate(lines) if f"<- {name}(" in line)
    line = lines[row]
    completion = server.protocol.fm.features[lsp.TEXT_DOCUMENT_COMPLETION](
        lsp.CompletionParams(
            text_document=lsp.TextDocumentIdentifier(uri=uri),
            position=lsp.Position(line=row, character=line.index(name) + len(prefix)),
        )
    )
    assert any(
        item.label == name and item.kind == lsp.CompletionItemKind.Class
        for item in completion.items
    )


def test_zed_uses_an_immutable_grammar_revision() -> None:
    manifest = tomllib.loads((ZED / "extension.toml").read_text())
    revision = manifest["grammars"]["qvr"]["rev"]
    assert re.fullmatch(r"[0-9a-f]{40}", revision)


def test_vscode_archive_matches_release_sources() -> None:
    from tools.check_editor_release import main

    assert main() == 0


def test_vscode_forwards_live_target_configuration_to_the_lsp() -> None:
    source = (VSCODE / "src" / "extension.ts").read_text()
    compiled = (VSCODE / "out" / "extension.js").read_text()
    assert 'configurationSection: "qvr"' in source
    assert 'configurationSection: "qvr"' in compiled


def test_textual_input_registers_the_wheel_qvr_grammar() -> None:
    from textual.widgets import TextArea

    from quivers.cli.repl_tui import _enable_qvr_highlighting

    area = TextArea()
    assert _enable_qvr_highlighting(area)
    assert area.language == "qvr"


# ---------------------------------------------------------------------------
# One token corpus, classified alike by every highlighter.
# ---------------------------------------------------------------------------


_CORPUS = (
    "effect Echo\n"
    "    ping : Int -> Int\n\n"
    "define twice(x : Int) : Int !{} =\n"
    "    let y <- twice(x)\n"
    "    return y\n\n"
    "define mapped(xs : Real[Fin 2]) : Real[Fin 2] !{} =\n"
    "    let doubled = map(xs, x -> x * 2.0)\n"
    "    let checked <- traverse(doubled, x -> twice(x))\n"
    "    return checked\n\n"
    "handler doubling for Echo : Int -> Int [coverage=total, implementation=authored]\n"
    "    ping(n : Int) resumes 1 =>\n"
    "        resume(n)\n"
    "\n"
    "object Row : FinSet 8\n"
    "program regression : Row -> Row [effects=[Sample, Score]]\n"
    "    let location <- sample Normal(loc=0.0, scale=2.0)\n"
    "    observe y : Row <- Normal(loc=location, scale=1.0)\n"
    "    return y\n"
    "\n"
    "define checked(w : Real) : Real !{} =\n"
    "    return observation_weight(w)\n"
    "define scaled(w : Real, ell : Real) : Real !{} =\n"
    "    return weight_value(scale_weight(w, weight(ell)))\n"
    "\n"
    "object CountRow : FinSet 2\n"
    "program counts : CountRow -> CountRow\n"
    "    observe a : CountRow <- ZeroInflatedNegativeBinomial(zero_prob=0.2, total_count=2.0, probs=0.5)\n"
    "    observe b : CountRow <- ZeroInflatedBinomial(zero_prob=0.2, total_count=4.0, probs=0.5)\n"
    "    observe c : CountRow <- ZeroInflatedBetaBinomial(zero_prob=0.2, total_count=4.0, concentration1=2.0, concentration0=2.0)\n"
    "    observe d : CountRow <- HurdleNegativeBinomial(zero_prob=0.2, total_count=2.0, probs=0.5)\n"
    "    observe e : CountRow <- SkewNormal(loc=0.2, scale=1.1, skewness=0.7)\n"
    "    observe f : CountRow <- ShiftedLogNormal(loc=0.2, scale=0.5, shift=0.1)\n"
    "    observe g : CountRow <- Frechet(scale=1.3, concentration=3.0)\n"
    "    observe h : CountRow <- GeneralizedExtremeValue(loc=0.2, scale=1.1, concentration=0.1)\n"
    "    observe i : CountRow <- DiscreteWeibull(probs=0.4, concentration=1.3)\n"
    "    observe j : CountRow <- ZeroInflatedAsymmetricLaplace(zero_prob=0.2, loc=0.1, scale=0.7, quantile=0.35)\n"
    "    return a\n"
)

#: Each token of interest by position, with the class every highlighter
#: must give it: (line, text) -> class.
_EXPECTED: dict[tuple[int, str], str] = {
    (0, "effect"): "keyword",
    (3, "define"): "keyword",
    (1, "ping"): "function",
    (3, "twice"): "function",
    (4, "twice"): "function",
    (8, "map"): "function",
    (9, "traverse"): "function",
    (12, "handler"): "keyword",
    (12, "[coverage"): "keyword",
    (12, "total"): "keyword",
    (12, "implementation"): "keyword",
    (13, "ping"): "function",
    (13, "resumes"): "keyword",
    (13, "1"): "number",
    (14, "resume"): "keyword",
    (1, "Int"): "type",
    (16, "object"): "keyword",
    (17, "program"): "keyword",
    (18, "sample"): "keyword",
    (18, "Normal"): "type",
    (19, "observe"): "keyword",
    (19, "Normal"): "type",
    (20, "return"): "keyword",
    (23, "observation_weight"): "function",
    (25, "scale_weight"): "function",
    (29, "ZeroInflatedNegativeBinomial"): "type",
    (30, "ZeroInflatedBinomial"): "type",
    (31, "ZeroInflatedBetaBinomial"): "type",
    (32, "HurdleNegativeBinomial"): "type",
    (33, "SkewNormal"): "type",
    (34, "ShiftedLogNormal"): "type",
    (35, "Frechet"): "type",
    (36, "GeneralizedExtremeValue"): "type",
    (37, "DiscreteWeibull"): "type",
    (38, "ZeroInflatedAsymmetricLaplace"): "type",
}

#: The tree-sitter capture names and Pygments token families that stand
#: for each class.
_TREE_SITTER_CLASSES = {
    "keyword": {"keyword"},
    "function": {
        "function",
        "function.builtin",
        "function.call",
        "function.method",
    },
    "number": {"constant.builtin", "number"},
    "type": {"type", "type.builtin"},
}


def _repl_classes() -> dict[tuple[int, str], str]:
    from quivers.cli.repl_highlight import tokenize

    return {
        (span.line, span.text): span.token
        for span in tokenize(_CORPUS)
        if (span.line, span.text) in _EXPECTED
    }


def _pygments_classes() -> dict[tuple[int, str], str]:
    from pygments.token import Keyword, Name, Number

    from quivers.dsl.pygments_lexer import QvrLexer

    families = (
        (Keyword, "keyword"),
        (Number, "number"),
        (Name.Class, "type"),
        (Name.Builtin, "function"),
        (Name.Function, "function"),
    )
    out: dict[tuple[int, str], str] = {}
    for index, token, text in QvrLexer().get_tokens_unprocessed(_CORPUS):
        line = _CORPUS.count("\n", 0, index)
        if (line, text) not in _EXPECTED:
            continue
        for family, name in families:
            if token in family:
                out[(line, text)] = name
                break
    return out


def _docs_hook_namespace() -> dict[str, object]:
    """Load the MkDocs lexer while containing its deliberate monkey-patch."""
    import pygments.lexers

    targets = [pygments.lexers]
    try:
        import markdown.extensions.codehilite as codehilite

        targets.append(codehilite)
    except ImportError:
        pass
    try:
        import pymdownx.highlight as highlight

        targets.append(highlight)
    except ImportError:
        pass
    originals = {
        (module, "get_lexer_by_name"): getattr(module, "get_lexer_by_name", None)
        for module in targets
    }
    try:
        return runpy.run_path(str(ROOT / "docs/hooks/register_qvr_lexer.py"))
    finally:
        for (module, name), value in originals.items():
            if value is None:
                if hasattr(module, name):
                    delattr(module, name)
            else:
                setattr(module, name, value)


def _docs_classes() -> dict[tuple[int, str], str]:
    from pygments.token import Keyword, Name, Number

    lexer = _docs_hook_namespace()["QvrLexer"]()
    families = (
        (Keyword, "keyword"),
        (Number, "number"),
        (Name.Class, "type"),
        (Name.Builtin, "function"),
        (Name.Function, "function"),
    )
    out: dict[tuple[int, str], str] = {}
    for index, token, text in lexer.get_tokens_unprocessed(_CORPUS):
        line = _CORPUS.count("\n", 0, index)
        if (line, text) not in _EXPECTED:
            continue
        for family, name in families:
            if token in family:
                out[(line, text)] = name
                break
    return out


def _tree_sitter_classes() -> dict[tuple[int, str], str]:
    import tree_sitter

    from quivers.dsl.pygments_lexer import _load_parser

    parser, language, _ = _load_parser()
    source = _CORPUS.encode()
    tree = parser.parse(source)
    query = tree_sitter.Query(
        language, (ROOT / "grammars/qvr/queries/highlights.scm").read_text()
    )
    captures = tree_sitter.QueryCursor(query).captures(tree.root_node)
    out: dict[tuple[int, str], str] = {}
    for capture, nodes in captures.items():
        for node in nodes:
            key = (
                node.start_point.row,
                source[node.start_byte : node.end_byte].decode(),
            )
            if key not in _EXPECTED:
                continue
            for name, names in _TREE_SITTER_CLASSES.items():
                if capture in names:
                    out[key] = name
    return out


def _textmate_classes() -> dict[tuple[int, str], str]:
    repository = _repository()
    rules = {
        "keyword": ("keyword-control", "keyword-declaration", "keyword-qiec-modifier"),
        "function": ("builtin-function",),
        "type": ("builtin-type", "distribution-family"),
    }
    out: dict[tuple[int, str], str] = {}
    source_lines = _CORPUS.splitlines()
    operation = re.compile(repository["model-bind-operation"]["match"])
    for line, text in _EXPECTED:
        if any(
            match.group(2) == text for match in operation.finditer(source_lines[line])
        ):
            out[(line, text)] = "keyword"
            continue
        word = text.lstrip("[")
        for name, rule_names in rules.items():
            if any(
                re.fullmatch(repository[rule]["match"].replace("\\b", ""), f"({word})")
                or re.search(repository[rule]["match"], word)
                for rule in rule_names
            ):
                out[(line, text)] = name
                break
    return out


def test_highlighters_classify_the_corpus_alike() -> None:
    """The REPL tokenizer, the Pygments lexer, and the tree-sitter query
    give every token of the corpus the same class, and the TextMate
    grammar agrees on every keyword and builtin it names."""
    assert _repl_classes() == _EXPECTED
    assert _pygments_classes() == _EXPECTED
    assert _docs_classes() == _EXPECTED
    assert _tree_sitter_classes() == _EXPECTED
    textmate = _textmate_classes()
    for key, expected in _EXPECTED.items():
        if key in textmate:
            assert textmate[key] == expected, key
    assert {key for key, value in _EXPECTED.items() if value == "keyword"} <= set(
        textmate
    )
    assert {(23, "observation_weight"), (25, "scale_weight")} <= set(textmate)
    assert {(29 + index, name) for index, name in enumerate(COUNT_FAMILIES)} <= set(
        textmate
    )
    assert {(33 + index, name) for index, name in enumerate(SHAPE_FAMILIES)} <= set(
        textmate
    )


def test_docs_highlighter_uses_the_authoritative_lexer() -> None:
    """MkDocs must not carry a second, drift-prone QVR vocabulary."""
    from quivers.dsl.pygments_lexer import QvrLexer

    assert _docs_hook_namespace()["QvrLexer"] is QvrLexer


def test_docs_highlighter_check_tolerates_missing_docs_extras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The dev test environment need not install the documentation toolchain."""
    from quivers.dsl.pygments_lexer import QvrLexer

    real_import = builtins.__import__

    def _without_docs_extras(name, *args, **kwargs):
        if name.startswith(("markdown", "pymdownx")):
            raise ModuleNotFoundError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _without_docs_extras)
    assert _docs_hook_namespace()["QvrLexer"] is QvrLexer


def test_zed_manifest_has_a_compiled_language_server_adapter() -> None:
    manifest = tomllib.loads((ZED / "extension.toml").read_text())
    assert set(manifest["grammars"]["qvr"]) == {"repository", "rev", "path"}
    assert "binary" not in manifest["language_servers"]["qvr-lsp"]
    cargo = tomllib.loads((ZED / "Cargo.toml").read_text())
    assert cargo["package"]["version"] == manifest["version"]
    assert cargo["lib"]["crate-type"] == ["cdylib"]


def test_grammar_pin_check_rejects_a_stale_parser(monkeypatch, capsys) -> None:
    from types import SimpleNamespace
    from tools import check_editor_release as checker

    def git_show(args, **kwargs):
        relative = args[-1].split(":", 1)[1]
        data = (ROOT / relative).read_bytes()
        if relative.endswith("parser.c"):
            data += b"stale"
        return SimpleNamespace(returncode=0, stdout=data)

    monkeypatch.setattr(checker.subprocess, "run", git_show)
    assert checker.check_grammar_pin() == 1
    assert "parser.c" in capsys.readouterr().err


def _operator_scopes(source: str) -> list[tuple[str, str]]:
    """Scope the text of one line as the TextMate scanner does.

    The leftmost match wins, and the earlier pattern wins a tie, so a
    spelling keeps its scope only if its pattern comes before the shorter
    ones it starts with.

    Parameters
    ----------
    source : str
        A line of source.

    Returns
    -------
    list[tuple[str, str]]
        Each match of an operator, number or punctuation pattern whose text
        holds a ``-``, with its scope.
    """
    grammar = json.loads((VSCODE / "syntaxes/qvr.tmLanguage.json").read_text())
    kept = ("keyword-operator", "numeric-literal", "punctuation")
    order = [entry["include"][1:] for entry in grammar["patterns"]]
    patterns = [
        (re.compile(pattern["match"]), pattern["name"])
        for name in order
        if name in kept
        for pattern in grammar["repository"][name]["patterns"]
    ]
    found: list[tuple[str, str]] = []
    position = 0
    while matches := [
        (match.start(), rank, match, scope)
        for rank, (pattern, scope) in enumerate(patterns)
        if (match := pattern.search(source, position)) is not None
    ]:
        _start, _rank, match, scope = min(matches, key=lambda item: item[:2])
        if "-" in match.group():
            found.append((match.group(), scope))
        position = match.end()
    return found


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("total(I - J)", [("-", "keyword.operator.arithmetic.qvr")]),
        ("total(I - 1)", [("-", "keyword.operator.arithmetic.qvr")]),
        ("f : A -> B", [("->", "keyword.operator.qvr")]),
        ("a --> b", [("--", "keyword.operator.edge.qvr")]),
        ("a -- b", [("--", "keyword.operator.edge.qvr")]),
        ("total(-1)", [("-1", "constant.numeric.integer.qvr")]),
        ("x = -1.5", [("-1.5", "constant.numeric.float.qvr")]),
        ("n(I) |- t(I)", [("|-", "keyword.operator.sequent.qvr")]),
        ("x |-> y", [("|->", "keyword.operator.body-arrow.qvr")]),
    ],
)
def test_textmate_scopes_a_minus_apart_from_arrows_and_signs(
    source: str, expected: list[tuple[str, str]]
) -> None:
    """A lone minus is arithmetic, and no longer spelling loses its scope.

    Parameters
    ----------
    source
        A line of source.
    expected
        The matches of the line that hold a ``-``, with their scopes.
    """
    assert _operator_scopes(source) == expected
