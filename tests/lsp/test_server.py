"""LSP server tests.

Exercise the QVR language server in-process: build the
:class:`LanguageServer`, call the underlying handler functions
directly with crafted ``lsprotocol`` parameters, and assert on the
structured responses. This avoids the round-trip latency of a real
stdio subprocess and the asyncio-loop teardown issues that come with
multiple pygls clients in one pytest run.

Most LSP feature handlers live as nested functions inside
:func:`quivers.lsp.server.build_server`; we recover them through the
server's command/feature registry.
"""

from __future__ import annotations

from itertools import batched
from pathlib import Path

from lsprotocol import types as lsp

from quivers.cli.repl_highlight import SEMANTIC_TOKEN_TYPES, tokenize
from quivers.lsp import build_server
from quivers.lsp.document import DocumentState
from quivers.lsp.server import (
    _env_kinds_for,
    _format_document,
    _lsp_eof_position,
    _render_hover,
    _slice_source,
    _to_lsp_diag,
)


SAMPLE = """\
#! A small demo module.
object Alpha : FinSet 3
object Beta : FinSet 4
morphism f : Alpha -> Beta [role=parameter]
"""


def _doc(source: str = SAMPLE) -> DocumentState:
    doc = DocumentState(uri="file:///tmp/sample.qvr")
    doc.update(source=source, version=1)
    return doc


def test_document_update_populates_module_and_env() -> None:
    doc = _doc()
    names: set[str] = set()
    for s in doc.module.statements:
        names.update(getattr(s, "names", ()))
    assert {"Alpha", "Beta", "f"} <= names
    assert "Alpha" in doc.env
    assert "f" in doc.env


def test_document_update_records_parse_error() -> None:
    doc = _doc(source="@@@@ bogus")
    assert doc.diagnostics
    assert doc.diagnostics[0].severity == "error"


def test_env_kinds_for_classifies_bindings() -> None:
    doc = _doc()
    kinds = _env_kinds_for(doc)
    assert kinds["Alpha"] == "type"
    assert kinds["Beta"] == "type"
    assert kinds["f"] == "function"


def test_env_kinds_empty_when_compiler_absent() -> None:
    doc = DocumentState(uri="file:///tmp/blank.qvr")
    assert _env_kinds_for(doc) == {}


def test_render_hover_stacks_qvr_and_ast() -> None:
    doc = _doc()
    decl = doc.find_decl("f")
    assert decl is not None
    hover = _render_hover(doc, "f")
    assert hover is not None
    # QVR section: bold header, fenced qvr block, verbatim source.
    assert "**QVR source**" in hover
    assert "```qvr" in hover
    assert "morphism f : Alpha -> Beta" in hover
    # Divider between the two panes.
    assert "\n---\n" in hover or hover.split("**AST")[0].rstrip().endswith("---")
    # AST section: bold header, collapsed fenced python block.
    assert "**AST (didactic)**" in hover
    assert "<details>" in hover
    assert "```python" in hover
    assert "MorphismDecl" in hover


def test_render_hover_unknown_name_returns_none() -> None:
    doc = _doc()
    assert _render_hover(doc, "nope") is None


def test_slice_source_returns_original_lines() -> None:
    doc = _doc()
    decl = doc.find_decl("Alpha")
    assert decl is not None
    sliced = _slice_source(doc, decl)
    assert sliced is not None
    assert "object Alpha : FinSet 3" in sliced


def test_to_lsp_diag_maps_severity_and_range() -> None:
    from quivers.cli.repl_session import Diagnostic

    diag = Diagnostic(message="oops", severity="error", line=4, col=2, code="compile")
    out = _to_lsp_diag(diag, _doc())
    assert out.range.start.line == 3  # 1-indexed -> 0-indexed
    assert out.range.start.character == 2
    assert out.severity == lsp.DiagnosticSeverity.Error
    assert out.source == "qvr-lsp"


def test_to_lsp_diag_warning_severity() -> None:
    from quivers.cli.repl_session import Diagnostic

    out = _to_lsp_diag(
        Diagnostic(message="m", severity="warning", line=1, col=0),
        _doc(),
    )
    assert out.severity == lsp.DiagnosticSeverity.Warning


def test_formatting_refuses_qiec_lowering_errors() -> None:
    doc = _doc(source=("effect E\n    op : Unit\n    op : Unit\n"))
    assert [diagnostic.code for diagnostic in doc.diagnostics] == ["qiec-handler"]
    assert _format_document(doc) is None


def test_formatting_range_ends_at_valid_trailing_newline_position() -> None:
    doc = _doc(source="index Nat=Z\n")
    edits = _format_document(doc)
    assert edits is not None and len(edits) == 1
    assert edits[0].range.end == lsp.Position(line=1, character=0)
    assert edits[0].new_text == "index Nat = Z\n"
    assert _lsp_eof_position("#! café 😀") == (0, 10)


def test_build_server_advertises_features() -> None:
    server = build_server()
    methods = set(server.protocol.fm.features.keys())
    expected = {
        "textDocument/didOpen",
        "textDocument/didChange",
        "textDocument/didSave",
        "textDocument/didClose",
        "textDocument/hover",
        "textDocument/definition",
        "textDocument/references",
        "textDocument/documentSymbol",
        "textDocument/completion",
        "textDocument/formatting",
        "textDocument/semanticTokens/full",
    }
    assert expected <= methods
    completion_options = server.protocol.fm.feature_options["textDocument/completion"]
    assert "." in completion_options.trigger_characters


def test_recording_option_candidates_have_property_kind() -> None:
    from quivers.lsp.server import _completion_kind

    assert _completion_kind("option") == lsp.CompletionItemKind.Property


def test_document_find_decl() -> None:
    doc = _doc()
    decl = doc.find_decl("f")
    assert decl is not None
    assert getattr(decl, "names", None) == ("f",)
    assert doc.find_decl("missing") is None


def test_document_name_at_position() -> None:
    doc = _doc()
    # Source layout (0-indexed lines):
    #   0: '#! A small demo module.'
    #   1: 'object Alpha : FinSet 3'
    #   2: 'object Beta : FinSet 4'
    #   3: 'morphism f : Alpha -> Beta [role=parameter]'
    assert doc.name_at_position(1, 9) == "Alpha"
    assert doc.name_at_position(3, 9) == "f"
    assert doc.name_at_position(3, 14) == "Alpha"


def test_document_name_at_position_out_of_range() -> None:
    doc = _doc()
    assert doc.name_at_position(999, 0) is None


def test_pretty_ast_indents_one_field_per_line() -> None:
    from quivers.lsp.server import _pretty_ast

    doc = _doc()
    decl = doc.find_decl("f")
    assert decl is not None
    out = _pretty_ast(decl)
    # Multi-line shape (vs. single-line repr).
    assert "\n" in out
    # Every leading field starts on its own indented line; the
    # names tuple expands across lines.
    assert "    names=(" in out
    assert "        'f'," in out
    assert "    domain=" in out
    assert "    codomain=" in out
    # Empty `docs=()` and the AST discriminator field are stripped to
    # cut noise. (MorphismDecl has its own `morphism_kind` field,
    # which is legitimate -- we only strip the synthetic `kind=`
    # tagged-union discriminator.)
    assert "docs=" not in out
    assert "kind='morphism_decl'" not in out


def test_pretty_ast_handles_nested_tuple() -> None:
    from quivers.lsp.server import _pretty_ast

    src = (
        "object A : Real 2\n"
        "object B : Real 3\n"
        "morphism k : A * B -> B [role=kernel] ~ Normal()\n"
    )
    doc = DocumentState(uri="file:///nested.qvr")
    doc.update(source=src, version=1)
    decl = doc.find_decl("k")
    out = _pretty_ast(decl)
    # Components tuple expands across lines.
    assert "components=(" in out
    assert "TypeName(" in out


# ---------------------------------------------------------------------------
# Calls, handler clauses, rename, and retargeting
# ---------------------------------------------------------------------------


CALLS = """\
object Obs : FinSet 4

effect Echo
    ping : Int -> Int

instance echo : Echo
instance random : Random
instance score : Score

define twice(x : Int) : Int !{} =
    return x + x

handler doubling for Echo : Int -> Int [coverage=total, implementation=authored]
    ping(n : Int) resumes 1 =>
        let d <- twice(n)
        resume(d)
    return v =>
        return v

define identity[A : Type](value : A) : A !{} =
    return value

define noisy(x : Real) : Real !{random, score} =
    let y <- perform random.sample[Real](site("noise"), Normal(loc=x, scale=0.1))
    perform score.add(weight(-0.25 * y * y))
    return y

define count(n : Int) : Int !{} =
    if n == 0 then
        return 0
    else
        let rest <- count(n - 1)
        let v <- identity[Int](rest)
        return v + 1

object Values : Real 1

program prog : Obs -> Values
    let a <- sample Normal(loc=0.0, scale=1.0)
    let c <- noisy(a)
    observe y : Obs <- Normal(loc=c, scale=0.5)
    return c
export prog
"""


def _find(source: str, text: str, occurrence: int = 0) -> tuple[int, int]:
    """The 0-based line and column of one occurrence of ``text``.

    Parameters
    ----------
    source : str
        The document text.
    text : str
        The text to find.
    occurrence : int
        Which occurrence, counting from zero.

    Returns
    -------
    tuple[int, int]
        The position.
    """
    seen = 0
    for line, content in enumerate(source.splitlines()):
        start = 0
        while (col := content.find(text, start)) >= 0:
            if seen == occurrence:
                return line, col
            seen += 1
            start = col + 1
    raise AssertionError(f"{text!r} occurrence {occurrence} not in source")


def test_hover_at_a_call_renders_the_instantiated_signature_and_row() -> None:
    doc = _doc(source=CALLS)
    assert doc.diagnostics == []
    line, col = _find(CALLS, "identity[Int](rest)")
    hover = _render_hover(doc, "identity", line=line, col=col + 2)
    assert hover is not None
    assert "**Call**" in hover
    assert "identity[Int](value : Int) : Int !{}" in hover
    assert "**Inferred row**" in hover and "!{}" in hover
    line, col = _find(CALLS, "noisy(a)")
    hover = _render_hover(doc, "noisy", line=line, col=col + 1)
    assert hover is not None
    assert "noisy(x : Real) : Real !{random, score}" in hover
    assert "!{random : Random, score : Score}" in hover
    line, col = _find(CALLS, "count(n - 1)")
    hover = _render_hover(doc, "count", line=line, col=col + 1)
    assert hover is not None and "count(n : Int) : Int !{}" in hover


def test_hover_at_a_request_renders_the_instance_and_interface_operation() -> None:
    doc = _doc(source=CALLS)
    line, col = _find(CALLS, "random.sample")
    hover = _render_hover(doc, "sample", line=line, col=col + 8)
    assert hover is not None
    assert hover.startswith("**Operation**")
    assert "random.sample[a : Type] : Site[a], Sampleable[a] -> a" in hover
    line, col = _find(CALLS, "score.add")
    hover = _render_hover(doc, "add", line=line, col=col + 7)
    assert hover is not None and "score.add : LogWeight -> Unit" in hover


def test_document_symbols_nest_calls_locals_and_handler_clauses() -> None:
    from quivers.lsp.server import _statement_symbols

    doc = _doc(source=CALLS)
    symbols = {
        symbol.name: symbol for symbol in _statement_symbols(doc, doc.module.statements)
    }
    handler = symbols["doubling"]
    assert [child.name for child in handler.children or []] == ["ping", "return"]
    ping = (handler.children or [])[0]
    assert [(child.name, child.detail) for child in ping.children or []] == [
        ("n", "parameter"),
        ("d", "local"),
        ("twice", "call"),
    ]
    count = symbols["count"]
    details = [(child.name, child.detail) for child in count.children or []]
    assert ("count", "recursive call") in details
    assert ("identity", "call") in details
    assert ("rest", "local") in details
    program = symbols["prog"]
    assert [(child.name, child.detail) for child in program.children or []] == [
        ("a", "sample"),
        ("c", "call noisy"),
        ("y", "observe"),
    ]


def test_inline_deduction_guard_is_a_semantic_keyword(tmp_path: Path) -> None:
    source = """deduction signature Core
    atoms item, distinct
    rule different : item(X), item(Y) |- distinct(X, Y) when X != Y
define when(value : Bool) : Bool !{} =
    return value
"""
    uri = (tmp_path / "guard.qvr").as_uri()
    server = build_server()
    diagnostics = []
    server.text_document_publish_diagnostics = diagnostics.append  # type: ignore[method-assign]
    features = server.protocol.fm.features
    features[lsp.TEXT_DOCUMENT_DID_OPEN](
        lsp.DidOpenTextDocumentParams(
            text_document=lsp.TextDocumentItem(
                uri=uri, language_id="qvr", version=1, text=source
            )
        )
    )
    assert diagnostics[-1].diagnostics == []
    tokens = features[lsp.TEXT_DOCUMENT_SEMANTIC_TOKENS_FULL](
        lsp.SemanticTokensParams(text_document=lsp.TextDocumentIdentifier(uri=uri))
    )
    line, col = 0, 0
    kinds = []
    for by_line, by_col, width, kind, _ in batched(tokens.data, 5, strict=True):
        line += by_line
        col = by_col if by_line else col + by_col
        if source.splitlines()[line][col : col + width] == "when":
            kinds.append(SEMANTIC_TOKEN_TYPES[kind])
    assert kinds == ["keyword", "function"]


def test_quoted_symbol_has_highlight_hover_and_definition(tmp_path: Path) -> None:
    source = """object Sigma : {a, "𝄞", "tʃ"}
object V : Sigma

export define value() : Real !{} =
    let t : Real[Sigma] = [1.0, 2.0, 4.0]
    return t[V."tʃ"]
"""
    uri = (tmp_path / "symbols.qvr").as_uri()
    server = build_server()
    diagnostics = []
    server.text_document_publish_diagnostics = diagnostics.append  # type: ignore[method-assign]
    features = server.protocol.fm.features
    features[lsp.TEXT_DOCUMENT_DID_OPEN](
        lsp.DidOpenTextDocumentParams(
            text_document=lsp.TextDocumentItem(
                uri=uri, language_id="qvr", version=1, text=source
            )
        )
    )
    assert diagnostics[-1].diagnostics == []

    document = lsp.TextDocumentIdentifier(uri=uri)
    line, col = _find(source, 'V."tʃ"')
    position = lsp.Position(line=line, character=col + 3)
    hover = features[lsp.TEXT_DOCUMENT_HOVER](
        lsp.HoverParams(text_document=document, position=position)
    )
    assert hover is not None
    assert 'Sigma."tʃ" : Sigma' in hover.contents.value
    assert "written through `V`" in hover.contents.value

    (location,) = features[lsp.TEXT_DOCUMENT_DEFINITION](
        lsp.DefinitionParams(text_document=document, position=position)
    )
    assert location.uri == uri
    decl_line, decl_col = _find(source, '"tʃ"')
    # the preceding musical symbol occupies two utf-16 code units
    assert location.range.start == lsp.Position(line=decl_line, character=decl_col + 1)
    assert location.range.end == lsp.Position(
        line=decl_line, character=decl_col + 1 + len('"tʃ"')
    )

    tokens = features[lsp.TEXT_DOCUMENT_SEMANTIC_TOKENS_FULL](
        lsp.SemanticTokensParams(text_document=document)
    )
    token_line = token_col = 0
    for by_line, by_col, width, kind, _ in batched(tokens.data, 5, strict=True):
        token_line += by_line
        token_col = by_col if by_line else token_col + by_col
        if (token_line, token_col) == (line, col):
            assert width == len('V."tʃ"')
            assert SEMANTIC_TOKEN_TYPES[kind] == "keyword"
            break
    else:
        raise AssertionError("the quoted symbol has no semantic token")


def test_reindexed_ccg_index_map_has_outline_hover_and_completion() -> None:
    path = (
        Path(__file__).resolve().parents[2]
        / "docs/reference/qvr/source/reindexed_question.qvr"
    )
    source = path.read_text()
    header = next(
        line for line in source.splitlines() if line.startswith("index map Sem")
    )
    forward_clause = next(
        line.strip() for line in source.splitlines() if line.lstrip().startswith("Fwd(")
    )
    assert header.startswith("index map Sem : Scale.Term -> ")
    uri = path.as_uri()
    server = build_server()
    diagnostics = []
    server.text_document_publish_diagnostics = diagnostics.append  # type: ignore[method-assign]
    features = server.protocol.fm.features
    document = lsp.TextDocumentIdentifier(uri=uri)
    features[lsp.TEXT_DOCUMENT_DID_OPEN](
        lsp.DidOpenTextDocumentParams(
            text_document=lsp.TextDocumentItem(
                uri=uri, language_id="qvr", version=1, text=source
            )
        )
    )
    assert diagnostics and diagnostics[-1].diagnostics == []

    outline = features[lsp.TEXT_DOCUMENT_DOCUMENT_SYMBOL](
        lsp.DocumentSymbolParams(text_document=document)
    )
    mapping = next(symbol for symbol in outline if symbol.name == "Sem")
    assert mapping.kind == lsp.SymbolKind.Function
    assert mapping.detail == header
    assert [symbol.name for symbol in mapping.children or []] == [
        "NP",
        "AP",
        "DEG",
        "S",
        "Q",
        "Bwd",
        "Fwd",
    ]

    line, col = _find(source, "reindex=Sem")
    position = lsp.Position(line=line, character=col + len("reindex=Se"))
    hover = features[lsp.TEXT_DOCUMENT_HOVER](
        lsp.HoverParams(text_document=document, position=position)
    )
    assert hover is not None
    assert "**Index map**" in hover.contents.value
    assert header in hover.contents.value
    assert forward_clause in hover.contents.value

    completion = features[lsp.TEXT_DOCUMENT_COMPLETION](
        lsp.CompletionParams(text_document=document, position=position)
    )
    candidate = next(item for item in completion.items if item.label == "Sem")
    assert candidate.kind == lsp.CompletionItemKind.Function
    assert candidate.detail == mapping.detail

    binder_line, binder_col = _find(source, "mapped=semantic_type")
    carrier_line, carrier_col = _find(source, "Expr(semantic_type)")
    use = lsp.Position(line=carrier_line, character=carrier_col + len("Expr(semantic_"))
    target = header.split(" -> ", 1)[1]
    for at in (
        lsp.Position(line=binder_line, character=binder_col + len("mapped=sem")),
        use,
    ):
        binder_hover = features[lsp.TEXT_DOCUMENT_HOVER](
            lsp.HoverParams(text_document=document, position=at)
        )
        assert binder_hover is not None
        assert f"semantic_type : {target}" in binder_hover.contents.value

    definition = features[lsp.TEXT_DOCUMENT_DEFINITION](
        lsp.DefinitionParams(text_document=document, position=use)
    )
    assert definition and definition[0].range.start == lsp.Position(
        line=binder_line, character=binder_col + len("mapped=")
    )

    binding_completions = features[lsp.TEXT_DOCUMENT_COMPLETION](
        lsp.CompletionParams(text_document=document, position=use)
    )
    binder = next(
        item for item in binding_completions.items if item.label == "semantic_type"
    )
    assert binder.kind == lsp.CompletionItemKind.TypeParameter
    assert binder.detail == f"semantic_type : {target}"

    clause_line, clause_col = _find(source, "axiom jo_word")
    clause_completions = features[lsp.TEXT_DOCUMENT_COMPLETION](
        lsp.CompletionParams(
            text_document=document,
            position=lsp.Position(line=clause_line, character=clause_col),
        )
    )
    assert all(item.label != "semantic_type" for item in clause_completions.items)

    lexical_line, lexical_col = _find(source, "axiom jo_word = jo_meaning")
    operation = lsp.Position(
        line=lexical_line, character=lexical_col + len("axiom jo_word = jo_m")
    )
    quote_line, _ = _find(source, "define jo_meaning()")
    splice_line = max(
        index
        for index, line in enumerate(source.splitlines()[:quote_line])
        if line.startswith("$Terms.define_named")
    )
    generated = features[lsp.TEXT_DOCUMENT_DEFINITION](
        lsp.DefinitionParams(text_document=document, position=operation)
    )
    assert generated and generated[0].uri == uri
    assert generated[0].range.start == lsp.Position(line=splice_line, character=0)
    generated_hover = features[lsp.TEXT_DOCUMENT_HOVER](
        lsp.HoverParams(text_document=document, position=operation)
    )
    assert generated_hover is not None
    assert "computation jo_meaning() : Expr" in generated_hover.contents.value
    assert "$Terms.define_named" in generated_hover.contents.value

    types_splice_line, _ = _find(source, "$Terms.declare_terms")
    generated_tokens = features[lsp.TEXT_DOCUMENT_SEMANTIC_TOKENS_FULL](
        lsp.SemanticTokensParams(text_document=document)
    )
    token_kinds = {}
    token_line = token_col = 0
    for by_line, by_col, width, token_kind, _ in batched(
        generated_tokens.data, 5, strict=True
    ):
        token_line += by_line
        token_col = by_col if by_line else token_col + by_col
        token_kinds[token_line, token_col, width] = SEMANTIC_TOKEN_TYPES[token_kind]

    for context, name, generated_kind, signature, completion_kind, semantic_kind in (
        (
            "V1()",
            "V1",
            "pattern synonym",
            "pattern V1 = There(Here)",
            lsp.CompletionItemKind.Function,
            "function",
        ),
        (
            "NP => Entity",
            "Entity",
            "index constructor",
            "index Ty = Entity",
            lsp.CompletionItemKind.Function,
            "function",
        ),
        (
            "Expr(t : Ty)",
            "Ty",
            "index",
            "index Ty = Entity",
            lsp.CompletionItemKind.Class,
            "type",
        ),
        (
            "Term(Empty, a)",
            "Term",
            "family",
            "family Term(g : Ty, t : Ty)",
            lsp.CompletionItemKind.Class,
            "type",
        ),
    ):
        line, col = _find(source, context)
        col += context.index(name)
        at = lsp.Position(line=line, character=col + 1)

        generated_hover = features[lsp.TEXT_DOCUMENT_HOVER](
            lsp.HoverParams(text_document=document, position=at)
        )
        assert generated_hover is not None, name
        assert f"**Generated {generated_kind}**" in generated_hover.contents.value
        assert signature in generated_hover.contents.value
        assert "$Terms.declare_terms" in generated_hover.contents.value

        generated_definition = features[lsp.TEXT_DOCUMENT_DEFINITION](
            lsp.DefinitionParams(text_document=document, position=at)
        )
        assert generated_definition and generated_definition[0].uri == uri, name
        assert generated_definition[0].range.start == lsp.Position(
            line=types_splice_line, character=0
        )

        generated_completion = features[lsp.TEXT_DOCUMENT_COMPLETION](
            lsp.CompletionParams(text_document=document, position=at)
        )
        (suggestion,) = [
            item for item in generated_completion.items if item.label == name
        ]
        assert suggestion.kind == completion_kind
        assert token_kinds[line, col, len(name)] == semantic_kind


def test_rename_edits_every_reference_of_a_call_target() -> None:
    from quivers.lsp.server import _find_references, _renameable_declaration

    doc = _doc(source=CALLS)
    line, col = _find(CALLS, "define twice")
    position = lsp.Position(line=line, character=col + 8)
    assert _renameable_declaration(doc, "twice", position) is not None
    references = list(_find_references(doc, "twice", line=line, col=col + 8))
    assert [(r.range.start.line, r.range.start.character) for r in references] == [
        (line, col + 7),
        _find(CALLS, "twice(n)"),
    ]
    assert (
        _renameable_declaration(doc, "Random", lsp.Position(line=6, character=19))
        is None
    )
    server = build_server()
    methods = set(server.protocol.fm.features.keys())
    assert {"textDocument/rename", "textDocument/prepareRename"} <= methods


def test_retarget_recomputes_capabilities_without_reparsing() -> None:
    doc = _doc(source=CALLS)
    module = doc.module
    checked = doc.qiec_module
    doc.retarget("bugs")
    assert doc.module is module and doc.qiec_module is checked
    codes = {diagnostic.code for diagnostic in doc.diagnostics}
    assert codes and all(code.startswith("qiec:capability") for code in codes)
    doc.retarget(None)
    assert doc.diagnostics == []
    assert doc.registry() is doc.registry()


SCOPED_BINDERS = """\
effect Pair
    left : Int -> Int
    right : Int -> Int

instance pair : Pair

handler swap for Pair : Int -> Int [coverage=total, implementation=authored]
    left(n : Int) resumes 1 =>
        resume(n)
    right(n : Int) resumes 1 =>
        resume(n)

define count(n : Int) : Int !{} =
    if n == 0 then
        return 0
    else
        let rest <- count(n - 1)
        return rest + 1
"""


def test_references_and_definition_respect_clause_scopes() -> None:
    from quivers.lsp.server import _find_references

    doc = _doc(source=SCOPED_BINDERS)
    assert doc.diagnostics == []
    left_line, left_col = _find(SCOPED_BINDERS, "left(n : Int)")
    references = list(_find_references(doc, "n", line=left_line, col=left_col + 5))
    lines = sorted({r.range.start.line for r in references})
    assert lines == [left_line, left_line + 1], "a clause's binder stays in its clause"
    right_line, right_col = _find(SCOPED_BINDERS, "right(n : Int)")
    references = list(_find_references(doc, "n", line=right_line, col=right_col + 6))
    assert sorted({r.range.start.line for r in references}) == [
        right_line,
        right_line + 1,
    ]
    define_line, define_col = _find(SCOPED_BINDERS, "define count")
    references = list(_find_references(doc, "n", line=define_line, col=define_col + 13))
    assert all(r.range.start.line >= define_line for r in references)
    assert len(references) == 3
    call_line, call_col = _find(SCOPED_BINDERS, "count(n - 1)")
    declaration = doc.find_decl("count", line=call_line, col=call_col + 1)
    assert getattr(declaration, "line", 0) == define_line + 1


SCAN_OPTIONS = """\
object Val : Real 1
object Pair : Real 2

program cell(u_t, h_prev) : Val * Val -> Val
    let m = 0.8 * h_prev + u_t
    let f <- sample Normal(loc=m, scale=0.5)
    return f

program back(u_t, h_prev) : Val * Val -> Val
    let n = 0.6 * h_prev - u_t
    let b <- sample Normal(loc=n, scale=0.5)
    return b

program tag(p_t, s_prev) : Pair * Val -> Val
    let k = p_t[0] - p_t[1] + 0.3 * s_prev
    let s <- sample Normal(loc=k, scale=0.5)
    observe r <- Normal(loc=s, scale=0.5)
    return s

define both = fan(scan(cell, outputs=all), scan(back, outputs=all, reverse=true))
define tagger = both >> scan(tag, outputs=all)

program prog : Val -> Val
    let tags <- apply tagger
    return tags

export prog
"""


def test_scan_options_check_highlight_and_format() -> None:
    doc = _doc(source=SCAN_OPTIONS)
    assert doc.diagnostics == []
    pairs = {
        (span.token, span.text)
        for span in tokenize("define s = scan(c, outputs=all, reverse=true, init=h0)")
    }
    assert {
        ("keyword", "outputs"),
        ("keyword", "reverse"),
        ("keyword", "init"),
    } <= pairs
    # The values `all` and `last` are names, not reserved words.
    assert ("variable", "all") in pairs
    edits = _format_document(doc)
    assert edits is not None
    formatted = edits[0].new_text
    assert "scan(back, outputs=all, reverse=true)" in formatted
    assert "scan(tag, outputs=all)" in formatted


def test_sampled_arrow_composition_checks_and_formats() -> None:
    source = """composition real [level=algebra]
object Inventory : FinSet 4
object Latent : FinSet 2
object Vowel : FinSet 3
object Cell : FinSet 12
object Value : Real 1

object Flags : Bool

program fitted : Cell -> Flags
    let left : Inventory <- sample Normal(loc=0.0, scale=1.0) [over=Latent, iid_over=Inventory]
    let right : Latent <- sample Normal(loc=0.0, scale=1.0) [over=Vowel, iid_over=Latent]
    let logits = left>>right
    let other = right<<left
    let eta = (logits[inventory_idx, vowel_idx] + other[inventory_idx, vowel_idx]) / 2.0
    observe y : Cell <- Bernoulli(logits=eta)
    return y

export fitted
"""
    doc = _doc(source=source)
    assert doc.diagnostics == []
    edits = _format_document(doc)
    assert edits is not None
    formatted = edits[0].new_text
    assert "let logits = left >> right" in formatted
    assert "let other = right << left" in formatted
    assert _doc(source=formatted).diagnostics == []


def test_local_arrow_operations_format_and_keep_member_names_out_of_renames() -> None:
    from quivers.lsp.server import _find_references

    source = """composition real [level=algebra]
object Feedback : FinSet 2
object A : FinSet 2
object B : FinSet 3
object Input : FinSet 1
object Value : Real 1

program arrows(loop : Mor[Feedback, Feedback], edge : Mor[A, B]) : Input -> Value
    let dagger = 1.0
    let trace = 2.0
    let reversed = (loop@edge).trace(Feedback).dagger
    let forward = reversed.dagger
    let joined = fan(forward, edge)
    let result = dagger + trace
    return result

export arrows
"""
    doc = _doc(source=source)
    assert doc.diagnostics == []
    edits = _format_document(doc)
    assert edits is not None
    formatted = edits[0].new_text
    assert "(loop @ edge).trace(Feedback).dagger" in formatted
    assert _doc(source=formatted).diagnostics == []

    for name in ("dagger", "trace"):
        line, begin = _find(source, f"let {name}")
        locations = _find_references(doc, name, line=line, col=begin + 4)
        assert [location.range.start.line for location in locations] == [
            line,
            _find(source, "dagger + trace")[0],
        ]
        line, begin = _find(source, f".{name}")
        assert doc.name_at_position(line, begin + 2) is None

    line, begin = _find(source, "object Feedback")
    feedback_refs = _find_references(doc, "Feedback", line=line, col=begin + 7)
    assert _find(source, ".trace(Feedback)")[0] in {
        location.range.start.line for location in feedback_refs
    }


def test_a_malformed_scan_option_is_a_located_diagnostic() -> None:
    doc = _doc(source="define s = scan(c, outputs=every)\n")
    (diagnostic,) = doc.diagnostics
    assert diagnostic.severity == "error"
    assert "outputs are 'last'" in diagnostic.message
    assert (diagnostic.line, diagnostic.col) == (1, 27)


def test_server_version_follows_the_installed_package() -> None:
    from quivers import __version__
    from quivers.lsp.server import SERVER_VERSION

    assert SERVER_VERSION == __version__


def test_incremental_edits_decode_utf16_columns() -> None:
    from quivers.lsp.server import _apply_partial

    source = "# 😀 comment\nobject X : FinSet 3\n"
    changed = _apply_partial(
        source,
        lsp.TextDocumentContentChangePartial(
            range=lsp.Range(
                start=lsp.Position(line=0, character=5),
                end=lsp.Position(line=0, character=12),
            ),
            text="updated",
        ),
    )
    assert changed == "# 😀 updated\nobject X : FinSet 3\n"


def test_close_clears_diagnostics() -> None:
    server = build_server()
    published = []
    server.text_document_publish_diagnostics = published.append
    server.protocol.fm.features[lsp.TEXT_DOCUMENT_DID_CLOSE](
        lsp.DidCloseTextDocumentParams(
            text_document=lsp.TextDocumentIdentifier(uri="file:///closed.qvr")
        )
    )
    assert published[-1].diagnostics == []


def test_diagnostic_columns_convert_utf8_bytes_to_utf16() -> None:
    from quivers.cli.repl_session import Diagnostic

    doc = DocumentState(uri="untitled:unicode.qvr")
    doc.source = "# 😀 invalid"
    diagnostic = Diagnostic(
        message="invalid", severity="error", line=1, col=7, end_line=1, end_col=14
    )
    result = _to_lsp_diag(diagnostic, doc)
    assert result.range.start.character == 5
    assert result.range.end.character == 12
