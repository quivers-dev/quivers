"""pygls-backed LSP server for QVR.

Capabilities (LSP 3.17):

- ``textDocument/didOpen``, ``didChange``, ``didSave``, ``didClose``
- ``workspace/didChangeConfiguration`` for live transpile-target diagnostics
- ``textDocument/publishDiagnostics``
- ``textDocument/semanticTokens/full``
- ``textDocument/hover``, which shows a typed hole's goal at the hole
- ``textDocument/codeAction``, which offers fills of a typed hole
- ``textDocument/definition``
- ``textDocument/references``
- ``textDocument/documentSymbol``
- ``textDocument/completion``
- ``textDocument/formatting``

The server holds per-URI `DocumentState` and re-analyses on
every change. All token classification, completion, and rendering
logic is shared with the REPL so the in-editor experience matches the
TUI exactly.
"""

from __future__ import annotations

import re
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any, cast

import didactic.api as dx
from lsprotocol import types as lsp
from pygls.lsp.server import LanguageServer
from pygls.protocol.language_server import LanguageServerProtocol, lsp_method

from quivers import __version__
from quivers.dsl.modules.elaborate import name_writer
from quivers._family_schemas import _family_signature
from quivers.analysis.scope import ScopedRef, resolve_scoped_path, top_level_bindings
from quivers.cli.repl_complete import all_completions
from quivers.cli.repl_highlight import (
    SEMANTIC_TOKEN_MODIFIERS,
    SEMANTIC_TOKEN_TYPES,
    to_semantic_token_data,
)
from quivers.cli.repl_session import (
    Diagnostic,
    ReplSession,
    render_qiec_signature,
    render_signature,
)
from quivers.dsl.ast_nodes import (
    ContinuousConstructor,
    DeductionDecl,
    DeductionSignatureDecl,
    DefineDecl,
    MorphismDecl,
    ObjectDecl,
    ProgramDecl,
    ProgramParam,
    ScalarParam,
    SpliceDecl,
    Statement,
    TypeFromExpr,
    TypeInitializer,
)
from quivers.dsl.ast_nodes.program_steps import MODEL_BIND_OPERATIONS, CallStep
from quivers.dsl.ast_nodes.qiec import (
    QiecBinder,
    QiecComputationDecl,
    QiecEffectDecl,
    QiecEffectInstanceDecl,
    QiecFamilyDecl,
    QiecHandlerDecl,
    QiecHandlerReturnClause,
    QiecIndexDecl,
    QiecIndexMapClause,
    QiecIndexMapDecl,
    QiecInterpretationDecl,
    QiecLocalBinding,
    QiecRelationComposeDecl,
    QiecRelationDecl,
    QiecRelationScoreDecl,
    QiecRelationTransformDecl,
    QiecStringGraphDecl,
    QiecStringGraphScoreDecl,
    QiecTypeName,
    QiecValueParameter,
)
from quivers.dsl.emit import (
    _emit_program_param,
    _emit_qiec_binder,
    _emit_qiec_type,
    module_to_source,
)
from quivers.dsl.literate.tangle import code_blocks
from quivers.dsl.modules import ModuleError, Symbol, module_display
from quivers.dsl.parser import ParseError
from quivers.dsl.parser.core import file_names, parse_tree
from quivers.dsl.qiec_tooling import (
    QiecBinding,
    call_site_at,
    call_sites,
    instance_effect_name,
    instantiated_call_signature,
    prelude_effect,
    qiec_binding_map,
    qiec_bindings,
    qiec_env_kinds,
    qiec_local_bindings,
    qualified_operation_signature,
)
from quivers.lsp.document import DocumentState, SymbolSite, decl_names
from quivers.lsp.holes import (
    fill_candidates,
    fill_edit,
    goal_at,
    hole_span,
    render_goal,
)
from quivers.dsl.deduction_composition import structural_summary
from quivers.lsp.notation import NotationTarget, notation_definition, notation_hover
from quivers.lsp.workspace import (
    SpanLocation,
    Workspace,
    byte_offset,
    file_of_uri,
    line_column,
)
from quivers.qiec.effects import render_row
from quivers.qiec.entries import entry_points, render_entry
from quivers.qiec.module import inferred_computation_type
from quivers.qiec.names import quoted_member_name

SERVER_NAME = "qvr-lsp"
"""The server name reported to clients and attached to diagnostics."""

SERVER_VERSION = __version__
"""The server version reported to clients in the initialize response."""

_TARGET_UNCHANGED = object()


def _target_from_settings(settings: object) -> str | None | object:
    """Extract a target from a didChangeConfiguration payload."""

    if not isinstance(settings, dict):
        return _TARGET_UNCHANGED
    section = settings.get("qvr", settings)
    if not isinstance(section, dict):
        return _TARGET_UNCHANGED
    for key in ("transpileTarget", "transpile_target", "target"):
        if key not in section:
            continue
        value = section[key]
        if value is None:
            return None
        if isinstance(value, str):
            return value.strip() or None
        return _TARGET_UNCHANGED
    return _TARGET_UNCHANGED


class _QvrProtocol(LanguageServerProtocol):
    """Negotiate the UTF-16 encoding used by QVR ranges and semantic tokens."""

    @lsp_method(lsp.INITIALIZE)
    def lsp_initialize(
        self, params: lsp.InitializeParams
    ) -> Generator[Any, Any, lsp.InitializeResult]:
        # LSP requires every client to support UTF-16, even when it lists a
        # different preference. Limit negotiation before pygls creates its
        # workspace so its incremental edits and our ranges use one encoding.
        if params.capabilities.general is None:
            params.capabilities.general = lsp.GeneralClientCapabilities()
        params.capabilities.general.position_encodings = [
            lsp.PositionEncodingKind.Utf16
        ]
        return (yield from super().lsp_initialize(params))


def build_server(*, target: str | None = None) -> LanguageServer:
    """Build a QVR language server with every feature registered.

    Parameters
    ----------
    target : str or None
        A transpile target whose missing capabilities are published as
        ``qiec:capability:*`` diagnostics; ``None`` disables them. A
        client may change it later through
        ``workspace/didChangeConfiguration``.

    Returns
    -------
    LanguageServer
        The configured pygls server, ready for ``start_io`` or
        ``start_tcp``.
    """
    server = LanguageServer(
        name=SERVER_NAME, version=SERVER_VERSION, protocol_cls=_QvrProtocol
    )
    docs: dict[str, DocumentState] = {}
    selected_target = target
    workspace = Workspace()

    def sync_workspace(ls: LanguageServer, doc: DocumentState) -> None:
        workspace.set_roots(_workspace_roots(ls))
        file = file_of_uri(doc.uri)
        if file is not None and file.suffix != ".qmd":
            workspace.open(file, doc.source)

    # ----- lifecycle ----------------------------------------------------

    @server.feature(lsp.TEXT_DOCUMENT_DID_OPEN)
    def _did_open(ls: LanguageServer, params: lsp.DidOpenTextDocumentParams) -> None:
        doc = DocumentState(
            uri=params.text_document.uri, target=selected_target, workspace=workspace
        )
        doc.source = params.text_document.text
        sync_workspace(ls, doc)
        doc.update(
            source=params.text_document.text,
            version=params.text_document.version,
        )
        docs[doc.uri] = doc
        _publish(ls, doc)

    @server.feature(lsp.TEXT_DOCUMENT_DID_CHANGE)
    def _did_change(
        ls: LanguageServer, params: lsp.DidChangeTextDocumentParams
    ) -> None:
        uri = params.text_document.uri
        doc = docs.get(uri)
        if doc is None:
            return
        # Apply incremental changes if present; full-replace otherwise.
        for change in params.content_changes:
            if isinstance(change, lsp.TextDocumentContentChangePartial):
                doc.source = _apply_partial(doc.source, change)
            else:
                doc.source = change.text
        sync_workspace(ls, doc)
        doc.update(source=doc.source, version=params.text_document.version)
        _publish(ls, doc)

    @server.feature(lsp.TEXT_DOCUMENT_DID_SAVE)
    def _did_save(ls: LanguageServer, params: lsp.DidSaveTextDocumentParams) -> None:
        doc = docs.get(params.text_document.uri)
        if doc is None:
            return
        if params.text is not None or doc.result_hovers or "{qvr-result}" in doc.source:
            doc.update(
                source=params.text if params.text is not None else doc.source,
                version=doc.version,
            )
        _publish(ls, doc)

    @server.feature(lsp.TEXT_DOCUMENT_DID_CLOSE)
    def _did_close(ls: LanguageServer, params: lsp.DidCloseTextDocumentParams) -> None:
        docs.pop(params.text_document.uri, None)
        file = file_of_uri(params.text_document.uri)
        if file is not None:
            workspace.close(file)
        ls.text_document_publish_diagnostics(
            lsp.PublishDiagnosticsParams(uri=params.text_document.uri, diagnostics=[])
        )

    @server.feature(lsp.WORKSPACE_DID_CHANGE_CONFIGURATION)
    def _did_change_configuration(
        ls: LanguageServer, params: lsp.DidChangeConfigurationParams
    ) -> None:
        """Refresh target-capability diagnostics for every open document.

        Clients may send either the VS Code-shaped
        ``{qvr: {transpileTarget: ...}}`` object or the section value
        ``{transpileTarget: ...}``. An empty string disables target-specific
        diagnostics. Settings unrelated to the target leave it unchanged.
        """

        nonlocal selected_target
        configured = _target_from_settings(params.settings)
        if configured is _TARGET_UNCHANGED:
            return
        selected_target = cast(str | None, configured)
        for doc in docs.values():
            doc.retarget(selected_target)
            _publish(ls, doc)

    # ----- semantic tokens ---------------------------------------------

    @server.feature(
        lsp.TEXT_DOCUMENT_SEMANTIC_TOKENS_FULL,
        lsp.SemanticTokensLegend(
            token_types=list(SEMANTIC_TOKEN_TYPES),
            token_modifiers=list(SEMANTIC_TOKEN_MODIFIERS),
        ),
    )
    def _semantic_tokens(
        _ls: LanguageServer, params: lsp.SemanticTokensParams
    ) -> lsp.SemanticTokens:
        doc = docs.get(params.text_document.uri)
        if doc is None or doc.is_publication:
            return lsp.SemanticTokens(data=[])
        source = doc.source
        if doc.is_literate:
            lines = {
                line
                for block in code_blocks(source)
                for line in range(
                    block.first_body_line,
                    block.first_body_line + block.body.count("\n"),
                )
            }
            source = "\n".join(
                line if number in lines else ""
                for number, line in enumerate(source.split("\n"), 1)
            )
        env_kinds = _env_kinds_for(doc)
        data = to_semantic_token_data(source, env_kinds=env_kinds)
        return lsp.SemanticTokens(data=data)

    # ----- hover --------------------------------------------------------

    @server.feature(lsp.TEXT_DOCUMENT_HOVER)
    def _hover(_ls: LanguageServer, params: lsp.HoverParams) -> lsp.Hover | None:
        doc = docs.get(params.text_document.uri)
        if doc is None:
            return None
        position = _python_position(doc.source, params.position)
        result = doc.result_hovers.get(position.line)
        if result is not None:
            return lsp.Hover(
                contents=lsp.MarkupContent(kind=lsp.MarkupKind.Markdown, value=result)
            )
        if doc.is_publication:
            return None
        quotation = notation_hover(
            doc.flat_module or doc.module,
            doc.source,
            position.line,
            position.character,
            file=doc.uri,
        )
        if quotation is not None:
            return lsp.Hover(
                contents=lsp.MarkupContent(
                    kind=lsp.MarkupKind.Markdown, value=quotation
                )
            )
        if doc.qiec_module is not None:
            goal = goal_at(
                doc.qiec_module, doc.source, position.line, position.character
            )
            if goal is not None:
                return lsp.Hover(
                    contents=lsp.MarkupContent(
                        kind=lsp.MarkupKind.Markdown,
                        value=render_goal(goal, name_writer(doc.spellings)),
                    )
                )
        symbol = doc.symbol_at(position.line, position.character)
        if symbol is not None:
            return lsp.Hover(
                contents=lsp.MarkupContent(
                    kind=lsp.MarkupKind.Markdown, value=render_symbol_hover(symbol)
                )
            )
        scoped = _scoped_ref_at(doc, position.line, position.character)
        if scoped is not None:
            return lsp.Hover(
                contents=lsp.MarkupContent(
                    kind=lsp.MarkupKind.Markdown,
                    value=_render_scoped_hover(doc, scoped),
                )
            )
        name = doc.name_at_position(position.line, position.character)
        if name is None:
            return None
        body = _render_hover(
            doc,
            name,
            line=position.line,
            col=position.character,
        )
        if body is None:
            body = module_language_hover(workspace, doc, position)
        if body is None:
            return None
        return lsp.Hover(
            contents=lsp.MarkupContent(kind=lsp.MarkupKind.Markdown, value=body)
        )

    # ----- code actions: fill a typed hole -------------------------------

    @server.feature(
        lsp.TEXT_DOCUMENT_CODE_ACTION,
        lsp.CodeActionOptions(code_action_kinds=[lsp.CodeActionKind.QuickFix]),
    )
    def _code_action(
        _ls: LanguageServer, params: lsp.CodeActionParams
    ) -> list[lsp.CodeAction] | None:
        doc = docs.get(params.text_document.uri)
        if doc is None or doc.qiec_module is None:
            return None
        position = _python_position(doc.source, params.range.start)
        goal = goal_at(doc.qiec_module, doc.source, position.line, position.character)
        if goal is None:
            return None
        span = hole_span(doc.source, goal)
        if span is None:
            return None
        actions: list[lsp.CodeAction] = []
        for fill in fill_candidates(goal, doc.qiec_module):
            target, text = fill_edit(doc.source, span, fill)
            edit = lsp.TextEdit(
                range=lsp.Range(
                    start=_wire_position(doc.source, target.line, target.start),
                    end=_wire_position(doc.source, target.line, target.end),
                ),
                new_text=text,
            )
            actions.append(
                lsp.CodeAction(
                    title=fill.title,
                    kind=lsp.CodeActionKind.QuickFix,
                    edit=lsp.WorkspaceEdit(changes={doc.uri: [edit]}),
                )
            )
        return actions

    # ----- definition / references / documentSymbol --------------------

    @server.feature(lsp.TEXT_DOCUMENT_DEFINITION)
    def _definition(
        _ls: LanguageServer, params: lsp.DefinitionParams
    ) -> list[lsp.Location] | None:
        doc = docs.get(params.text_document.uri)
        if doc is None:
            return None
        position = _python_position(doc.source, params.position)
        production = notation_definition(
            doc.flat_module or doc.module,
            doc.source,
            position.line,
            position.character,
            file=doc.uri,
            source_map=doc.source_map,
        )
        if production is not None:
            return [_notation_location(doc, production)]
        symbol = doc.symbol_at(position.line, position.character)
        if symbol is not None:
            declared = doc.symbol_declaration(symbol.root, symbol.symbol)
            if declared is None:
                return None
            return [
                lsp.Location(
                    uri=doc.uri,
                    range=lsp.Range(
                        start=_wire_position(
                            doc.source,
                            declared.line,
                            doc.character_column(declared.line, declared.start),
                        ),
                        end=_wire_position(
                            doc.source,
                            declared.line,
                            doc.character_column(declared.line, declared.end),
                        ),
                    ),
                )
            ]
        scoped = _scoped_ref_at(doc, position.line, position.character)
        if scoped is not None:
            target = _scoped_ref_position(doc, scoped)
            if target is None:
                return None
            line, col = target
            return [
                lsp.Location(
                    uri=doc.uri,
                    range=lsp.Range(
                        start=_wire_position(doc.source, line, col),
                        end=_wire_position(doc.source, line, col + len(scoped.name)),
                    ),
                )
            ]
        name = doc.name_at_position(position.line, position.character)
        if name is None:
            return None
        decl = doc.find_decl(
            name,
            line=position.line,
            col=position.character,
        )
        if decl is None:
            generated = _spliced_binding_at(
                doc, name, line=position.line, col=position.character
            )
            if generated is None:
                return None
            splice, _ = generated
            line = splice.line - 1
            source_line = doc.source.splitlines()[line]
            col = len(source_line.encode("utf-8")[: splice.col].decode("utf-8"))
            name = f"${splice.generator}"
        else:
            line, col = _name_position(doc, decl, name)
        return [
            lsp.Location(
                uri=doc.uri,
                range=lsp.Range(
                    start=_wire_position(doc.source, line, col),
                    end=_wire_position(doc.source, line, col + len(name)),
                ),
            )
        ]

    @server.feature(lsp.TEXT_DOCUMENT_REFERENCES)
    def _references(
        _ls: LanguageServer, params: lsp.ReferenceParams
    ) -> list[lsp.Location] | None:
        doc = docs.get(params.text_document.uri)
        if doc is None:
            return None
        position = _python_position(doc.source, params.position)
        name = doc.name_at_position(position.line, position.character)
        if name is None:
            return None
        return list(
            _find_references(
                doc,
                name,
                line=position.line,
                col=position.character,
            )
        )

    @server.feature(lsp.TEXT_DOCUMENT_PREPARE_RENAME)
    def _prepare_rename(
        _ls: LanguageServer, params: lsp.PrepareRenameParams
    ) -> lsp.PrepareRenameResult_Type1 | None:
        doc = docs.get(params.text_document.uri)
        if doc is None:
            return None
        position = _python_position(doc.source, params.position)
        symbol = workspace_symbol(workspace, doc, position)
        if symbol is not None and workspace.roots:
            return _prepare_symbol_rename(doc, position, symbol)
        name = doc.name_at_position(position.line, position.character)
        if name is None:
            return None
        if _renameable_declaration(doc, name, position) is None:
            return None
        line, col = position.line, position.character
        text = doc.source.splitlines()[line]
        start = text.rfind(name, 0, col + len(name))
        return lsp.PrepareRenameResult_Type1(
            range=lsp.Range(
                start=_wire_position(doc.source, line, start),
                end=_wire_position(doc.source, line, start + len(name)),
            ),
            placeholder=name,
        )

    @server.feature(lsp.TEXT_DOCUMENT_RENAME)
    def _rename(
        _ls: LanguageServer, params: lsp.RenameParams
    ) -> lsp.WorkspaceEdit | None:
        doc = docs.get(params.text_document.uri)
        if doc is None:
            return None
        position = _python_position(doc.source, params.position)
        if not params.new_name.isidentifier():
            return None
        across = cross_module_rename(workspace, doc, position, params.new_name)
        if across is not None:
            return across
        name = doc.name_at_position(position.line, position.character)
        if name is None:
            return None
        if _renameable_declaration(doc, name, position) is None:
            return None
        puns = _binding_tokens(doc.source).puns
        edits = [
            lsp.TextEdit(
                range=location.range,
                # A pun names the label it binds and the binding it reads;
                # the rename keeps the label and changes what it reads.
                new_text=(
                    f"{name} = {params.new_name}"
                    if _byte_offset(
                        doc.source,
                        location.range.start.line,
                        _python_position(doc.source, location.range.start).character,
                    )
                    in puns
                    else params.new_name
                ),
            )
            for location in _find_references(
                doc,
                name,
                line=position.line,
                col=position.character,
            )
        ]
        if not edits:
            return None
        return lsp.WorkspaceEdit(changes={doc.uri: edits})

    @server.feature(lsp.TEXT_DOCUMENT_DOCUMENT_SYMBOL)
    def _symbols(
        _ls: LanguageServer, params: lsp.DocumentSymbolParams
    ) -> list[lsp.DocumentSymbol]:
        doc = docs.get(params.text_document.uri)
        if doc is None:
            return []
        return sorted(
            [
                *_statement_symbols(doc, doc.module.statements),
                *_experiment_symbols(doc),
            ],
            key=lambda symbol: (symbol.range.start.line, symbol.range.start.character),
        )

    # ----- completion ---------------------------------------------------

    @server.feature(
        lsp.TEXT_DOCUMENT_COMPLETION,
        lsp.CompletionOptions(trigger_characters=[":", " ", "."]),
    )
    def _completion(
        _ls: LanguageServer, params: lsp.CompletionParams
    ) -> lsp.CompletionList:
        doc = docs.get(params.text_document.uri)
        if doc is None or doc.is_publication:
            return lsp.CompletionList(is_incomplete=False, items=[])
        position = _python_position(doc.source, params.position)
        session = ReplSession()
        session._module = doc.module  # noqa: SLF001
        session._compiler = doc.compiler  # noqa: SLF001
        session._qiec_module = doc.qiec_module  # noqa: SLF001
        session._env = doc.env  # noqa: SLF001
        session._generated_declarations = doc.generated_declarations  # noqa: SLF001
        prefix = _prefix_at(doc.source, position.line, position.character)
        items = _qiec_local_completion_items(
            doc,
            prefix,
            line=position.line,
            col=position.character,
        )
        items.extend(
            _model_operation_completion_items(
                doc.source, position.line, position.character
            )
        )
        local_names = {item.label for item in items}
        items.extend(
            lsp.CompletionItem(
                label=completion.text,
                kind=_completion_kind(completion.kind),
                detail=completion.detail,
            )
            for completion in all_completions(session, prefix)
            if completion.text not in local_names
        )
        return lsp.CompletionList(is_incomplete=False, items=items)

    # ----- formatting ---------------------------------------------------

    @server.feature(lsp.TEXT_DOCUMENT_FORMATTING)
    def _formatting(
        _ls: LanguageServer, params: lsp.DocumentFormattingParams
    ) -> list[lsp.TextEdit] | None:
        doc = docs.get(params.text_document.uri)
        if doc is None or doc.is_literate or doc.is_publication:
            return None
        return _format_document(doc)

    # The pygls feature decorator registers each handler with the
    # server, but the resulting name is never referenced from this
    # function's local scope, so the linter flags it as unused. The
    # tuple below names every handler explicitly to make the lifetime
    # contract legible to a reader and to the type checker.
    _registered_handlers = (
        _did_open,
        _did_change,
        _did_save,
        _did_close,
        _did_change_configuration,
        _semantic_tokens,
        _hover,
        _code_action,
        _definition,
        _references,
        _prepare_rename,
        _rename,
        _symbols,
        _completion,
        _formatting,
    )
    del _registered_handlers

    return server


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _notation_location(doc: DocumentState, target: NotationTarget) -> lsp.Location:
    """The location of a production a quotation's token was read by.

    Parameters
    ----------
    doc : DocumentState
        The document the token is in.
    target : NotationTarget
        The production's declaration.

    Returns
    -------
    lsp.Location
        Its name, in the document or in the module that declares it.
    """
    if not target.file:
        start = _wire_position(doc.source, target.line, target.col)
        end = _wire_position(doc.source, target.line, target.col + target.length)
        return lsp.Location(uri=doc.uri, range=lsp.Range(start=start, end=end))
    path = Path(target.file)
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    start = _wire_position(text, target.line, target.col)
    end = _wire_position(text, target.line, target.col + target.length)
    return lsp.Location(
        uri=path.resolve().as_uri(), range=lsp.Range(start=start, end=end)
    )


def _env_kinds_for(doc: DocumentState) -> dict[str, str]:
    """Build the name -> semantic-token-type map from a document's env."""
    compiler = doc.compiler
    kinds = qiec_env_kinds(doc.module, generated=doc.generated_declarations)
    if compiler is None:
        return kinds
    for ref in top_level_bindings(compiler):
        if ref.kind in {"object", "space"}:
            kinds[ref.name] = "type"
        elif ref.kind == "program":
            kinds[ref.name] = "function"
    for name in getattr(compiler, "objects", {}):
        kinds[name] = "type"
    for name in getattr(compiler, "spaces", {}):
        kinds[name] = "type"
    for name in getattr(compiler, "morphisms", {}):
        kinds[name] = "function"
    for name in getattr(compiler, "rules", {}):
        kinds[name] = "namespace"
    return kinds


def _workspace_roots(ls: LanguageServer) -> tuple[Path, ...]:
    """The client's workspace folders, the directories module paths start at."""
    try:
        workspace = ls.workspace
    except RuntimeError:
        # A server that has not been initialized has no workspace folders.
        return ()
    folders = tuple(
        file
        for folder in workspace.folders.values()
        if (file := file_of_uri(folder.uri)) is not None
    )
    if folders:
        return folders
    root = workspace.root_path
    return (Path(root),) if root else ()


def _span_to_location(workspace: Workspace, span: SpanLocation) -> lsp.Location:
    """An editor location for a name's span in a file."""
    text = workspace.text_of(Path(span.file))
    start_line, start_col = line_column(text, span.start)
    end_line, end_col = line_column(text, span.end)
    return lsp.Location(
        uri=Path(span.file).as_uri(),
        range=lsp.Range(
            start=_wire_position(text, start_line, start_col),
            end=_wire_position(text, end_line, end_col),
        ),
    )


def workspace_symbol(
    workspace: Workspace, doc: DocumentState, position: lsp.Position
) -> Symbol | None:
    """The module-level name at a position, resolved through the module graph.

    Parameters
    ----------
    workspace : Workspace
        The session's workspace.
    doc : DocumentState
        The document.
    position : lsp.Position
        A position with a Python (code point) column.

    Returns
    -------
    Symbol | None
        The name and its declaring module, or ``None`` when the position
        names no module-level declaration or the graph does not load.
    """
    file = file_of_uri(doc.uri)
    if file is None:
        return None
    offset = byte_offset(doc.source, position.line, position.character)
    try:
        return workspace.symbol_at(file, offset)
    except ModuleError, ParseError, ValueError, OSError:
        return None


def module_language_hover(
    workspace: Workspace, doc: DocumentState, position: lsp.Position
) -> str | None:
    """Hover Markdown for a name that resolves through the module system.

    A name declared in a module body, a functor's parameter item, or a
    declaration of another module shows its qualified name and its
    declaring line.

    Parameters
    ----------
    workspace : Workspace
        The session's workspace.
    doc : DocumentState
        The document hovered in.
    position : lsp.Position
        The position, in Python string columns.

    Returns
    -------
    str | None
        The Markdown, or ``None`` when the position names nothing the
        module system resolves.
    """
    file = file_of_uri(doc.uri)
    if file is None:
        return None
    offset = byte_offset(doc.source, position.line, position.character)
    try:
        graph = workspace.graph_for(file)
        resolution = workspace.resolution_at(graph, workspace.core_offset(file, offset))
        if resolution is None or resolution.symbol is None:
            return None
        span = workspace.declaration_of(graph, resolution.symbol)
    except ModuleError, ParseError, ValueError, OSError:
        return None
    symbol = resolution.symbol
    qualified = f"{module_display(symbol.module)}.{symbol.name}"
    kinds = ", ".join(symbol.kinds) or "name"
    lines = [f"**{kinds}** `{qualified}`"]
    if span is not None:
        span = workspace.source_span(span)
        text = workspace.text_of(Path(span.file)).encode("utf-8")
        start = text.rfind(b"\n", 0, span.start) + 1
        end = text.find(b"\n", span.start)
        declaring = text[start : end if end >= 0 else len(text)].decode("utf-8").strip()
        lines.extend(["", "```qvr", declaring, "```"])
    return "\n".join(lines)


def cross_module_definition(
    workspace: Workspace, doc: DocumentState, position: lsp.Position
) -> lsp.Location | None:
    """The declaration of the module-level name at a position, in any module.

    Parameters
    ----------
    workspace : Workspace
        The session's workspace.
    doc : DocumentState
        The document.
    position : lsp.Position
        A position with a Python (code point) column.

    Returns
    -------
    lsp.Location | None
        The declaring token, or ``None`` when the position names no
        module-level declaration.
    """
    file = file_of_uri(doc.uri)
    if file is None:
        return None
    offset = byte_offset(doc.source, position.line, position.character)
    try:
        span = workspace.definition(file, offset)
    except ModuleError, ParseError, ValueError, OSError:
        return None
    return None if span is None else _span_to_location(workspace, span)


def cross_module_references(
    workspace: Workspace, doc: DocumentState, position: lsp.Position
) -> list[lsp.Location] | None:
    """Every spelling of the module-level name at a position, across modules.

    Parameters
    ----------
    workspace : Workspace
        The session's workspace; it must have module roots.
    doc : DocumentState
        The document.
    position : lsp.Position
        A position with a Python (code point) column.

    Returns
    -------
    list[lsp.Location] | None
        The locations, or ``None`` when the position names no module-level
        declaration or the workspace has no roots to search.
    """
    if not workspace.roots:
        return None
    symbol = workspace_symbol(workspace, doc, position)
    if symbol is None:
        return None
    return [_span_to_location(workspace, span) for span in workspace.references(symbol)]


def cross_module_rename(
    workspace: Workspace, doc: DocumentState, position: lsp.Position, new_name: str
) -> lsp.WorkspaceEdit | None:
    """Rename a module-level name in every module that spells it.

    Parameters
    ----------
    workspace : Workspace
        The session's workspace; it must have module roots.
    doc : DocumentState
        The document.
    position : lsp.Position
        A position with a Python (code point) column.
    new_name : str
        The new name.

    Returns
    -------
    lsp.WorkspaceEdit | None
        One edit per spelling, grouped by document, or ``None`` when the
        position names no module-level declaration.
    """
    locations = cross_module_references(workspace, doc, position)
    if not locations:
        return None
    changes: dict[str, list[lsp.TextEdit]] = {}
    for location in locations:
        changes.setdefault(location.uri, []).append(
            lsp.TextEdit(range=location.range, new_text=new_name)
        )
    return lsp.WorkspaceEdit(changes=changes)


def _prepare_symbol_rename(
    doc: DocumentState, position: lsp.Position, symbol: Symbol
) -> lsp.PrepareRenameResult_Type1:
    """The range and placeholder of a module-level name being renamed."""
    line = doc.source.split("\n")[position.line]
    name = symbol.name
    start = line.rfind(name, 0, position.character + len(name))
    return lsp.PrepareRenameResult_Type1(
        range=lsp.Range(
            start=_wire_position(doc.source, position.line, start),
            end=_wire_position(doc.source, position.line, start + len(name)),
        ),
        placeholder=name,
    )


def _publish(ls: LanguageServer, doc: DocumentState) -> None:
    # pygls 2.x renamed `publish_diagnostics` to follow the LSP
    # method name with snake_case prefix; the 1.x name no longer
    # exists.
    ls.text_document_publish_diagnostics(
        lsp.PublishDiagnosticsParams(
            uri=doc.uri,
            diagnostics=[_to_lsp_diag(d, doc) for d in doc.diagnostics],
        )
    )


def _to_lsp_diag(d: Diagnostic, doc: DocumentState) -> lsp.Diagnostic:
    line = max(0, d.line - 1) if d.line else 0
    col = max(0, d.col)
    end_line = max(0, (d.end_line or d.line or 1) - 1)
    end_col = d.end_col if d.end_col is not None else col + 1
    if end_line == line:
        end_col = max(col + 1, end_col)
    if d.line:
        lines = doc.source.split("\n")
        if line < len(lines):
            col = len(
                lines[line].encode("utf-8")[:col].decode("utf-8", errors="ignore")
            )
        if end_line < len(lines):
            end_col = len(
                lines[end_line]
                .encode("utf-8")[:end_col]
                .decode("utf-8", errors="ignore")
            )
        end = _wire_position(doc.source, end_line, end_col)
    else:
        end = lsp.Position(line=0, character=0)
    if end_line == 0 and not d.line:
        # Whole-file diagnostic when position is unknown.
        end_line, end_col = _lsp_eof_position(doc.source)
        end = lsp.Position(line=end_line, character=end_col)
    severity_map = {
        "error": lsp.DiagnosticSeverity.Error,
        "warning": lsp.DiagnosticSeverity.Warning,
        "info": lsp.DiagnosticSeverity.Information,
        "ok": lsp.DiagnosticSeverity.Information,
    }
    return lsp.Diagnostic(
        range=lsp.Range(
            start=_wire_position(doc.source, line, col),
            end=end,
        ),
        message=d.message,
        severity=severity_map.get(d.severity, lsp.DiagnosticSeverity.Error),
        code=d.code or None,
        source=SERVER_NAME,
    )


def _format_document(doc: DocumentState) -> list[lsp.TextEdit] | None:
    """Return a safe whole-document canonical edit for ``doc``.

    QIEC lowering errors can leave a useful recovery AST whose normalized
    fields no longer contain every rejected token. Formatting such a document
    could erase the evidence for the diagnostic, so the formatter declines it.
    """

    if not (doc.module.statements or doc.module.tests or doc.module.experiments):
        return None
    if any(
        diagnostic.severity == "error"
        and (diagnostic.code == "parse" or diagnostic.code.startswith("qiec-"))
        for diagnostic in doc.diagnostics
    ):
        return None
    canonical = module_to_source(doc.module)
    if canonical == doc.source:
        return []
    end_line, end_col = _lsp_eof_position(doc.source)
    return [
        lsp.TextEdit(
            range=lsp.Range(
                start=lsp.Position(line=0, character=0),
                end=lsp.Position(line=end_line, character=end_col),
            ),
            new_text=canonical,
        )
    ]


def _lsp_eof_position(source: str) -> tuple[int, int]:
    """Return the UTF-16 LSP position immediately after ``source``."""

    lines = source.split("\n")
    final_line = lines[-1] if lines else ""
    return len(lines) - 1, len(final_line.encode("utf-16-le")) // 2


def _python_column(text: str, units: int) -> int:
    """Convert a UTF-16 column to a Python string index."""
    return len(
        text.encode("utf-16-le")[: max(0, units) * 2].decode(
            "utf-16-le", errors="ignore"
        )
    )


def _python_position(source: str, position: lsp.Position) -> lsp.Position:
    """Decode an incoming LSP position before querying the source."""
    lines = source.split("\n")
    text = lines[position.line] if position.line < len(lines) else ""
    return lsp.Position(
        line=position.line, character=_python_column(text, position.character)
    )


def _wire_position(source: str, line: int, col: int) -> lsp.Position:
    """Encode a Python source position as UTF-16 for the client."""
    lines = source.split("\n")
    text = lines[line] if line < len(lines) else ""
    return lsp.Position(line=line, character=len(text[:col].encode("utf-16-le")) // 2)


def _apply_partial(source: str, change: lsp.TextDocumentContentChangePartial) -> str:
    """Apply one incremental change to ``source``."""
    rng = change.range
    lines = source.split("\n")

    def offset(line: int, character: int) -> int:
        line = min(line, len(lines) - 1)
        return sum(len(line_text) + 1 for line_text in lines[:line]) + _python_column(
            lines[line], character
        )

    start = offset(rng.start.line, rng.start.character)
    end = offset(rng.end.line, rng.end.character)
    return source[:start] + change.text + source[end:]


def _scoped_ref_at(doc: DocumentState, line: int, col: int) -> ScopedRef | None:
    """The binding a ``::`` scope path at a position resolves to.

    Parameters
    ----------
    doc : DocumentState
        The document.
    line : int
        The 0-based line.
    col : int
        The 0-based column.

    Returns
    -------
    ScopedRef | None
        The binding the path names up to the segment under the cursor,
        or ``None`` when no ``::`` path covers the position, the module
        did not compile, or the path names no binding.
    """
    path = doc.scoped_path_at_position(line, col)
    if path is None or doc.compiler is None:
        return None
    return resolve_scoped_path(doc.compiler, path)


def _scoped_ref_position(doc: DocumentState, ref: ScopedRef) -> tuple[int, int] | None:
    """The 0-based position of the token a scoped binding is bound at.

    Parameters
    ----------
    doc : DocumentState
        The document.
    ref : ScopedRef
        The binding.

    Returns
    -------
    tuple[int, int] | None
        The line and column of the binding's name on the line its node
        starts, at or after the node's column; ``None`` when the node
        carries no source position.
    """
    node_line = getattr(ref.node, "line", 0)
    if not isinstance(node_line, int) or node_line < 1:
        return None
    node_col = getattr(ref.node, "col", 0)
    start = node_col if isinstance(node_col, int) else 0
    lines = doc.source.splitlines()
    if node_line - 1 >= len(lines):
        return None
    text = lines[node_line - 1]
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(ref.name)}(?![A-Za-z0-9_])")
    match = pattern.search(text, start)
    return node_line - 1, match.start() if match is not None else start


def render_symbol_hover(site: SymbolSite) -> str:
    """The hover of a symbol of an enumerated object.

    Parameters
    ----------
    site : SymbolSite
        A spelling of the symbol.

    Returns
    -------
    str
        Markdown naming the symbol as a value of its object's type, the
        member, its position among the object's symbols, and the object,
        with the alias it was written through when that differs.
    """
    through = f", written through `{site.owner}`" if site.owner != site.root else ""
    return (
        "**Symbol**\n\n```qvr\n"
        + quoted_member_name(site.root, site.symbol)
        + f" : {site.root}\n```\n\nThe member `{site.symbol}`, symbol "
        + f"{site.index + 1} of {site.count} of the enumerated object "
        + f"`{site.root}`{through}."
    )


def _render_scoped_hover(doc: DocumentState, ref: ScopedRef) -> str:
    """Hover markdown for a binding named by a ``::`` scope path.

    Parameters
    ----------
    doc : DocumentState
        The document.
    ref : ScopedRef
        The binding.

    Returns
    -------
    str
        The source line that binds it, when it has one, and its kind
        and full path.
    """
    parts: list[str] = []
    position = _scoped_ref_position(doc, ref)
    if position is not None:
        source = doc.source.splitlines()[position[0]].strip()
        parts.append(f"```qvr\n{source}\n```")
    parts.append(f"{ref.kind} `{ref.path}`")
    return "\n\n".join(parts)


def _render_hover(
    doc: DocumentState,
    name: str,
    *,
    line: int | None = None,
    col: int | None = None,
) -> str | None:
    """Hover Markdown: GHCi-style signature, doc comment, QVR source,
    and the didactic AST.

    Panes from top to bottom:

      1. A bolded **Type** (or **Kind**) header followed by the
         one-line GHCi signature rendered by the same code path the
         REPL's ``:type`` and ``:kind`` use, so a binding looks the
         same whether the user is hovering in the editor or asking
         the REPL.
      2. Doc comment lines harvested from the declaration.
      3. A bolded **QVR source** header.
      4. The verbatim source slice inside a fenced ```qvr block.
      5. A horizontal rule (``---``) drawing the divider.
      6. A bolded **AST (didactic)** header.
      7. The didactic ``repr()`` inside a fenced ```python block,
         collapsed behind ``<details>`` so it only takes vertical
         space when the user clicks to expand it.

    The QVR slice is taken from the original source so user
    formatting and comments survive verbatim; statements with no
    source range (appended in the REPL) render through the canonical
    emitter instead. Options render as written: a morphism with no
    ``role=`` shows no role, since the compiler infers one from
    program usage and the server does not run that inference.
    """
    if line is not None and col is not None:
        qualified = doc.qualified_name_at_position(line, col)
        if qualified is not None:
            operation = qualified_operation_signature(doc.module, qualified)
            if operation is not None:
                lines = [operation]
                owner, _, member = qualified.partition(".")
                interface = instance_effect_name(doc.module, owner)
                if interface is not None:
                    # An instance's operation, followed by the interface's
                    # own declaration of it.
                    declared = qualified_operation_signature(
                        doc.module, f"{interface}.{member}"
                    )
                    if declared is not None and declared != operation:
                        lines.append(declared)
                return "**Operation**\n\n```qvr\n" + "\n".join(lines) + "\n```"
    qiec_local = (
        doc.find_qiec_local(name, line=line, col=col) if line is not None else None
    )
    qiec_binding = (
        None
        if qiec_local is not None
        else doc.find_qiec_binding(name, line=line, col=col)
    )
    decl = (
        qiec_local
        if qiec_local is not None
        else (
            qiec_binding.declaration
            if qiec_binding is not None
            else doc.find_decl(name, line=line, col=col)
        )
    )
    if decl is None:
        generated = _spliced_binding_at(doc, name, line=line, col=col)
        if generated is not None:
            splice, binding = generated
            if (binding is None or binding.kind == "computation") and (
                doc.qiec_module is not None
            ):
                entry = next(
                    (
                        item
                        for item in entry_points(doc.qiec_module)
                        if item.name == name
                    ),
                    None,
                )
                if entry is not None:
                    return (
                        f"**Generated computation**\n\n```qvr\n{render_entry(entry)}\n```"
                        f"\n\nGenerated by `${splice.generator}`."
                    )
            if binding is not None:
                kind = "pattern synonym" if binding.kind == "pattern" else binding.kind
                source = module_to_source(
                    type(doc.module)(statements=(binding.owner,))
                ).rstrip()
                return (
                    f"**Generated {kind.replace('-', ' ')}**\n\n```qvr\n{source}\n```"
                    f"\n\nGenerated by `${splice.generator}`."
                )
        if name in doc.env:
            return f"```\n{name} :: {type(doc.env[name]).__name__}\n```"
        family = _family_signature(name)
        return (
            f"**Distribution parameters**\n\n```text\n{family}\n```"
            if family is not None
            else None
        )
    qvr = _slice_source(doc, decl)
    if isinstance(
        decl, QiecBinder | QiecValueParameter | QiecLocalBinding | ProgramParam
    ) or (isinstance(decl, QiecTypeName) and qiec_local is decl):
        qvr = _qiec_local_signature(decl, doc)
    if qvr is None:
        if isinstance(decl, Statement):
            qvr = module_to_source(type(doc.module)(statements=(decl,))).rstrip()
        else:
            qvr = render_qiec_signature(doc.module, name) or repr(decl)
    python_repr = _pretty_ast(decl)
    docs = getattr(decl, "docs", ())

    parts: list[str] = []
    site = (
        call_site_at(
            doc.module, line, len(doc.source.splitlines()[line][:col].encode("utf-8"))
        )
        if line is not None and col is not None
        else None
    )
    if site is not None and site.callee == name:
        instantiated = instantiated_call_signature(doc.module, site)
        if instantiated is not None:
            parts.append("**Call**")
            parts.append(f"```qvr\n{instantiated}\n```")
    inferred = (
        _inferred_row(doc, name)
        if isinstance(
            decl,
            QiecComputationDecl
            | QiecInterpretationDecl
            | QiecRelationScoreDecl
            | QiecStringGraphScoreDecl,
        )
        else None
    )
    if inferred is not None:
        parts.append(f"**Inferred row**\n\n```qvr\n{inferred}\n```")
    lookup_name = qiec_binding.qualified_name if qiec_binding is not None else name
    if qiec_local is decl:
        signature = _qiec_local_signature(decl, doc)
    else:
        signature = render_qiec_signature(doc.module, lookup_name) or render_signature(
            doc.compiler, name
        )
    if signature is not None:
        kind = signature.startswith(
            (
                "object ",
                "space ",
                "syntax ",
                "category ",
                "index ",
                "family ",
                "effect ",
            )
        )
        header = "Kind" if kind else "Type"
        if isinstance(decl, QiecIndexMapDecl):
            header = "Index map"
        parts.append(f"**{header}**")
        parts.append(f"```qvr\n{signature}\n```")
    if docs:
        parts.append("\n".join(docs))
    structural = structural_summary(doc.flat_module or doc.module, name)
    if structural:
        parts.append("**Structural laws**")
        parts.append("```text\n" + "\n".join(structural) + "\n```")
    parts.append("**QVR source**")
    parts.append(f"```qvr\n{qvr}\n```")
    parts.append("---")
    parts.append("**AST (didactic)**")
    parts.append(
        "<details><summary><i>click to expand</i></summary>\n\n"
        f"```python\n{python_repr}\n```\n\n"
        "</details>"
    )
    return "\n\n".join(parts)


def _inferred_row(doc: DocumentState, name: str) -> str | None:
    """The row the checker infers for a computation's body.

    Parameters
    ----------
    doc : DocumentState
        The document, whose checked module holds the computation.
    name : str
        The computation's name.

    Returns
    -------
    str | None
        The row after every call is expanded to its callee's signature,
        rendered with the instances' source names; ``None`` when the
        document has no checked module or no computation of that name.
    """
    module = doc.qiec_module
    if module is None:
        return None
    registry = doc.registry()
    if registry is None:
        return None
    try:
        inferred = inferred_computation_type(module, registry, name)
    except KeyError:
        return None
    return render_row(inferred.effects, registry.instance_names)


type _AstValue = (
    dx.Model
    | str
    | int
    | float
    | bool
    | None
    | tuple["_AstValue", ...]
    | list["_AstValue"]
    | dict[str, "_AstValue"]
)
"""Anything a didactic AST field can hold: a nested model, a scalar,
or a container of the same."""


def _pretty_ast(decl: object) -> str:
    """Pretty-print a didactic AST node, one field per line.

    Plain ``repr()`` puts the whole struct on one line; for deeply
    nested QVR declarations (kernels with product domains, programs
    with chains of binds) that produces a single ~200-column blob
    that hover panes truncate. Walk the didactic model tree manually
    so every field gets its own indented line, matching Python's
    standard ``pprint`` shape but preserving the keyword=value
    syntax that didactic uses.
    """
    return _ast_lines(cast(_AstValue, decl), indent=0)


def _ast_lines(value: _AstValue, indent: int) -> str:
    """Recursive renderer used by `_pretty_ast`."""
    pad = "    " * indent
    next_pad = "    " * (indent + 1)
    # didactic models expose __field_specs__; treat them as records.
    field_specs = getattr(type(value), "__field_specs__", None)
    if field_specs is not None:
        class_name = type(value).__name__
        fields = []
        for fname in field_specs:
            attr = getattr(value, fname, None)
            # Skip empty-tuple `docs` and the synthetic `kind`
            # discriminator that didactic stamps on every tagged
            # union; both add noise without information.
            if fname == "kind":
                continue
            if fname == "docs" and not attr:
                continue
            if attr is None:
                rendered = "None"
            else:
                rendered = _ast_lines(attr, indent + 1)
            fields.append(f"{next_pad}{fname}={rendered}")
        if not fields:
            return f"{class_name}()"
        body = ",\n".join(fields)
        return f"{class_name}(\n{body},\n{pad})"
    if isinstance(value, tuple):
        if not value:
            return "()"
        items = ",\n".join(f"{next_pad}{_ast_lines(v, indent + 1)}" for v in value)
        return f"(\n{items},\n{pad})"
    if isinstance(value, list):
        if not value:
            return "[]"
        items = ",\n".join(f"{next_pad}{_ast_lines(v, indent + 1)}" for v in value)
        return f"[\n{items},\n{pad}]"
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = ",\n".join(
            f"{next_pad}{k!r}: {_ast_lines(v, indent + 1)}" for k, v in value.items()
        )
        return f"{{\n{items},\n{pad}}}"
    return repr(value)


def _decl_line_span(doc: DocumentState, decl: object) -> tuple[int, int] | None:
    """1-based ``[start, end)`` line span of ``decl``'s source slice.

    The span runs from the statement's recorded line to the line of
    the next top-level statement (or one past the last source line),
    or ``None`` when the statement carries no source position.
    """
    start_line = getattr(decl, "line", 0)
    if not start_line:
        return None
    lines = doc.source.splitlines()
    if start_line - 1 >= len(lines):
        return None
    end_line = len(lines) + 1
    candidates: list[object] = [
        *doc.module.statements,
        *doc.module.tests,
        *doc.module.experiments,
    ]
    binding = next(
        (item for item in qiec_bindings(doc.module) if item.declaration == decl),
        None,
    )
    if binding is not None and binding.declaration is not binding.owner:
        candidates.extend(
            item.declaration
            for item in qiec_bindings(doc.module)
            if item.owner is binding.owner and item.declaration is not item.owner
        )
    for other in candidates:
        if other == decl:
            continue
        other_line = getattr(other, "line", 0)
        if other_line > start_line and other_line < end_line:
            end_line = other_line
    return start_line, end_line


def _slice_source(doc: DocumentState, decl: object) -> str | None:
    """Return the original source lines that produced ``decl``."""
    span = _decl_line_span(doc, decl)
    if span is None:
        return None
    start_line, end_line = span
    lines = doc.source.splitlines()
    while end_line - 1 > start_line and not lines[end_line - 2].strip():
        end_line -= 1
    return "\n".join(lines[start_line - 1 : end_line - 1])


def _name_position(doc: DocumentState, decl: object, name: str) -> tuple[int, int]:
    """0-based ``(line, col)`` of ``name``'s own binding token.

    A plural-name declaration binds several names in one statement, so
    each name's definition target is its own token, located by a
    word-boundary scan of the declaration's source slice. Comment
    lines are skipped since a doc comment above the declaration may
    mention the name. Statements with no source position (appended in
    the REPL) anchor at the declaration's recorded coordinates.
    """
    decl_line = getattr(decl, "line", 0) or 0
    decl_col = getattr(decl, "col", 0) or 0
    span = _decl_line_span(doc, decl)
    if span is None:
        return max(0, decl_line - 1), max(0, decl_col)
    start_line, end_line = span
    lines = doc.source.splitlines()
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])")
    for lineno in range(start_line - 1, min(end_line - 1, len(lines))):
        text = lines[lineno]
        if text.lstrip().startswith("#"):
            continue
        m = pattern.search(text)
        if m is not None:
            return lineno, m.start()
    return max(0, decl_line - 1), max(0, decl_col)


def _statement_symbols(
    doc: DocumentState, statements: tuple[Statement, ...]
) -> list[lsp.DocumentSymbol]:
    """Document symbols for ``statements``, one per bound name.

    A plural-name declaration yields one symbol per name, each
    anchored at that name's own token. ``define`` where-blocks nest
    as children of the enclosing define's symbol.
    """
    out: list[lsp.DocumentSymbol] = []
    for stmt in statements:
        children = _statement_symbol_children(doc, stmt)
        for name in decl_names(stmt):
            line, col = _name_position(doc, stmt, name)
            rng = lsp.Range(
                start=_wire_position(doc.source, line, col),
                end=_wire_position(doc.source, line, col + len(name)),
            )
            out.append(
                lsp.DocumentSymbol(
                    name=name,
                    kind=_symbol_kind(stmt),
                    detail=render_qiec_signature(doc.module, name)
                    if isinstance(stmt, QiecIndexMapDecl)
                    else None,
                    range=rng,
                    selection_range=rng,
                    children=children or None,
                )
            )
    return out


def _experiment_symbols(doc: DocumentState) -> list[lsp.DocumentSymbol]:
    """Place an experiment and its let clauses in the document outline."""
    symbols = []
    for experiment in doc.module.experiments:
        line, col = _name_position(doc, experiment, experiment.name)
        start = _wire_position(doc.source, line, col)
        end = _wire_position(doc.source, line, col + len(experiment.name))
        name_range = lsp.Range(start=start, end=end)
        symbol = lsp.DocumentSymbol(
            name=experiment.name,
            kind=lsp.SymbolKind.Function,
            detail="experiment",
            range=name_range,
            selection_range=name_range,
        )
        symbol.children = [
            _symbol_at(
                doc,
                binding.binder.name,
                binding.binder.line - 1,
                binding.binder.col,
                lsp.SymbolKind.Variable,
                "let",
            )
            for binding in experiment.bindings
        ] or None
        symbols.append(symbol)
    return symbols


def _statement_symbol_children(
    doc: DocumentState, statement: Statement
) -> list[lsp.DocumentSymbol]:
    """Return nested declarations exposed by one top-level symbol."""

    if isinstance(statement, DefineDecl):
        return _statement_symbols(doc, statement.where)
    if isinstance(statement, QiecComputationDecl):
        return _body_symbols(doc, statement.name)
    if isinstance(statement, ProgramDecl):
        return _program_step_symbols(doc, statement)
    members: tuple[object, ...] = ()
    kind = lsp.SymbolKind.Variable
    if isinstance(statement, QiecIndexDecl):
        members = statement.constructors
        kind = lsp.SymbolKind.EnumMember
    elif isinstance(statement, QiecIndexMapDecl):
        members = statement.clauses
        kind = lsp.SymbolKind.EnumMember
    elif isinstance(statement, DeductionDecl | DeductionSignatureDecl):
        members = statement.item_constructors
        kind = lsp.SymbolKind.Constructor
    elif isinstance(statement, QiecFamilyDecl):
        members = statement.constructors
        kind = lsp.SymbolKind.Constructor
    elif isinstance(statement, QiecEffectDecl):
        members = statement.operations
        kind = lsp.SymbolKind.Method
    elif isinstance(statement, QiecHandlerDecl):
        members = statement.clauses
        kind = lsp.SymbolKind.Method

    out: list[lsp.DocumentSymbol] = []
    for member in members:
        name = getattr(member, "name", None) or getattr(member, "operation", None)
        if isinstance(member, QiecHandlerReturnClause):
            name = "return"
        if isinstance(member, QiecIndexMapClause):
            name = member.constructor
        if not isinstance(name, str):
            continue
        line, col = _name_position(doc, member, name)
        rng = lsp.Range(
            start=_wire_position(doc.source, line, col),
            end=_wire_position(doc.source, line, col + len(name)),
        )
        out.append(
            lsp.DocumentSymbol(
                name=name,
                kind=kind,
                range=rng,
                selection_range=rng,
            )
        )
    if isinstance(statement, QiecHandlerDecl):
        # A clause's binders and the calls its body makes nest under the
        # clause that introduces them.
        nested = _body_symbols(doc, statement.name)
        for clause_symbol, clause in zip(out, statement.clauses):
            first = clause_symbol.range.start.line
            following = [
                other.range.start.line
                for other in out
                if other.range.start.line > first
            ]
            last = min(following) if following else None
            children = [
                symbol
                for symbol in nested
                if symbol.range.start.line >= first
                and (last is None or symbol.range.start.line < last)
            ]
            clause_symbol.children = children or None
            del clause
    return out


def _symbol_at(
    doc: DocumentState,
    name: str,
    line: int,
    col: int,
    kind: lsp.SymbolKind,
    detail: str | None = None,
) -> lsp.DocumentSymbol:
    """A document symbol anchored at one identifier.

    Parameters
    ----------
    name : str
        The symbol's name.
    line : int
        The 0-based line of the identifier.
    col : int
        The 0-based column of the identifier.
    kind : lsp.SymbolKind
        The symbol kind.
    detail : str | None
        A detail string, shown beside the name.

    Returns
    -------
    lsp.DocumentSymbol
        The symbol, its range the identifier's own.
    """
    lines = doc.source.split("\n")
    if line < len(lines):
        col = len(lines[line].encode("utf-8")[:col].decode("utf-8", errors="ignore"))
    rng = lsp.Range(
        start=_wire_position(doc.source, line, col),
        end=_wire_position(doc.source, line, col + len(name)),
    )
    return lsp.DocumentSymbol(
        name=name, kind=kind, range=rng, selection_range=rng, detail=detail
    )


def _body_symbols(doc: DocumentState, owner: str) -> list[lsp.DocumentSymbol]:
    """The symbols nested in a computation: its binders and its calls.

    Parameters
    ----------
    doc : DocumentState
        The document.
    owner : str
        The computation's name.

    Returns
    -------
    list[lsp.DocumentSymbol]
        One symbol per lexical binder (a let, a scoped instance, a
        branch binder) and one per call site, in source order.
    """
    out: list[tuple[int, int, lsp.DocumentSymbol]] = []
    for binding in qiec_local_bindings(doc.module):
        if getattr(binding.owner, "name", None) != owner:
            continue
        line = max(0, getattr(binding.declaration, "line", 1) - 1)
        col = getattr(binding.declaration, "col", 0)
        kind = (
            lsp.SymbolKind.Object
            if binding.kind == "scoped-instance"
            else lsp.SymbolKind.Variable
        )
        out.append(
            (line, col, _symbol_at(doc, binding.name, line, col, kind, binding.kind))
        )
    for site in call_sites(doc.module):
        if site.owner != owner:
            continue
        line = max(0, site.line - 1)
        detail = "recursive call" if site.callee == owner else "call"
        out.append(
            (
                line,
                site.col,
                _symbol_at(
                    doc, site.callee, line, site.col, lsp.SymbolKind.Function, detail
                ),
            )
        )
    return [symbol for _, _, symbol in sorted(out, key=lambda item: (item[0], item[1]))]


def _program_step_symbols(
    doc: DocumentState, program: ProgramDecl
) -> list[lsp.DocumentSymbol]:
    """The symbols nested in a program: the names its steps bind.

    Parameters
    ----------
    doc : DocumentState
        The document.
    program : ProgramDecl
        The program.

    Returns
    -------
    list[lsp.DocumentSymbol]
        One symbol per step, named by the variable it binds and
        detailed by its kind, a call step detailed by its callee; a
        marginalize block's scope nests under its own symbol.
    """

    def steps(items: tuple[object, ...]) -> list[lsp.DocumentSymbol]:
        """The symbols of one step sequence.

        Parameters
        ----------
        items : tuple[object, ...]
            The steps.

        Returns
        -------
        list[lsp.DocumentSymbol]
            Their symbols in order.
        """
        out: list[lsp.DocumentSymbol] = []
        for step in items:
            names = getattr(step, "vars", None) or (
                (getattr(step, "name", None),) if getattr(step, "name", None) else ()
            )
            names = tuple(name for name in names if isinstance(name, str))
            if not names:
                continue
            line = max(0, getattr(step, "line", 1) - 1)
            col = getattr(step, "col", 0)
            kind_name = type(step).__name__.removesuffix("Step").lower()
            detail = kind_name
            if isinstance(step, CallStep):
                detail = f"call {step.call.callee}"
            symbol = _symbol_at(
                doc, ", ".join(names), line, col, lsp.SymbolKind.Variable, detail
            )
            scope = getattr(step, "scope", None)
            if isinstance(scope, tuple) and scope:
                symbol.children = steps(scope) or None
            out.append(symbol)
        return out

    return steps(program.draws)


def _renameable_declaration(
    doc: DocumentState, name: str, position: lsp.Position
) -> object | None:
    """The declaration a rename at a position would rename, if any.

    Parameters
    ----------
    doc : DocumentState
        The document.
    name : str
        The identifier at the position.
    position : lsp.Position
        The position.

    Returns
    -------
    object | None
        The declaration the identifier resolves to when it is declared
        in this document: a top-level declaration, a signature member,
        or a lexical binder. ``None`` for a keyword, a prelude name, or
        a name the document does not declare, none of which a rename
        may touch.
    """
    if prelude_effect(name) is not None:
        return None
    return doc.find_decl(name, line=position.line, col=position.character)


def _find_references(
    doc: DocumentState,
    name: str,
    *,
    line: int | None = None,
    col: int | None = None,
) -> Iterator[lsp.Location]:
    """Locate references that resolve to the selected declaration identity.

    Merely matching text conflates branch locals, static binders, and repeated
    operation names. Resolve every occurrence at its own lexical position and
    retain it only when it names the exact selected AST declaration.
    """

    selected = doc.find_decl(name, line=line, col=col)
    if selected is None:
        return
    selected_identity = _declaration_identity(selected, name)
    labels = _binding_tokens(doc.source).labels
    for lineno, source_text in enumerate(doc.source.splitlines()):
        start = 0
        while True:
            idx = source_text.find(name, start)
            if idx == -1:
                break
            # Word-boundary check.
            left_ok = idx == 0 or not (
                source_text[idx - 1].isalnum() or source_text[idx - 1] == "_"
            )
            right_ok = idx + len(name) == len(source_text) or not (
                source_text[idx + len(name)].isalnum()
                or source_text[idx + len(name)] == "_"
            )
            is_label = _byte_offset(
                doc.source, lineno, idx
            ) in labels or doc.is_member_at(lineno, idx)
            resolved = (
                doc.find_decl(name, line=lineno, col=idx)
                if left_ok and right_ok and not is_label
                else None
            )
            if (
                resolved is not None
                and _declaration_identity(resolved, name) == selected_identity
            ):
                yield lsp.Location(
                    uri=doc.uri,
                    range=lsp.Range(
                        start=_wire_position(doc.source, lineno, idx),
                        end=_wire_position(doc.source, lineno, idx + len(name)),
                    ),
                )
            start = idx + len(name)


def _spliced_binding_at(
    doc: DocumentState, name: str, *, line: int | None, col: int | None
) -> tuple[SpliceDecl, QiecBinding | None] | None:
    """Find a local generated declaration at an authored reference.

    Parameters
    ----------
    doc
        The checked document containing the reference and the splice.
    name
        The name under the cursor.
    line, col
        The zero-based source position, in Python string columns.

    Returns
    -------
    tuple[SpliceDecl, QiecBinding | None] or None
        The splice and the generated binding. A checked computation's
        origin can locate its splice without a generated binding.
    """
    if line is None or col is None:
        return None
    spelling = doc.qualified_name_at_position(line, col) or name
    binding = qiec_binding_map(doc.module, generated=doc.generated_declarations).get(
        spelling
    )
    provenance = binding.provenance if binding is not None else None
    if provenance is not None:
        splice = doc.splice_at(provenance.site_line, provenance.site_col)
    else:
        binding = None
        splice = doc.find_computation_splice(spelling)
    if splice is None:
        return None
    try:
        names = file_names(parse_tree(doc.source))
    except ParseError:
        return None
    offset = _byte_offset(doc.source, line, col)
    if any(
        token.role == "reference"
        and not token.local
        and token.text in (name, spelling)
        and token.start <= offset <= token.end
        for token in names.occurrences
    ):
        return splice, binding
    return None


class _BindingTokens(dx.Model):
    """The option keys and binding puns of a document, by byte offset.

    Attributes
    ----------
    labels : frozenset[int]
        The start of every option key and of every label of a binding
        written ``label = value``: a name that refers to nothing in scope.
    puns : frozenset[int]
        The start of every pun ``[W]`` of the bindings of an ``apply``
        step, a program draw, or a call: a label that is also a reference.
    """

    labels: frozenset[int] = frozenset()
    puns: frozenset[int] = frozenset()


def _binding_tokens(source: str) -> _BindingTokens:
    """Read a document's option keys and binding puns off its name analysis.

    Parameters
    ----------
    source : str
        The document.

    Returns
    -------
    _BindingTokens
        The offsets; none when the document does not parse, where no name
        of it resolves either.
    """
    try:
        names = file_names(parse_tree(source))
    except ParseError:
        return _BindingTokens()
    return _BindingTokens(
        labels=frozenset(
            item.start
            for item in names.occurrences
            if item.role == "label"
            and (item.parent_kind, item.field) == ("option_entry", "key")
        ),
        puns=frozenset(item.start for item in names.occurrences if item.pun),
    )


def _byte_offset(source: str, line: int, column: int) -> int:
    """The byte offset of a 0-based line and character column.

    Parameters
    ----------
    source : str
        The document.
    line : int
        The 0-based line.
    column : int
        The 0-based character column within the line.

    Returns
    -------
    int
        The offset in the document's UTF-8 encoding.
    """
    lines = source.split("\n")
    before = sum(len(text.encode("utf-8")) + 1 for text in lines[:line])
    text = lines[line] if line < len(lines) else ""
    return before + len(text[:column].encode("utf-8"))


def _declaration_identity(declaration: object, name: str) -> tuple[object, ...]:
    """Return a stable source identity despite Didactic's defensive copies."""

    return (
        type(declaration),
        name,
        getattr(declaration, "line", 0),
        getattr(declaration, "col", 0),
    )


def _qiec_local_signature(local: object, doc: DocumentState) -> str:
    """Render one lexical QIEC binder for hover and completion details."""

    name = str(getattr(local, "name", ""))
    if isinstance(local, ProgramParam):
        return _emit_program_param(local)
    if isinstance(local, QiecBinder):
        return _emit_qiec_binder(local)
    if isinstance(local, QiecValueParameter):
        return f"{name} : {_emit_qiec_type(local.type_expr)}"
    if isinstance(local, QiecLocalBinding):
        type_name = (
            _emit_qiec_type(local.type_expr)
            if local.type_expr is not None
            else doc.inferred_experiment_type(local) or "(inferred)"
        )
        return f"{name} : {type_name}"
    if isinstance(local, QiecTypeName):
        return f"{name} : (branch static)"
    raise TypeError(f"unsupported QIEC local {type(local).__name__}")


def _qiec_local_completion_items(
    doc: DocumentState,
    prefix: str,
    *,
    line: int,
    col: int,
) -> list[lsp.CompletionItem]:
    """Return position-visible QIEC locals, with shadowing de-duplicated."""

    if any(separator in prefix for separator in (".", ":")):
        return []
    locals_by_name: dict[str, object] = {}
    for local in doc.visible_qiec_locals(line=line, col=col):
        name = getattr(local, "name", None)
        if isinstance(name, str):
            locals_by_name[name] = local
    return [
        lsp.CompletionItem(
            label=name,
            kind=(
                lsp.CompletionItemKind.TypeParameter
                if isinstance(local, QiecBinder | QiecTypeName)
                or (
                    isinstance(local, ProgramParam)
                    and not isinstance(local, ScalarParam)
                )
                else lsp.CompletionItemKind.Variable
            ),
            detail=_qiec_local_signature(local, doc),
        )
        for name, local in locals_by_name.items()
        if name.startswith(prefix)
    ]


def _model_operation_completion_items(
    source: str, line: int, character: int
) -> list[lsp.CompletionItem]:
    """Offer contextual operation words while a model binding is incomplete."""
    lines = source.splitlines()
    if line >= len(lines):
        return []
    binder = re.fullmatch(
        r"[ \t]+let[ \t]+[^=<>]+<-[ \t]*(?P<word>[a-z]*)",
        lines[line][:character],
    )
    if binder is None:
        return []
    owner = next(
        (text for text in reversed(lines[:line]) if re.match(r"^[A-Za-z_]", text)),
        "",
    )
    if not re.match(r"program[ \t]+", owner):
        return []
    return [
        lsp.CompletionItem(label=operation, kind=lsp.CompletionItemKind.Keyword)
        for operation in MODEL_BIND_OPERATIONS
        if operation.startswith(binder["word"])
    ]


def _prefix_at(source: str, line: int, character: int) -> str:
    lines = source.splitlines()
    if line >= len(lines):
        return ""
    text = lines[line][:character]
    i = len(text)
    while i > 0 and (text[i - 1].isalnum() or text[i - 1] in "_:."):
        i -= 1
    return text[i:]


def _symbol_kind(stmt: Statement) -> lsp.SymbolKind:
    """Classify a top-level decl as a Class / Struct / Function symbol.

    For a `ObjectDecl`, peek at the initializer's inner expression
    to distinguish discrete objects (``Class``) from continuous spaces
    (``Struct``). Unwrapped or aliased forms default to ``Class``.
    A `DefineDecl` binds a morphism-valued expression, so it
    classifies as ``Function`` alongside `MorphismDecl`.
    """
    if isinstance(stmt, ObjectDecl):
        init: TypeInitializer = stmt.init
        if isinstance(init, TypeFromExpr) and isinstance(
            init.expr,
            ContinuousConstructor,
        ):
            return lsp.SymbolKind.Struct
        return lsp.SymbolKind.Class
    if isinstance(stmt, (MorphismDecl, DefineDecl)):
        return lsp.SymbolKind.Function
    if isinstance(stmt, (QiecIndexDecl, QiecFamilyDecl)):
        return lsp.SymbolKind.Class
    if isinstance(stmt, QiecEffectDecl):
        return lsp.SymbolKind.Interface
    if isinstance(stmt, QiecEffectInstanceDecl):
        return lsp.SymbolKind.Object
    if isinstance(
        stmt,
        QiecRelationDecl
        | QiecRelationComposeDecl
        | QiecRelationTransformDecl
        | QiecStringGraphDecl,
    ):
        return lsp.SymbolKind.Struct
    if isinstance(
        stmt,
        QiecHandlerDecl
        | QiecIndexMapDecl
        | QiecComputationDecl
        | QiecInterpretationDecl
        | QiecRelationScoreDecl
        | QiecStringGraphScoreDecl,
    ):
        return lsp.SymbolKind.Function
    return lsp.SymbolKind.Variable


def _completion_kind(kind: str) -> lsp.CompletionItemKind:
    return {
        "command": lsp.CompletionItemKind.Operator,
        "env": lsp.CompletionItemKind.Variable,
        "keyword": lsp.CompletionItemKind.Keyword,
        "type": lsp.CompletionItemKind.Class,
        "function": lsp.CompletionItemKind.Function,
        "option": lsp.CompletionItemKind.Property,
        "namespace": lsp.CompletionItemKind.Module,
        "path": lsp.CompletionItemKind.File,
    }.get(kind, lsp.CompletionItemKind.Text)


__all__ = ["build_server", "SERVER_NAME", "SERVER_VERSION"]
