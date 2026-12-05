"""Position-aware QIEC navigation, completion, and target diagnostics."""

from __future__ import annotations

from pathlib import Path

from lsprotocol import types as lsp

from quivers.dsl import parse

from quivers.lsp.document import DocumentState
from quivers.lsp.server import (
    _experiment_symbols,
    _find_references,
    _format_document,
    _qiec_local_completion_items,
    _render_hover,
    build_server,
)


SOURCE = """\
index Nat = Z | S(Nat)

family Vec[A : Type](n : Nat) : Type
    constructor Nil : Vec[A](Z)
    constructor Cons[m : Nat] : A * Vec[A](m) -> Vec[A](S(m))

effect Reader[T : Type]
    get[X : Type] : X -> T

effect Writer[T : Type]
    get[X : Type] : X -> Unit

instance reader : Reader[Int]
instance writer : Writer[Int]

define head[A : Type, n : Nat](xs : Vec[A](S(n))) : A !{} =
    case xs motive (k : Nat) => A
        Cons[tail_index](head, tail : Vec[A](tail_index)) =>
            return head

define echo[A : Type](head : A) : A !{} =
    return head

define read() : Int !{reader} =
    let value <- perform reader.get[Int](0)
    return value

define write() : Unit !{writer} =
    perform writer.get[Int](0)
    return unit
"""


def _doc(*, target: str | None = None) -> DocumentState:
    document = DocumentState(uri="file:///tmp/qiec-scopes.qvr", target=target)
    document.update(source=SOURCE, version=1)
    assert not [
        diagnostic
        for diagnostic in document.diagnostics
        if not diagnostic.code.startswith("qiec:capability:")
    ]
    return document


def _reference_positions(
    document: DocumentState, name: str, *, line: int, col: int
) -> set[tuple[int, int]]:
    return {
        (location.range.start.line, location.range.start.character)
        for location in _find_references(
            document,
            name,
            line=line,
            col=col,
        )
    }


def test_static_telescope_and_case_binders_resolve_by_position() -> None:
    document = _doc()

    family_parameter = document.find_decl("A", line=4, col=35)
    constructor_static = document.find_decl("m", line=4, col=48)
    effect_parameter = document.find_decl("T", line=7, col=30)
    operation_static = document.find_decl("X", line=7, col=26)
    computation_static = document.find_decl("A", line=16, col=35)
    motive_index = document.find_decl("k", line=16, col=36)
    branch_static = document.find_decl("tail_index", line=17, col=48)
    branch_field = document.find_decl("head", line=18, col=19)

    assert (type(family_parameter).__name__, getattr(family_parameter, "line", 0)) == (
        "QiecTypeBinder",
        3,
    )
    assert (
        type(constructor_static).__name__,
        getattr(constructor_static, "line", 0),
    ) == (
        "QiecIndexBinder",
        5,
    )
    assert (type(effect_parameter).__name__, getattr(effect_parameter, "line", 0)) == (
        "QiecTypeBinder",
        7,
    )
    assert (type(operation_static).__name__, getattr(operation_static, "line", 0)) == (
        "QiecTypeBinder",
        8,
    )
    assert (
        type(computation_static).__name__,
        getattr(computation_static, "line", 0),
    ) == (
        "QiecTypeBinder",
        16,
    )
    assert (type(motive_index).__name__, getattr(motive_index, "line", 0)) == (
        "QiecIndexBinder",
        17,
    )
    assert (type(branch_static).__name__, getattr(branch_static, "line", 0)) == (
        "QiecTypeName",
        18,
    )
    assert (type(branch_field).__name__, getattr(branch_field, "line", 0)) == (
        "QiecLocalBinding",
        18,
    )


def test_local_completion_contains_only_bindings_visible_at_cursor() -> None:
    document = _doc()
    motive = {
        item.label
        for item in _qiec_local_completion_items(document, "", line=16, col=38)
    }
    branch_before_static = {
        item.label
        for item in _qiec_local_completion_items(document, "", line=17, col=11)
    }
    branch_body = {
        item.label
        for item in _qiec_local_completion_items(document, "", line=18, col=23)
    }

    assert {"A", "n", "xs", "k"} <= motive
    assert "tail_index" not in branch_before_static
    assert {"A", "n", "xs", "tail_index", "head", "tail"} <= branch_body
    assert "k" not in branch_body


def test_lsp_completion_feature_exposes_position_visible_locals() -> None:
    server = build_server()
    server.text_document_publish_diagnostics = lambda _params: None  # type: ignore[method-assign]
    uri = "file:///tmp/qiec-completion.qvr"
    server.protocol.fm.features[lsp.TEXT_DOCUMENT_DID_OPEN](
        lsp.DidOpenTextDocumentParams(
            text_document=lsp.TextDocumentItem(
                uri=uri,
                language_id="qvr",
                version=1,
                text=SOURCE,
            )
        )
    )

    completion = server.protocol.fm.features[lsp.TEXT_DOCUMENT_COMPLETION](
        lsp.CompletionParams(
            text_document=lsp.TextDocumentIdentifier(uri=uri),
            position=lsp.Position(line=18, character=12),
        )
    )
    items = {item.label: item for item in completion.items}

    assert {"A", "n", "xs", "tail_index", "head", "tail"} <= items.keys()
    assert items["tail_index"].kind == lsp.CompletionItemKind.TypeParameter
    assert items["head"].kind == lsp.CompletionItemKind.Variable
    assert "k" not in items


def test_model_operation_completions_are_contextual() -> None:
    from quivers.lsp.server import _model_operation_completion_items

    program = "program p : Row -> Real 1\n    let z <- ap"
    computation = "define p() : Real !{} =\n    let z <- ap"
    assert [
        item.label for item in _model_operation_completion_items(program, 1, 15)
    ] == ["apply"]
    assert _model_operation_completion_items(computation, 1, 15) == []


def test_references_preserve_static_local_and_operation_identity() -> None:
    document = _doc()

    family_a = _reference_positions(document, "A", line=4, col=35)
    computation_a = _reference_positions(document, "A", line=16, col=35)
    branch_head = _reference_positions(document, "head", line=18, col=19)
    echo_head = _reference_positions(document, "head", line=21, col=11)
    reader_get = _reference_positions(document, "get", line=7, col=4)
    writer_get = _reference_positions(document, "get", line=10, col=4)

    assert family_a and computation_a and family_a.isdisjoint(computation_a)
    assert branch_head == {(17, 25), (18, 19)}
    assert echo_head == {(20, 22), (21, 11)}
    assert len(reader_get) == 2
    assert len(writer_get) == 2
    assert reader_get.isdisjoint(writer_get)
    assert (7, 4) in reader_get
    assert (10, 4) in writer_get


def test_server_publishes_and_dynamically_refreshes_target_diagnostics() -> None:
    server = build_server()
    published: list[lsp.PublishDiagnosticsParams] = []
    server.text_document_publish_diagnostics = published.append  # type: ignore[method-assign]

    did_open = server.protocol.fm.features[lsp.TEXT_DOCUMENT_DID_OPEN]
    did_open(
        lsp.DidOpenTextDocumentParams(
            text_document=lsp.TextDocumentItem(
                uri="file:///tmp/qiec-scopes.qvr",
                language_id="qvr",
                version=1,
                text=SOURCE,
            )
        )
    )
    assert published[-1].diagnostics == []

    change_configuration = server.protocol.fm.features[
        lsp.WORKSPACE_DID_CHANGE_CONFIGURATION
    ]
    change_configuration(
        lsp.DidChangeConfigurationParams(settings={"qvr": {"transpileTarget": "stan"}})
    )
    capability = [
        diagnostic
        for diagnostic in published[-1].diagnostics
        if str(diagnostic.code).startswith("qiec:capability:")
    ]
    assert capability

    change_configuration(
        lsp.DidChangeConfigurationParams(settings={"qvr": {"transpileTarget": ""}})
    )
    assert not [
        diagnostic
        for diagnostic in published[-1].diagnostics
        if str(diagnostic.code).startswith("qiec:capability:")
    ]


PROGRAM_SOURCE = """\
object Row : FinSet _
object Out : Real 1
program regression(x : Real[Fin Row], y : Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = b * x
    observe y : Row <- Normal(loc=mu, scale=1.0)
    return b
program second(x : Real[Fin Row]) : Row -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = b * x
    observe z : Row <- Normal(loc=mu, scale=1.0)
    return b
export regression
"""


def test_program_runtime_parameters_have_lexical_declaration_identity() -> None:
    document = DocumentState(uri="file:///tmp/program-parameters.qvr")
    document.update(source=PROGRAM_SOURCE, version=1)
    assert document.diagnostics == []
    first = document.find_decl("x", line=4, col=17)
    second = document.find_decl("x", line=9, col=17)
    assert type(first).__name__ == "QiecValueParameter"
    assert getattr(first, "line", 0) == 3
    assert getattr(second, "line", 0) == 8
    assert _reference_positions(document, "x", line=4, col=17) == {(2, 19), (4, 17)}
    assert _reference_positions(document, "x", line=9, col=17) == {(7, 15), (9, 17)}
    # An observed response is a use of the header value, not a second binder.
    response = document.find_decl("y", line=5, col=12)
    assert getattr(response, "line", 0) == 3
    header = PROGRAM_SOURCE.splitlines()[2].index("y :")
    assert _reference_positions(document, "y", line=5, col=12) == {(2, header), (5, 12)}
    implicit = document.find_decl("z", line=10, col=12)
    assert getattr(implicit, "line", 0) == 11
    hover = _render_hover(document, "x", line=4, col=17)
    assert hover is not None
    assert "x : Real[Fin Row]" in hover
    assert "program regression" not in hover
    items = {
        item.label: item
        for item in _qiec_local_completion_items(document, "", line=4, col=17)
    }
    assert items["x"].detail == "x : Real[Fin Row]"
    assert items["y"].kind == lsp.CompletionItemKind.Variable


def test_program_parameter_telescope_visibility_follows_source_order() -> None:
    document = DocumentState(uri="file:///tmp/program-telescope.qvr")
    document.update(
        source="""object One : FinSet 1
object Out : Real 1
program p[n : Nat](x : Real[Fin n]) : One -> Out
    let b <- sample Normal(loc=0.0, scale=1.0)
    let mu = b * x
    return b
export p
""",
        version=1,
    )
    assert document.diagnostics == []
    names_before_x = {
        item.label
        for item in _qiec_local_completion_items(document, "", line=2, col=18)
    }
    assert "n" in names_before_x
    assert "x" not in names_before_x
    items = {
        item.label: item
        for item in _qiec_local_completion_items(document, "", line=4, col=17)
    }
    assert {"n", "x"} <= items.keys()
    assert items["n"].kind == lsp.CompletionItemKind.TypeParameter
    assert items["n"].detail == "n : Nat"


def test_program_static_object_and_runtime_scalar_share_lexical_tools() -> None:
    document = DocumentState(uri="file:///tmp/program-stages.qvr")
    document.update(
        source="""object Out : Real 1
program p[K : FinSet](spread : Real) : K -> Out
    let z : K <- sample Normal(loc=0.0, scale=1.0)
    let scaled = spread * z
    return scaled
""",
        version=1,
    )
    assert document.diagnostics == []
    items = {
        item.label: item
        for item in _qiec_local_completion_items(document, "", line=3, col=25)
    }
    assert items["K"].detail == "K : FinSet"
    assert items["K"].kind == lsp.CompletionItemKind.TypeParameter
    assert items["spread"].detail == "spread : Real"
    assert items["spread"].kind == lsp.CompletionItemKind.Variable
    assert _reference_positions(document, "K", line=2, col=12) == {
        (1, 10),
        (1, 39),
        (2, 12),
    }


def test_observation_weight_option_uses_its_lexical_header_parameter() -> None:
    source = """object Row : FinSet 3
object Out : Real 1
program first(w : Real[Fin Row]) : Row -> Out
    observe y : Row <- Normal(loc=0.0, scale=1.0) [weights=w]
    return y
program second(w : Real) : Row -> Out
    observe y : Row <- Normal(loc=0.0, scale=1.0) [weights=w]
    return y
export first
"""
    document = DocumentState(uri="file:///tmp/weighted-observation.qvr")
    document.update(source=source, version=1)
    use = source.splitlines()[3].rindex("w]")
    second_use = source.splitlines()[6].rindex("w]")
    declaration = document.find_decl("w", line=3, col=use)
    assert type(declaration).__name__ == "QiecValueParameter"
    assert getattr(declaration, "line", 0) == 3
    assert _reference_positions(document, "w", line=3, col=use) == {(2, 14), (3, use)}
    assert _reference_positions(document, "w", line=6, col=second_use) == {
        (5, 15),
        (6, second_use),
    }
    hover = _render_hover(document, "w", line=3, col=use)
    assert hover is not None and "w : Real[Fin Row]" in hover
    items = {
        item.label: item
        for item in _qiec_local_completion_items(document, "", line=3, col=use)
    }
    assert items["w"].detail == "w : Real[Fin Row]"


def test_experiment_let_callee_resolves_to_its_computation() -> None:
    source = """define make_input(a : Real) : {x : Real} !{} =
    return {x = a}

export define echo(x : Real) : Real !{} =
    return x

experiment trial
    program echo
    fix a = 2.0
    let made <- make_input(a)
    let x = made.x
    infer sample
    seed 1
"""
    document = DocumentState(uri="file:///tmp/preparation.qvr")
    document.update(source=source, version=1)
    assert document.diagnostics == []
    assert document.name_at_position(9, 19) == "make_input"
    decl = document.find_decl("make_input", line=9, col=19)
    assert getattr(decl, "line") == 1
    assert (9, 16) in _reference_positions(document, "make_input", line=9, col=19)


def test_experiment_lets_resolve_to_earlier_locals_without_crossing_experiments() -> (
    None
):
    source = """define pack(value : Real) : {centered : Real} !{} =
    return {centered = value}

export define echo(value : Real) : Real !{} =
    return value

experiment trial
    program echo
    let centered : Real = raw - 1.0
    let wrapped <- pack(centered)
    let value = wrapped.centered + centered # centered
    fix raw = 2.0
    infer sample
    seed 1

experiment another
    program echo
    let centered = 3.0
    let value = centered
    infer sample
    seed 1
"""
    document = DocumentState(uri="file:///tmp/experiment-let.qvr")
    document.update(source=source, version=1)
    assert document.diagnostics == []

    raw_use = source.splitlines()[8].index("raw")
    centered_binder = source.splitlines()[8].index("centered")
    call_argument = source.splitlines()[9].index("centered")
    projection_label = source.splitlines()[10].index("centered")
    centered_use = source.splitlines()[10].index("centered", projection_label + 8)
    wrapped_use = source.splitlines()[10].index("wrapped")
    raw_declaration = document.find_qiec_local("raw", line=8, col=raw_use)
    assert raw_declaration is not None and raw_declaration.line == 12
    wrapped_declaration = document.find_qiec_local("wrapped", line=10, col=wrapped_use)
    assert wrapped_declaration is not None and wrapped_declaration.line == 10

    assert _reference_positions(document, "centered", line=9, col=call_argument) == {
        (8, centered_binder),
        (9, call_argument),
        (10, centered_use),
    }
    assert document.find_qiec_local("centered", line=10, col=projection_label) is None
    assert document.find_qiec_local("wrapped", line=17, col=16) is None

    hover = _render_hover(document, "centered", line=9, col=call_argument)
    assert hover is not None and "centered : Real" in hover
    right_hand_side = {
        item.label: item.detail
        for item in _qiec_local_completion_items(
            document, "", line=9, col=call_argument
        )
    }
    assert right_hand_side == {"raw": "raw : (inferred)", "centered": "centered : Real"}
    other = {
        item.label
        for item in _qiec_local_completion_items(document, "", line=17, col=16)
    }
    assert other == {"centered"}


def test_experiment_outline_and_formatting_preserve_both_let_forms() -> None:
    source = """#! One run.
experiment trial
    program echo
    let saved <- make_input(2.0)
    let x= saved.x
    infer sample
    seed 1
"""
    document = DocumentState(uri="file:///tmp/experiment-format.qvr")
    document.update(source=source, version=1)
    assert document.module.experiments
    (symbol,) = _experiment_symbols(document)
    assert symbol.name == "trial"
    assert symbol.range.start == lsp.Position(line=1, character=11)
    assert symbol.children is not None
    assert [child.name for child in symbol.children] == ["saved", "x"]
    edits = _format_document(document)
    assert edits is not None
    (edit,) = edits
    assert "let saved <- make_input(2.0)" in edit.new_text
    assert "let x = saved.x" in edit.new_text
    (experiment,) = parse(edit.new_text).experiments
    assert [binding.binder.name for binding in experiment.bindings] == ["saved", "x"]


def test_experiment_let_types_are_checked_without_reading_inputs(
    tmp_path: Path,
) -> None:
    source = """effect External
    read : Unit -> Real

instance external : External

export define model(x : Real) : Real !{} =
    return x

experiment valid
    program model
    data raw <- "unavailable.json"
    let centered = raw - 1.0
    let x = centered + 3.0
    infer sample
    seed 1

experiment bad_type
    program model
    let x = false
    infer sample
    seed 1

experiment bad_effect
    program model
    let x <- perform external.read()
    infer sample
    seed 1
"""
    document = DocumentState(uri=(tmp_path / "model.qvr").as_uri())
    document.update(source=source, version=1)

    diagnostics = {item.line: item for item in document.diagnostics}
    assert set(diagnostics) == {19, 25}
    assert "Bool" in diagnostics[19].message and "Real" in diagnostics[19].message
    assert "empty effect row" in diagnostics[25].message
    assert {
        item.label: item.detail
        for item in _qiec_local_completion_items(document, "", line=11, col=15)
    }["centered"] == "centered : Real"
    assert not (tmp_path / "unavailable.json").exists()
    assert not (tmp_path / "qvr.experiments.lock").exists()


def test_document_symbols_nest_explicit_deduction_item_constructors() -> None:
    from quivers.lsp.server import _statement_symbols

    doc = DocumentState(uri="file:///tmp/chart-facts.qvr")
    doc.update(
        source="""deduction signature Facts
    atoms at
    constructor marker : Int -> Item
""",
        version=1,
    )
    (signature,) = _statement_symbols(doc, doc.module.statements)
    assert signature.name == "Facts"
    assert signature.children is not None
    (constructor,) = signature.children
    assert constructor.name == "marker"
    assert constructor.kind == lsp.SymbolKind.Constructor
    assert constructor.selection_range.start == lsp.Position(line=2, character=16)
