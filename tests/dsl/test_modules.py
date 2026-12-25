"""Files as modules: imports, opens, visibility, re-exports, and the flat program.

Each test builds a small module graph in memory (or on disk) and checks
what static interpretation does with it: which names resolve, to which
declaration, what the resolver refuses and where, and that the compiled
flat program computes what the single-file program computes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import didactic.api as dx
import pytest

from quivers.cli.check import check_file
from quivers.cli.doc import main as doc_main
from quivers.cli.repl_session import ReplSession
from quivers.dsl import (
    CompileError,
    Compiler,
    QiecDiagnosticError,
    load,
    loads,
    lower_flat_to_qiec,
    parse,
)
from quivers.dsl.modules import (
    MappingLoader,
    ModuleError,
    SourceModule,
    interpret_file,
    interpret_module,
    interpret_source,
    source_module,
)
from quivers.dsl.ast_nodes import LetExprMethodCall, LetExprVar, Module
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_lowering import declared_families, lower_qvr_to_qiec
from quivers.qiec import entry_points, invoke_entry

ARITH = """\
#! Doubles its argument.
export define double(x : Real) : Real !{} =
    return x + x

define secret(x : Real) : Real !{} =
    return x * 3.0

export define quad(x : Real) : Real !{} =
    let y <- double(x)
    let z <- double(y)
    return z

export define shift(x : Real) : Real !{} =
    return x + 1.0
"""

SCALE = """\
export define double(x : Real) : Real !{} =
    return x * 2.0

export define halve(x : Real) : Real !{} =
    return x / 2.0
"""


def _value(program, name: str, *arguments: float) -> float:
    run = invoke_entry(program.qiec, name, arguments)
    return float(run.value)


def _refusal(source: str, modules: dict[str, str]) -> ModuleError:
    with pytest.raises(ModuleError) as caught:
        interpret_source(source, loader=MappingLoader(modules))
    return caught.value


# ---------------------------------------------------------------------------
# what resolves, and to what
# ---------------------------------------------------------------------------


def test_aliased_import_reaches_public_names_by_qualified_path() -> None:
    program = loads(
        "import arith.basic as A\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- A.quad(x)\n"
        "    return y\n",
        modules={"arith.basic": ARITH},
    )
    assert _value(program, "go", 1.5) == pytest.approx(6.0, abs=0.0)


def test_an_alias_keeps_its_computation_when_a_local_shadows_the_module_root() -> None:
    program = loads(
        "import arith.basic as A\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let arith = x + 1.0\n"
        "    let y <- A.quad(arith)\n"
        "    return y\n",
        modules={"arith.basic": ARITH},
    )
    assert _value(program, "go", 1.5) == 10.0


def test_unaliased_import_reaches_names_by_full_path() -> None:
    program = loads(
        "import arith.basic\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- arith.basic.double(x)\n"
        "    return y\n",
        modules={"arith.basic": ARITH},
    )
    assert _value(program, "go", 2.0) == pytest.approx(4.0, abs=0.0)


def test_selection_and_hiding_bring_names_into_unqualified_scope() -> None:
    selected = loads(
        "import arith.basic (quad)\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- quad(x)\n"
        "    return y\n",
        modules={"arith.basic": ARITH},
    )
    assert _value(selected, "go", 1.0) == pytest.approx(4.0, abs=0.0)
    hidden = loads(
        "import arith.basic hiding (shift)\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- double(x)\n"
        "    return y\n",
        modules={"arith.basic": ARITH},
    )
    assert _value(hidden, "go", 1.0) == pytest.approx(2.0, abs=0.0)


def test_open_brings_an_imported_module_into_unqualified_scope() -> None:
    program = loads(
        "import arith.basic as A\nopen A\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- shift(x)\n"
        "    let z <- A.double(y)\n"
        "    return z\n",
        modules={"arith.basic": ARITH},
    )
    assert _value(program, "go", 1.0) == pytest.approx(4.0, abs=0.0)


def test_own_declaration_shadows_an_opened_name() -> None:
    program = loads(
        "import arith.basic as A\nopen A\n\n"
        "define double(x : Real) : Real !{} =\n"
        "    return x * 10.0\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- double(x)\n"
        "    return y\n",
        modules={"arith.basic": ARITH},
    )
    assert _value(program, "go", 1.0) == pytest.approx(10.0, abs=0.0)


def test_a_local_binder_shadows_an_opened_name() -> None:
    flat = interpret_source(
        "import arith.basic as A\nopen A\n\n"
        "define go(shift : Real) : Real !{} =\n"
        "    let y <- double(shift)\n"
        "    return y\n",
        loader=MappingLoader({"arith.basic": ARITH}),
    )
    (go,) = [
        item for item in flat.module.statements if getattr(item, "name", "") == "go"
    ]
    text = go.model_dump_json()
    assert '"arith.basic:double"' in text
    assert '"arith.basic:shift"' not in text


def test_imported_declarations_carry_module_qualified_flat_names() -> None:
    flat = interpret_source(
        "import arith.basic as A\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- A.quad(x)\n"
        "    return y\n",
        loader=MappingLoader({"arith.basic": ARITH}),
    )
    names = [getattr(item, "name", None) for item in flat.module.statements]
    assert names == [
        "arith.basic:double",
        "arith.basic:secret",
        "arith.basic:quad",
        "arith.basic:shift",
        "go",
    ]


def test_two_modules_declaring_one_name_never_clash() -> None:
    program = loads(
        "import arith.basic as A\nimport arith.scale as S\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- A.double(x)\n"
        "    let z <- S.double(x)\n"
        "    return y + z\n",
        modules={"arith.basic": ARITH, "arith.scale": SCALE},
    )
    assert _value(program, "go", 3.0) == pytest.approx(12.0, abs=0.0)


def test_a_diamond_reaches_one_declaration_and_does_not_clash() -> None:
    base = "export define unit_of(x : Real) : Real !{} =\n    return x\n"
    left = "export import shapes.base\n"
    right = "export import shapes.base\n"
    loader = MappingLoader(
        {"shapes.base": base, "shapes.left": left, "shapes.right": right}
    )
    flat = interpret_source(
        "import shapes.left as L\nimport shapes.right as R\nopen L\nopen R\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- unit_of(x)\n"
        "    let z <- L.unit_of(y)\n"
        "    let w <- R.unit_of(z)\n"
        "    return w\n",
        loader=loader,
    )
    declared = [getattr(item, "name", None) for item in flat.module.statements]
    assert declared.count("shapes.base:unit_of") == 1
    left_entry = flat.interface(source_module("shapes.left")).get("unit_of")
    right_entry = flat.interface(source_module("shapes.right")).get("unit_of")
    assert left_entry is not None and right_entry is not None
    assert left_entry.origin == right_entry.origin == source_module("shapes.base")
    program = loads(
        "import shapes.left as L\nimport shapes.right as R\nopen L\nopen R\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- unit_of(x)\n"
        "    return y\n",
        modules={"shapes.base": base, "shapes.left": left, "shapes.right": right},
    )
    assert _value(program, "go", 7.0) == pytest.approx(7.0, abs=0.0)


def test_a_reexported_name_keeps_its_origin_through_an_export_by_name() -> None:
    facade = "import arith.basic (double)\nexport double\n"
    flat = interpret_source(
        "import arith.facade as F\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- F.double(x)\n"
        "    return y\n",
        loader=MappingLoader({"arith.basic": ARITH, "arith.facade": facade}),
    )
    entry = flat.interface(source_module("arith.facade")).get("double")
    assert entry is not None
    assert entry.origin == source_module("arith.basic")
    assert "arith.basic:double" in flat.module.model_dump_json()


def test_generated_declarations_are_qualified_through_their_module() -> None:
    grammar = """\
object Term : FinSet 16

export deduction AB : Term -> Term [start=S, depth=6]
    atoms S, NP, N, Fwd, Bwd, span, the, dog, runs
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    lexicon
        "the" : Fwd(NP, N) = the
        "dog" : N = dog
        "runs" : Bwd(S, NP) = runs

export define same(item : AB.Item) : Bool !{} =
    return item == item
"""
    program = loads(
        "import grammars.ab as G\n\n"
        "define check(item : G.AB.Item) : Bool !{} =\n"
        "    let first <- G.same(item)\n"
        "    let second = item == item\n"
        "    return first && second\n",
        modules={"grammars.ab": grammar},
    )
    names = {point.name for point in entry_points(program.qiec)}
    assert {
        "grammars.ab:AB.$eq",
        "grammars.ab:AB.run",
        "grammars.ab:same",
        "check",
    } <= names
    families = {family.name for family in program.qiec.families}
    assert "grammars.ab:AB.Item" in families


def test_imported_rules_keep_their_private_and_qualified_guards(tmp_path: Path) -> None:
    (tmp_path / "predicates.qvr").write_text("""\
export define same_width(i : Int, j : Int) : Bool !{} =
    return j - i == 1
""")
    (tmp_path / "core.qvr").write_text("""\
import predicates as P

export deduction signature Core
    atoms span, A, B, C, S, letter
    rule base : span(I, J, A) |- span(I, J, B) #[guard=permit]
    rule next : span(I, J, B) |- span(I, J, C) #[guard=P.same_width]

define permit(i : Int, j : Int) : Bool !{} =
    return j - i == 1
""")
    client = tmp_path / "client.qvr"
    client.write_text("""\
import core as G
import std.semiring

object Token : FinSet 2
object Result : Real 1

deduction D[W = std.semiring.LogProb] : Token -> Token [start=S]
    extends G.Core
    rule finish : span(I, J, C) |- span(I, J, S)
    rule blocked : span(I, J, A) |- span(I, J, S) #[guard=permit]
    lexicon
        "x" : A = letter

define permit(i : Int, j : Int) : Bool !{} =
    return false

define count(rows : D.Proofs) : Real !{} =
    case rows
        D.proof_end =>
            return 0.0
        D.proof_entry[i, j, c](proof, weight, tail) =>
            let rest <- count(tail)
            return rest + 1.0

program count_proofs : Token -> Result
    let proofs = parse_proofs(D, sentence, 2)
    let observed <- count(proofs)
    return observed

export count_proofs
""")
    errors = [item for item in check_file(client) if item.severity == "error"]
    assert errors == []
    assert (
        float(load(client).run("count_proofs", data={"sentence": ("x",)}).value) == 1.0
    )


def test_root_only_source_compiles_as_before() -> None:
    program = loads(
        "define double(x : Real) : Real !{} =\n    return x + x\n",
    )
    assert _value(program, "double", 4.0) == pytest.approx(8.0, abs=0.0)
    assert {point.name for point in entry_points(program.qiec)} == {"double"}


# ---------------------------------------------------------------------------
# what the resolver refuses
# ---------------------------------------------------------------------------


def test_unknown_qualified_name_is_refused_with_a_near_miss() -> None:
    error = _refusal(
        "import arith.basic as A\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- A.dobule(x)\n"
        "    return y\n",
        {"arith.basic": ARITH},
    )
    assert error.code == "name-unknown"
    assert error.diagnostic.suggestions == ("double",)
    assert (error.diagnostic.location.line, error.diagnostic.location.column) == (4, 15)
    assert "module arith.basic exports no 'dobule'" in str(error)


def test_unknown_selected_name_and_unknown_module_are_refused_with_near_misses() -> (
    None
):
    selected = _refusal("import arith.basic (qaud)\n", {"arith.basic": ARITH})
    assert selected.code == "name-unknown"
    assert selected.diagnostic.suggestions == ("quad",)
    assert (selected.diagnostic.location.line, selected.diagnostic.location.column) == (
        1,
        20,
    )
    module = _refusal("import arith.basci\n", {"arith.basic": ARITH})
    assert module.code == "module-unknown"
    # The transposition ranks first (similarity 0.91); std.basis meets the
    # 0.6 cutoff exactly, its last component one transposition and one
    # letter from "basci".
    assert module.diagnostic.suggestions == ("arith.basic", "std.basis")
    assert (module.diagnostic.location.line, module.diagnostic.location.column) == (
        1,
        7,
    )


def test_a_private_name_used_from_another_module_is_refused() -> None:
    qualified = _refusal(
        "import arith.basic as A\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- A.secret(x)\n"
        "    return y\n",
        {"arith.basic": ARITH},
    )
    assert qualified.code == "name-private"
    assert "'secret' is private to module arith.basic" in str(qualified)
    assert (
        qualified.diagnostic.location.line,
        qualified.diagnostic.location.column,
    ) == (4, 15)
    selected = _refusal("import arith.basic (secret)\n", {"arith.basic": ARITH})
    assert selected.code == "name-private"


def test_a_name_an_import_excludes_is_refused_by_qualified_path() -> None:
    error = _refusal(
        "import arith.basic as A hiding (shift)\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- A.shift(x)\n"
        "    return y\n",
        {"arith.basic": ARITH},
    )
    assert error.code == "name-not-imported"
    assert "not imported by `import arith.basic`" in str(error)


CALCULI = """import std.semiring

object Domain : FinSet 1

export define listed() : Int !{} =
    return 1

export deduction NL[W = std.semiring.Boolean] : Domain -> Domain
    atoms a
    constructor hyp : Item -> Item
    rule start : |- hyp(a)
"""


@pytest.mark.parametrize("form", ["import", "export import"])
def test_a_selection_list_restricts_a_deduction_reached_through_the_alias(
    form: str,
) -> None:
    """A selection list names what the import reaches, through the alias as
    well as unqualified, so a deduction left off it is refused at its
    qualified use, member access included."""
    error = _refusal(
        f"{form} logic.calculi as C (listed)\n\n"
        "define member(x : C.NL.Item) : C.NL.Item !{} =\n"
        "    return C.NL.hyp(x)\n",
        {"logic.calculi": CALCULI},
    )
    assert error.code == "name-not-imported"
    assert (
        "'NL' of module logic.calculi is not imported by `import logic.calculi`"
    ) in str(error)
    location = error.diagnostic.location
    assert (location.line, location.column) == (3, 20)


def test_an_import_cycle_is_refused_with_its_path() -> None:
    loader = MappingLoader(
        {
            "cyc.a": "import cyc.b\n",
            "cyc.b": "import cyc.c\n",
            "cyc.c": "\nimport cyc.a\n",
        }
    )
    with pytest.raises(ModuleError) as caught:
        interpret_source("import cyc.a\n", loader=loader)
    error = caught.value
    assert error.code == "module-cycle"
    assert "import cycle: cyc.a -> cyc.b -> cyc.c -> cyc.a" in str(error)
    assert error.diagnostic.location.file.endswith("cyc.c")
    assert error.diagnostic.location.line == 2
    related = [(item.file.split()[-1], item.line) for item in error.diagnostic.related]
    assert related == [("cyc.a", 1), ("cyc.b", 1), ("cyc.c", 2)]


def test_a_module_importing_itself_is_a_cycle() -> None:
    error = _refusal("import loop.self\n", {"loop.self": "import loop.self\n"})
    assert error.code == "module-cycle"
    assert "loop.self -> loop.self" in str(error)


def test_an_unqualified_name_two_opens_provide_is_ambiguous() -> None:
    error = _refusal(
        "import arith.basic as A\nimport arith.scale as S\nopen A\nopen S\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- double(x)\n"
        "    return y\n",
        {"arith.basic": ARITH, "arith.scale": SCALE},
    )
    assert error.code == "name-ambiguous"
    assert "open A (arith.basic.double)" in str(error)
    assert "open S (arith.scale.double)" in str(error)
    assert (error.diagnostic.location.line, error.diagnostic.location.column) == (7, 13)
    assert [item.line for item in error.diagnostic.related] == [3, 4]


def test_ambiguity_is_resolved_by_hiding_one_source() -> None:
    program = loads(
        "import arith.basic as A\nimport arith.scale as S\n"
        "open A hiding (double)\nopen S\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- double(x)\n"
        "    return y\n",
        modules={"arith.basic": ARITH, "arith.scale": SCALE},
    )
    assert _value(program, "go", 3.0) == pytest.approx(6.0, abs=0.0)


def test_an_open_of_no_imported_module_is_refused() -> None:
    error = _refusal("import arith.basic as A\nopen B\n", {"arith.basic": ARITH})
    assert error.code == "open-unknown"
    assert error.diagnostic.suggestions == ()
    near = _refusal("import arith.basic as Arith\nopen Arth\n", {"arith.basic": ARITH})
    assert near.diagnostic.suggestions == ("Arith",)


def test_an_alias_clashing_with_a_declaration_is_refused() -> None:
    error = _refusal(
        "import arith.basic as go\n\ndefine go(x : Real) : Real !{} =\n    return x\n",
        {"arith.basic": ARITH},
    )
    assert error.code == "module-alias-clash"


def test_exports_are_checked() -> None:
    unknown = _refusal(
        "define compute(x : Real) : Real !{} =\n    return x\n\nexport compte\n", {}
    )
    assert unknown.code == "export-unknown"
    assert unknown.diagnostic.suggestions == ("compute",)
    expression = _refusal(
        "object A : FinSet 2\nmorphism f : A -> A\nmorphism g : A -> A\n\nexport f >> g\n",
        {},
    )
    assert expression.code == "export-expression"
    assert (
        expression.diagnostic.location.line,
        expression.diagnostic.location.column,
    ) == (5, 7)
    clash = _refusal(
        "import arith.basic (double)\nexport import arith.scale\n\nexport double\n",
        {"arith.basic": ARITH, "arith.scale": SCALE},
    )
    assert clash.code == "export-clash"


def test_imports_follow_no_declaration() -> None:
    with pytest.raises(ParseError, match="follows a declaration"):
        interpret_source(
            "define go(x : Real) : Real !{} =\n    return x\n\nimport arith.basic\n",
            loader=MappingLoader({"arith.basic": ARITH}),
        )


def test_a_declaration_name_is_never_qualified() -> None:
    with pytest.raises(ParseError, match="a declaration's name is a single identifier"):
        loads("define a.b(x : Real) : Real !{} =\n    return x\n")


def test_an_unflattened_import_is_refused_by_the_compiler() -> None:
    with pytest.raises(CompileError, match="interpret its module graph"):
        Compiler(parse("import arith.basic\n"))


# ---------------------------------------------------------------------------
# files, roots, and diagnostics
# ---------------------------------------------------------------------------


def _write(root: Path, path: str, text: str) -> Path:
    file = root.joinpath(*path.split("."))
    file = file.with_name(file.name + ".qvr")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text, encoding="utf-8")
    return file


def test_module_paths_follow_the_directory_layout(tmp_path: Path) -> None:
    _write(tmp_path, "arith.basic", ARITH)
    main = _write(
        tmp_path,
        "experiments.run",
        "import arith.basic as A\n\n"
        "export define go(x : Real) : Real !{} =\n"
        "    let y <- A.double(x)\n"
        "    return y\n",
    )
    program = load(main, roots=(tmp_path,))
    assert _value(program, "go", 2.5) == pytest.approx(5.0, abs=0.0)
    by_path = interpret_module("experiments.run", roots=(tmp_path,))
    assert by_path.root == source_module("experiments.run")
    assert by_path.root_interface.names() == ("go",)
    by_file = interpret_file(main, roots=(tmp_path,))
    assert by_file.root == source_module("experiments.run")


def test_a_module_two_roots_provide_is_refused(tmp_path: Path) -> None:
    first, second = tmp_path / "one", tmp_path / "two"
    _write(first, "arith.basic", ARITH)
    _write(second, "arith.basic", SCALE)
    _write(first, "main", "import arith.basic\n")
    with pytest.raises(ModuleError) as caught:
        interpret_module("main", roots=(first, second))
    assert caught.value.code == "module-ambiguous-path"


def test_an_error_in_an_imported_module_names_that_module(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "lib.broken",
        "object A : FinSet 2\n\nexport morphism f : A -> Missing\n",
    )
    main = _write(tmp_path, "main", "import lib.broken as B\n\nobject C : FinSet 3\n")
    flat = interpret_file(main, roots=(tmp_path,))
    location = flat.source_map.locate(flat.source_map.spans[1].first_line + 2)
    assert location is not None
    assert location.file.endswith("broken.qvr") and location.line == 3
    with pytest.raises(CompileError) as caught:
        load(main, roots=(tmp_path,))
    assert "broken.qvr" in str(caught.value)
    assert caught.value.line == 3


def test_the_repl_loads_a_file_with_imports(tmp_path: Path) -> None:
    _write(tmp_path, "arith.basic", ARITH)
    main = _write(
        tmp_path,
        "main",
        "import arith.basic as A\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- A.double(x)\n"
        "    return y\n",
    )
    session = ReplSession()
    assert session.load_file(main).ok
    broken = _write(tmp_path, "broken", "import arith.basic (secret)\n")
    response = session.load_file(broken)
    assert not response.ok
    assert [item.code for item in response.diagnostics] == ["name-private"]


def test_imported_morphisms_compose_in_the_compiled_runtime() -> None:
    library = (
        "export object A : FinSet 3\n"
        "export object B : FinSet 4\n"
        "export morphism f : A -> B\n"
        "export morphism g : B -> A\n"
    )
    program = loads(
        "import lib.maps as M\n\ndefine fg = M.f >> M.g\n\nexport fg\n",
        modules={"lib.maps": library},
    )
    assert program.morphism.domain.name == "lib.maps:A"
    assert program.morphism.codomain.name == "lib.maps:A"
    assert sum(parameter.numel() for parameter in program.parameters()) == 3 * 4 + 4 * 3


def test_a_root_file_need_not_be_importable(tmp_path: Path) -> None:
    _write(tmp_path, "arith.basic", ARITH)
    main = tmp_path / "rsa-model.qvr"
    main.write_text(
        "import arith.basic as A\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- A.double(x)\n"
        "    return y\n",
        encoding="utf-8",
    )
    program = load(main)
    assert _value(program, "go", 1.0) == pytest.approx(2.0, abs=0.0)
    assert interpret_file(main).root == SourceModule(path=("rsa-model",))


def test_qvr_doc_renders_only_the_public_interface(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path, "arith.basic", ARITH)
    _write(tmp_path, "arith.facade", "import arith.basic (double)\nexport double\n")
    status = doc_main(
        argparse.Namespace(
            modules=["arith.basic", "arith.facade"],
            root=[str(tmp_path)],
            format="markdown",
            imports=False,
        )
    )
    assert status == 0
    page = capsys.readouterr().out
    assert "# module arith.basic" in page and "# module arith.facade" in page
    assert "## `double` (computation)" in page
    assert "Doubles its argument." in page
    assert "secret" not in page
    assert "Re-exported from `arith.basic`." in page
    status = doc_main(
        argparse.Namespace(
            modules=["arith.basic"], root=[str(tmp_path)], format="json", imports=False
        )
    )
    (artifact,) = json.loads(capsys.readouterr().out)
    assert [entry["name"] for entry in artifact["entries"]] == [
        "double",
        "quad",
        "shift",
    ]
    unknown = doc_main(
        argparse.Namespace(
            modules=["arith.basci"],
            root=[str(tmp_path)],
            format="markdown",
            imports=False,
        )
    )
    assert unknown == 1
    assert "did you mean 'arith.basic'" in capsys.readouterr().err


SEMIRING_CLIENT = """\
import std.semiring

object Term : FinSet 16
object Weight : Real 1

deduction AB[S = std.semiring.LogProb] : Term -> Term [start=S, depth=6]
    atoms S, NP, N, Fwd, Bwd, span, the, dog, runs
    rule fwd_app : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X) #[learnable]
    rule bwd_app : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X) #[learnable]
    lexicon
        "the" : Fwd(NP, N) = the #[learnable]
        "dog" : N = dog #[learnable]
        "runs" : Bwd(S, NP) = runs #[learnable]

program fit : Term -> Weight
    let chart = parse(AB, sentence)
    score evidence = chart.goal_weight()
    return evidence
"""


@pytest.mark.parametrize("lower", [lower_qvr_to_qiec, declared_families])
def test_lowering_refuses_a_source_whose_imports_are_uninterpreted(lower) -> None:
    with pytest.raises(QiecDiagnosticError) as raised:
        lower(parse(SEMIRING_CLIENT))
    assert raised.value.code == "qiec-module-graph"
    assert (raised.value.line, raised.value.column) == (1, 0)


def test_flat_lowering_sees_the_instances_an_import_supplies() -> None:
    module = lower_flat_to_qiec(interpret_source(SEMIRING_CLIENT))
    names = {computation.name for computation in module.computations}
    assert {"AB.run", "fit"} <= names


def test_flat_lowering_locates_a_diagnostic_in_an_imported_module() -> None:
    flat = interpret_source(
        "import lib\n\ndefine ok() : Unit !{} =\n    return unit\n",
        label="root.qvr",
        loader=MappingLoader(
            {"lib": "\n\nexport define bad() : Real !{} =\n    return unit\n"}
        ),
    )
    with pytest.raises(QiecDiagnosticError) as raised:
        lower_flat_to_qiec(flat, file_path="root.qvr")
    assert raised.value.code == "qiec-type"
    assert raised.value.file != "root.qvr"
    assert "lib" in raised.value.file
    assert raised.value.line == 3


DECODER = """\
syntax LF
    sorts
        Term : object [dim=8]
        Name : data [dim=8, vocab=["dog", "cat"]]
    constructors
        Const : Name -> Term
        App : Term, Term -> Term

encoder C : LF

export decoder D : LF [depth=3]
    body |-> recursive

export loss reconstruction [weight=1.0, on=decoder(D)]
    -D.log_prob(term, C(term))
"""


def _method_calls(module: Module) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    pending: list[dx.Model | tuple] = list(module.statements)
    while pending:
        node = pending.pop()
        if isinstance(node, tuple):
            pending.extend(node)
            continue
        if not isinstance(node, dx.Model):
            continue
        if isinstance(node, LetExprMethodCall) and isinstance(
            node.receiver, LetExprVar
        ):
            found.append((node.receiver.name, node.method))
        pending.extend(getattr(node, name) for name in type(node).__field_specs__)
    return sorted(found)


@pytest.mark.parametrize(
    "read",
    [parse, lambda source: interpret_source(source).module],
    ids=["file", "graph"],
)
def test_a_decoder_method_is_a_method_call_and_its_members_are_names(read) -> None:
    module = read(
        DECODER + "\nobject Code : Real 8\nobject Out : Real 1\n\n"
        "program score_term : Code -> Out\n"
        "    score s = D.log_prob(t, x)\n"
        "    return s\n"
    )
    assert _method_calls(module) == [("D", "log_prob"), ("D", "log_prob")]


def test_an_imported_decoder_method_is_a_method_call_on_its_flat_name() -> None:
    flat = interpret_source(
        "import lf\n\nobject Code : Real 8\nobject Out : Real 1\n\n"
        "program score_term : Code -> Out\n"
        "    score s = lf.D.log_prob(t, x)\n"
        "    return s\n",
        loader=MappingLoader({"lf": DECODER}),
    )
    calls = _method_calls(flat.module)
    assert ("lf:D", "log_prob") in calls
