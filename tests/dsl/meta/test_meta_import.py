"""`meta import`: a module available to the meta phase and not at run time.

A module is meta-only when the root reaches it only through meta imports;
the filler of a hole no module imports is not reached at all and is
run-time code, checked against its hole's signature like any filler.
"""

from __future__ import annotations

import pytest

from quivers.dsl import check_module_language, loads
from quivers.dsl.modules import (
    MappingLoader,
    ModuleGraph,
    ModuleSource,
    SourceModule,
    interpret,
    load_graph,
    meta_only_modules,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec

from tests.dsl.meta._support import as_int

HELPERS = {
    "tools.arith": """export define double(x : Int) : Int !{} =
    let y <- tools.base.twice(x)
    return y
""",
    "tools.base": """export define twice(x : Int) : Int !{} =
    return x + x
""",
}

HELPERS["tools.arith"] = "import tools.base\n\n" + HELPERS["tools.arith"]

META_USE = """meta import tools.arith

meta define quad(x : Int) : Int !{} =
    let y <- tools.arith.double(x)
    let z <- tools.arith.double(y)
    return z

static assert quad(3) == 12

define uses(x : Int) : Int !{} =
    return x + 1
"""


def test_meta_imported_code_runs_in_the_meta_phase_only() -> None:
    program = loads(META_USE, modules=HELPERS)
    assert program.qiec is not None
    names = {item.name for item in program.qiec.computations}
    assert "uses" in names
    assert not any(
        "double" in name or "twice" in name or name == "quad" for name in names
    )


def test_a_false_assertion_over_meta_imported_code_fails() -> None:
    with pytest.raises(
        QiecDiagnosticError, match="quad\\(3\\) == 13 evaluated to false"
    ):
        loads(META_USE.replace("== 12", "== 13"), modules=HELPERS)


def test_run_time_code_cannot_use_a_meta_imported_name() -> None:
    source = """meta import tools.arith

define uses(x : Int) : Int !{} =
    let y <- tools.arith.double(x)
    return y
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source, modules=HELPERS)
    error = raised.value
    assert error.code == "qiec-phase"
    assert error.line == 4
    assert "'double' of module tools.arith is reached only through a meta import" in (
        error.message
    )


def test_an_ordinary_import_keeps_a_module_at_run_time() -> None:
    source = """import tools.arith

define uses(x : Int) : Int !{} =
    let y <- tools.arith.double(x)
    return y
"""
    program = loads(source, modules=HELPERS)
    assert as_int(program.run("uses", 5).value) == 10


def test_custom_deriving_uses_each_imported_module_private_handler() -> None:
    template = """family Carrier : Type
    constructor Unit : Carrier

meta define Verify(d : Desc, instances : Seq[String]) : Seq[SynDecl] !{} =
    let result : SynDecl = DeclComputation("{answer}", SeqNil, SeqNil, TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueInt({value})))
    return SeqCons(result, SeqNil)

{deriving}

export define read() : Int !{} =
    {answer}()
"""
    separate = template.replace("{deriving}", "deriving (Verify) for Carrier")
    attached = template.replace(
        "family Carrier : Type", "family Carrier : Type deriving (Verify)"
    ).replace("{deriving}", "")
    source = """import first as F
import second as S

export define combined() : Int !{} =
    let left <- F.read()
    let right <- S.read()
    return 10 * left + right
"""
    modules = {
        "first": separate.replace("{answer}", "first_answer").replace("{value}", "3"),
        "second": attached.replace("{answer}", "second_answer").replace("{value}", "7"),
    }
    program = loads(source, modules=modules)
    assert as_int(program.run("combined").value) == 37


def test_builtin_deriving_keeps_meta_prelude_name_in_an_import() -> None:
    derived = """define Eq() : Int !{} =
    return 1

family Carrier : Type deriving (Eq)
    constructor Unit : Carrier

export define equal() : Int !{} =
    let same <- Carrier.eq(Unit, Unit)
    if same then
        return 7
    else
        return 0
"""
    source = """import derived as D

export define probe() : Int !{} =
    D.equal()
"""
    program = loads(source, modules={"derived": derived})
    assert as_int(program.run("probe").value) == 7


def test_builtin_deriving_ignores_ambiguous_runtime_imports() -> None:
    source = """import first as F
import second as S
open F
open S

family Carrier : Type deriving (Eq)
    constructor Unit : Carrier

export define probe() : Int !{} =
    let same <- Carrier.eq(Unit, Unit)
    if same then
        return 7
    else
        return 0
"""
    provider = """export define Eq() : Int !{} =
    return 1
"""
    program = loads(source, modules={"first": provider, "second": provider})
    assert as_int(program.run("probe").value) == 7


MARKER = """export define Marker(d : Desc, instances : Seq[String]) : Seq[SynDecl] !{} =
    let test : SynDecl = DeclComputation("marked", SeqNil, SeqNil, TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueInt(5)))
    return SeqCons(test, SeqNil)
"""


@pytest.mark.parametrize(
    ("header", "spelling"),
    [
        ("meta import tools.marker (Marker)", "Marker"),
        ("meta import tools.marker as K", "K.Marker"),
    ],
    ids=["selected", "qualified"],
)
def test_an_imported_module_derives_with_a_meta_imported_handler(
    header: str, spelling: str
) -> None:
    derived = f"""{header}

family Tree : Type
    constructor Leaf : Tree

deriving ({spelling}) for Tree

export define read() : Int !{{}} =
    marked()
"""
    source = """import derived as D

export define probe() : Int !{} =
    D.read()
"""
    program = loads(source, modules={"derived": derived, "tools.marker": MARKER})
    assert as_int(program.run("probe").value) == 5


@pytest.mark.parametrize(
    "handler", [MARKER, MARKER.replace("export define", "export meta define")]
)
def test_a_meta_imported_module_serves_its_computations_and_meta_declarations(
    handler: str,
) -> None:
    source = """meta import tools.marker (Marker)

family Tree : Type
    constructor Leaf : Tree

deriving (Marker) for Tree

define probe() : Int !{} =
    marked()
"""
    program = loads(source, modules={"tools.marker": handler})
    assert as_int(program.run("probe").value) == 5
    assert program.qiec is not None
    assert not any("Marker" in item.name for item in program.qiec.computations)


def test_an_unknown_class_in_an_imported_module_is_refused_by_its_spelling() -> None:
    derived = """family Tree : Type
    constructor Leaf : Tree

deriving (Missing) for Tree

export define one() : Int !{} =
    return 1
"""
    source = """import derived as D

export define probe() : Int !{} =
    D.one()
"""
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source, modules={"derived": derived})
    assert raised.value.code == "qiec-meta"
    assert raised.value.message == "no meta computation is named 'Missing'"


SIGNATURES = """export signature WorldModel
    define weight(n : Int) : Real !{}

hole Worlds : WorldModel
"""

WORLD = """export define weight(n : Int) : Real !{} =
    return 1.0
"""


def _graph(root: str) -> ModuleGraph:
    source = ModuleSource(
        identity=SourceModule(path=("main",)), label="main.qvr", text=root
    )
    return load_graph(
        source, MappingLoader({"sigs": SIGNATURES, "worlds.boolean": WORLD})
    )


FILLER = SourceModule(path=("worlds", "boolean"))


def test_the_filler_of_a_hole_no_module_imports_is_run_time_code() -> None:
    root = """import sigs

link Worlds = worlds.boolean

define main() : Int !{} =
    return 1
"""
    graph = _graph(root)
    assert meta_only_modules(graph) == frozenset()
    flat = interpret(graph)
    check_module_language(flat)
    module = lower_qvr_to_qiec(flat.module, module_name="main", file_path="main.qvr")
    assert any(item.name.endswith("weight") for item in module.computations)


def test_the_filler_of_a_meta_imported_hole_serves_the_meta_phase() -> None:
    root = """import sigs
meta import Worlds

link Worlds = worlds.boolean

define main() : Int !{} =
    return 1
"""
    assert meta_only_modules(_graph(root)) == frozenset({FILLER})


def test_the_filler_of_an_imported_hole_is_run_time_code() -> None:
    root = """import sigs
import Worlds
meta import Worlds

link Worlds = worlds.boolean

define main() : Real !{} =
    let w <- Worlds.weight(1)
    return w
"""
    assert meta_only_modules(_graph(root)) == frozenset()
