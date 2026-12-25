"""Structure terms: an exact, alpha-normalized encoding the runtime is built from."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes import ObjectDecl, ProgramDecl, TypeFromExpr
from quivers.dsl.ast_nodes.objects import DiscreteConstructor
from quivers.dsl.compiler import Compiler
from quivers.dsl import CompileError
from quivers.dsl.structure_terms import (
    STRUCTURE_STATEMENT_TYPES,
    StructureEncodingError,
    StructureLayer,
    _ROLES,
    _record_classes,
    decode_structures,
    module_structure_layer,
    split_statement,
    structure_layer,
    structured_module,
)
from quivers.incremental import migration_gate
from quivers.incremental.identity import check_source
from quivers.qiec.structures import (
    StructureDecl,
    TermBinder,
    TermName,
    TermNode,
    TermRef,
    TermText,
    walk_term,
)
from quivers.transpile.plan import _core_source

ROOT = Path(__file__).resolve().parents[2]

CORPUS = (
    "docs/examples/source",
    "docs/examples/qiec",
    "docs/tutorials/qvr/source",
    "tests/benchmarks/models",
    "tests/transpile/fixtures",
    "regression.qvr",
)

GRAMMAR = """\
object Term : FinSet 16

deduction PCFG : Term -> Term [start=S, depth=4]
    atoms S, NP, VP, span
    rule s_np_vp : span(I, K, NP), span(K, J, VP) |- span(I, J, S) #[learnable]
"""

PROGRAM = """\
object Obs, Rows : FinSet 4

object Values : Real 1

program p : Obs -> Values
    let theta <- sample Normal(loc=0.0, scale=1.0)
    let eta = theta * x
    observe y : Rows <- Normal(loc=eta, scale=1.0)
    return theta

export p
"""


def corpus_files() -> list[Path]:
    """Every checked-in QVR source of the corpus.

    Returns
    -------
    list[Path]
        The files, sorted within each root.
    """
    return list(migration_gate.corpus_files(str(ROOT / root) for root in CORPUS))


def test_every_corpus_root_holds_sources() -> None:
    """A root that moves away is an error and not a smaller corpus."""
    for root in CORPUS:
        assert migration_gate.corpus_files([str(ROOT / root)]), root


@pytest.mark.parametrize(
    "path", corpus_files(), ids=lambda path: str(path.relative_to(ROOT))
)
def test_every_corpus_structure_statement_decodes_to_itself(path: Path) -> None:
    """Every source of the corpus parses, and its structures are exact.

    Parameters
    ----------
    path : Path
        The source.
    """
    module = parse(path.read_text())
    layer = structure_layer(module, module_name=path.stem)
    expected = tuple(
        single
        for statement in module.statements
        if isinstance(statement, STRUCTURE_STATEMENT_TYPES)
        for single in split_statement(statement)
    )
    assert decode_structures(layer) == expected


def test_a_statement_declaring_several_names_declares_each() -> None:
    layer = structure_layer(parse(PROGRAM), module_name="m")
    objects = [item for item in layer.structures if item.kind == "object"]
    assert [item.name for item in objects] == ["Obs", "Rows", "Values"]
    program = next(item for item in layer.structures if item.kind == "program")
    references = {
        item.target for item in walk_term(program.term) if isinstance(item, TermRef)
    }
    assert references == {item.id for item in objects}
    decoded = decode_structures(layer)
    assert [type(item) for item in decoded[:2]] == [ObjectDecl, ObjectDecl]
    assert [item.names for item in decoded[:2]] == [("Obs",), ("Rows",)]


def test_names_take_their_roles() -> None:
    layer = structure_layer(parse(GRAMMAR + PROGRAM), module_name="m")
    deduction = next(item for item in layer.structures if item.kind == "deduction")
    binders = {
        item.spelling
        for item in walk_term(deduction.term)
        if isinstance(item, TermBinder)
    }
    assert binders >= {"S", "NP", "VP", "span", "s_np_vp"}
    bound = {
        item.spelling
        for item in walk_term(deduction.term)
        if isinstance(item, TermName) and item.bound
    }
    assert bound >= {"S", "NP", "VP", "span", "I", "J", "K"}
    texts = {
        item.value for item in walk_term(deduction.term) if isinstance(item, TermText)
    }
    assert {"learnable"} <= texts
    assert not {"I", "J", "K", "S"} & texts
    program = next(item for item in layer.structures if item.kind == "program")
    names = {
        item.spelling for item in walk_term(program.term) if isinstance(item, TermName)
    }
    assert {"theta", "eta", "x"} <= names
    program_texts = {
        item.value for item in walk_term(program.term) if isinstance(item, TermText)
    }
    assert "Normal" in program_texts
    assert "x" not in program_texts


def test_the_role_table_names_existing_fields() -> None:
    records = _record_classes()
    for head, roles in _ROLES.items():
        assert head in records, head
        for field in roles:
            assert field in records[head].__field_specs__, (head, field)


def test_decoding_refuses_an_unknown_form_or_an_unnamed_reference() -> None:
    layer = structure_layer(parse(PROGRAM), module_name="m")
    first = layer.structures[0]
    unknown = first.with_(term=TermNode(head="NoSuchRecord"))
    with pytest.raises(StructureEncodingError, match="unknown record form"):
        decode_structures(layer.with_(structures=(unknown,)))
    program = next(item for item in layer.structures if item.kind == "program")
    with pytest.raises(StructureEncodingError, match="has no name"):
        decode_structures(StructureLayer(structures=(program,), names={}))


def test_a_layer_must_record_the_module_it_rebuilds() -> None:
    module = parse(PROGRAM)
    layer = structure_layer(module, module_name="m")
    with pytest.raises(StructureEncodingError, match="does not record"):
        structured_module(module, layer.with_(structures=layer.structures[1:]))
    with pytest.raises(StructureEncodingError, match="more statements"):
        structured_module(
            module, layer.with_(structures=(*layer.structures, layer.structures[0]))
        )


def test_the_checked_core_records_the_compiled_structures() -> None:
    module = check_source(PROGRAM.encode(), module_name="m", file_path="m.qvr")
    compiler = Compiler(parse(PROGRAM), module_name="m", file_path="m.qvr")
    compiler.compile()
    assert compiler.qiec_module is not None
    assert compiler.qiec_module.structures == module.structures
    assert {item.kind for item in module.structures} == {"object", "program", "export"}


def test_the_compiler_refuses_a_core_that_differs_from_its_structures() -> None:
    compiler = Compiler(parse(PROGRAM), module_name="m", file_path="m.qvr")
    other = check_source(
        PROGRAM.replace("FinSet 4", "FinSet 5").encode(),
        module_name="m",
        file_path="m.qvr",
    )
    compiler._qiec_module = other
    with pytest.raises(CompileError, match="differ from the checked module"):
        compiler.compile()


def test_a_plan_reads_its_structures_from_the_checked_core() -> None:
    source = parse(PROGRAM)
    core = check_source(
        PROGRAM.replace("FinSet 4", "FinSet 7").encode(),
        module_name="m",
        file_path="m.qvr",
    )
    read = _core_source(core, source)
    sizes = {
        item.init.expr.args
        for item in read.statements
        if isinstance(item, ObjectDecl)
        and isinstance(item.init, TypeFromExpr)
        and isinstance(item.init.expr, DiscreteConstructor)
    }
    assert sizes == {("7",)}
    program = next(item for item in read.statements if isinstance(item, ProgramDecl))
    assert program == next(
        item
        for item in decode_structures(module_structure_layer(core))
        if isinstance(item, ProgramDecl)
    )


def test_structure_identities_derive_from_kind_name_and_occurrence() -> None:
    layer = structure_layer(parse(PROGRAM), module_name="m")
    for item in layer.structures:
        assert isinstance(item, StructureDecl)
    exports = [item for item in layer.structures if item.kind == "export"]
    assert [(item.name, item.order) for item in exports] == [("0", 0)]
