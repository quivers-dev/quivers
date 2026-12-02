"""Families with tensor fields: quoted, read back, and derived over.

A field of type ``Real[Fin 3]``, ``Real[World]``, or ``Int[Fin 2, World]``
is described as ``TypeTensor`` over ``TypeFin`` and named axes, and a
declaration generated from the description reads back to the same checked
type, so its alpha hash is the original's; a tensor type written as a class
argument, ``Real[Fin 3]`` or ``(Int * Int)[World]``, is quoted and read
back the same way. Equality is derived entrywise;
classes without a tensor instance are refused naming the field.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec.content_hash import alpha_hash
from quivers.qiec.declarations import ConstructorDecl
from quivers.qiec.module import QiecModule

from tests.dsl.meta._support import as_int, compile_source, run

BOX = """index World = Here | There

family Box : Type deriving (Eq, Copy)
    constructor Cell : Real[Fin 3] -> Box
    constructor Table : Real[World] -> Box
    constructor Grid : Int[Fin 2, World] -> Box

meta define Copy(d : Desc, instances : Seq[String]) : Seq[SynDecl] !{} =
    case d
        Desc(_, parameters, indices, constructors) =>
            let copied <- copy_constructors(constructors)
            return SeqCons(DeclFamily("Copied", parameters, indices, copied), SeqNil)

meta define copy_constructors(constructors : Seq[CtorDesc]) : Seq[SynConstructor] !{} =
    case constructors
        SeqNil =>
            return SeqNil
        SeqCons(CtorDesc(name, telescope, fields, _, _), tail) =>
            let types <- field_types(fields)
            let rest <- copy_constructors(tail)
            return SeqCons(ConstructorSig("Copied" + name, telescope, types, TypeName("Copied")), rest)

meta define field_types(fields : Seq[FieldDesc]) : Seq[SynType] !{} =
    case fields
        SeqNil =>
            return SeqNil
        SeqCons(FieldDesc(_, t, _), tail) =>
            let rest <- field_types(tail)
            return SeqCons(t, rest)

define same_cells(a : Real[Fin 3], b : Real[Fin 3]) : Bool !{} =
    let x = (Cell(a) : Box)
    let y = (Cell(b) : Box)
    let same <- Box.eq(x, y)
    return same

define same_grids(a : Int[Fin 2, World], b : Int[Fin 2, World]) : Bool !{} =
    let x = (Grid(a) : Box)
    let y = (Grid(b) : Box)
    let same <- Box.eq(x, y)
    return same
"""


@pytest.fixture(scope="module")
def module() -> QiecModule:
    return compile_source(BOX)


def _constructor(module: QiecModule, name: str) -> ConstructorDecl:
    return next(item for item in module.constructors if item.name == name)


@pytest.mark.parametrize("name", ["Cell", "Table", "Grid"])
def test_a_copied_tensor_field_reads_back_to_the_same_type(
    module: QiecModule, name: str
) -> None:
    original = _constructor(module, name)
    copied = _constructor(module, "Copied" + name)
    assert [alpha_hash(field.type) for field in copied.fields] == [
        alpha_hash(field.type) for field in original.fields
    ]


TAGGED = """index World = Here | There

family Unit2 : Type deriving (Tag[Real[Fin 3]], Tag2[(Int * Int)[World]])
    constructor U : Unit2

meta define Tag(d : Desc, instances : Seq[String], t : SynType) : Seq[SynDecl] !{} =
    let body = CompReturn(ValueInt(0))
    let parameters = SeqCons(Param("x", t), SeqNil)
    return SeqCons(DeclComputation("tagged", SeqNil, parameters, TypeName("Int"), RowClosed(SeqNil), body), SeqNil)

meta define Tag2(d : Desc, instances : Seq[String], t : SynType) : Seq[SynDecl] !{} =
    let body = CompReturn(ValueInt(0))
    let parameters = SeqCons(Param("x", t), SeqNil)
    return SeqCons(DeclComputation("tagged2", SeqNil, parameters, TypeName("Int"), RowClosed(SeqNil), body), SeqNil)

define plain(x : Real[Fin 3]) : Int !{} =
    return 0

define plain2(x : (Int * Int)[World]) : Int !{} =
    return 0
"""


@pytest.mark.parametrize(
    ("quoted", "written"), [("tagged", "plain"), ("tagged2", "plain2")]
)
def test_a_quoted_tensor_type_argument_reads_back_to_the_written_type(
    quoted: str, written: str
) -> None:
    module = compile_source(TAGGED)
    types = {
        item.name: item.parameters[0].type
        for item in module.computations
        if item.name in {quoted, written}
    }
    assert alpha_hash(types[quoted]) == alpha_hash(types[written])


def test_entrywise_equality_is_derived_for_tensor_fields(module: QiecModule) -> None:
    one = torch.tensor([1.0, 2.0, 3.0])
    assert bool(run(module, "same_cells", one, one.clone()))
    assert not bool(run(module, "same_cells", one, torch.tensor([1.0, 2.0, 4.0])))
    grid = torch.tensor([[1, 2], [3, 4]])
    assert bool(run(module, "same_grids", grid, grid.clone()))
    assert not bool(run(module, "same_grids", grid, torch.tensor([[1, 2], [3, 5]])))


@pytest.mark.parametrize("cls", ["Show", "Hash", "Ord"])
def test_classes_without_a_tensor_instance_are_refused(cls: str) -> None:
    source = BOX.replace("deriving (Eq, Copy)", f"deriving ({cls})")
    with pytest.raises(QiecDiagnosticError, match="a tensor type has no instances"):
        compile_source(source)


def test_a_tensor_of_family_entries_has_no_derived_equality() -> None:
    source = (
        "index World = Here | There\n\n"
        "family Mark : Type\n    constructor Tick : Mark\n\n"
        "family Board : Type deriving (Eq)\n"
        "    constructor Board : (Mark)[World] -> Board\n"
    )
    with pytest.raises(QiecDiagnosticError, match="no primitive equality"):
        compile_source(source)


QUOTED_TENSORS = """index World = Here | There

meta define gen() : Seq[SynDecl] !{} =
    let ty = ([| Real[World] |] : SynType)
    let pairs = ([| (Int * Int)[Fin 2] |] : SynType)
    let total = ([| sum over w : World. t[w] |] : SynValue)
    let scaled = ([| for w : World. t[w] * 2.0 |] : SynValue)
    let first = ([| p[0] |] : SynValue)
    let real = TypeName("Real")
    let int_pair = TypeProduct(SeqCons(TypeName("Int"), SeqCons(TypeName("Int"), SeqNil)))
    let one = SeqCons(Param("t", ty), SeqNil)
    let sum_decl = DeclComputation("total", SeqNil, one, real, RowClosed(SeqNil), CompReturn(total))
    let scale_decl = DeclComputation("scaled", SeqNil, one, ty, RowClosed(SeqNil), CompReturn(scaled))
    let first_decl = DeclComputation("first", SeqNil, SeqCons(Param("p", int_pair), SeqNil), TypeName("Int"), RowClosed(SeqNil), CompReturn(first))
    let keep_decl = DeclComputation("keep", SeqNil, SeqCons(Param("q", pairs), SeqNil), TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueInt(0)))
    return SeqCons(sum_decl, SeqCons(scale_decl, SeqCons(first_decl, SeqCons(keep_decl, SeqNil))))

$gen()

define written(q : (Int * Int)[Fin 2]) : Int !{} =
    return 0
"""


def test_code_quotations_quote_tensor_types_reductions_and_tabulations() -> None:
    module = compile_source(QUOTED_TENSORS)
    weights = torch.tensor([0.25, 1.5])
    total = run(module, "total", weights)
    scaled = run(module, "scaled", weights)
    assert isinstance(total, torch.Tensor) and isinstance(scaled, torch.Tensor)
    assert total.item() == pytest.approx(1.75)
    assert scaled.tolist() == [0.5, 3.0]
    assert as_int(run(module, "first", (torch.tensor(7), torch.tensor(8)))) == 7
    types = {
        item.name: item.parameters[0].type
        for item in module.computations
        if item.name in {"keep", "written"}
    }
    assert alpha_hash(types["keep"]) == alpha_hash(types["written"])
