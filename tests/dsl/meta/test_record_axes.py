"""Record and variant types in descriptions, and record and family axes.

A record or variant type is quoted as ``TypeRecord`` or ``TypeVariant``
over its row, from a family's description or a code quotation, and reads
back to the same checked type. A tensor field may range over a record
type or a nullary family, declared before or after the family, as well as
over an index sort: its copy reads back to the same type, and equality is
derived over it entrywise.
"""

from __future__ import annotations

import pytest
import torch

from quivers.qiec.content_hash import alpha_hash
from quivers.qiec.declarations import ConstructorDecl
from quivers.qiec.module import QiecModule

from tests.dsl.meta._support import compile_source, run
from tests.dsl.meta.test_tensor_fields import BOX


def _constructor(module: QiecModule, name: str) -> ConstructorDecl:
    return next(item for item in module.constructors if item.name == name)


AXES = {
    "record": "record World {linguist : Bool, knows : Bool}\n\n",
    "nullary family": "",
}
"""How each kind of named axis declares `World`, before the families."""

FAMILY_WORLD = """

family World : Type
    constructor Here : World
    constructor There : World
"""
"""A nullary family `World`, declared after the families that range over it."""


@pytest.mark.parametrize("axis", sorted(AXES))
@pytest.mark.parametrize("name", ["Table", "Grid"])
def test_a_tensor_over_a_record_or_family_axis_reads_back(axis: str, name: str) -> None:
    source = BOX.replace("index World = Here | There\n\n", AXES[axis])
    if axis == "nullary family":
        source += FAMILY_WORLD
    module = compile_source(source)
    original = _constructor(module, name)
    copied = _constructor(module, "Copied" + name)
    assert [alpha_hash(field.type) for field in copied.fields] == [
        alpha_hash(field.type) for field in original.fields
    ]
    # ``Grid`` holds ``Int[Fin 2, World]``, laid out in written order: two
    # positions of four worlds for the record, two of two for the family.
    # The record's entries are the (world, position) table transposed, so a
    # layout with the world axis first is refused as not inhabiting the type.
    grid = (
        torch.tensor([[1, 2], [3, 4]])
        if axis == "nullary family"
        else torch.arange(8).reshape(4, 2).T.contiguous()
    )
    assert bool(run(module, "same_grids", grid, grid.clone()))
    assert not bool(run(module, "same_grids", grid, grid + 1))


ROWS = """meta define gen() : Seq[SynDecl] !{} =
    let record = ([| {linguist : Bool, knows : Bool} |] : SynType)
    let variant = ([| <yes, no : Int> |] : SynType)
    let one = SeqCons(Param("r", record), SeqNil)
    let other = SeqCons(Param("v", variant), SeqNil)
    let r_decl = DeclComputation("quoted_record", SeqNil, one, TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueInt(0)))
    let v_decl = DeclComputation("quoted_variant", SeqNil, other, TypeName("Int"), RowClosed(SeqNil), CompReturn(ValueInt(0)))
    return SeqCons(r_decl, SeqCons(v_decl, SeqNil))

$gen()

define written_record(r : {knows : Bool, linguist : Bool}) : Int !{} =
    return 0

define written_variant(v : <yes, no : Int>) : Int !{} =
    return 0
"""


@pytest.mark.parametrize(
    ("quoted", "written"),
    [("quoted_record", "written_record"), ("quoted_variant", "written_variant")],
)
def test_a_quoted_record_or_variant_type_reads_back_to_the_written_type(
    quoted: str, written: str
) -> None:
    module = compile_source(ROWS)
    types = {
        item.name: item.parameters[0].type
        for item in module.computations
        if item.name in {quoted, written}
    }
    assert alpha_hash(types[quoted]) == alpha_hash(types[written])
