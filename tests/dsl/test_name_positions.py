"""The name-position table covers the grammar, and scopes bind what they should.

Name resolution reads every identifier token by its grammar position
(`quivers.dsl.parser.scopes`). A position missing from the tables would be
read as a plain reference, so a new grammar rule must be classified; the
first test fails until it is, and names the positions to classify. The
scope tests check that an imported module's local binders are never
renamed to its module-level names, which renaming every spelling would do.
"""

from __future__ import annotations

import json
from pathlib import Path

from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.parser import scopes
from quivers.dsl.parser.core import file_names, parse_tree

NODE_TYPES = (
    Path(__file__).resolve().parents[2] / "grammars" / "qvr" / "src" / "node-types.json"
)


def _identifier_positions() -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    for node in json.loads(NODE_TYPES.read_text(encoding="utf-8")):
        if not node.get("named"):
            continue
        for field, spec in (node.get("fields") or {}).items():
            if any(item["type"] == "identifier" for item in spec["types"]):
                found.add((node["type"], field))
        children = node.get("children")
        if children and any(item["type"] == "identifier" for item in children["types"]):
            found.add((node["type"], "<child>"))
    return found


TABLES: dict[str, set[tuple[str, str]]] = {
    "declaration": set(scopes.DECLARATION_POSITIONS),
    "binder": set(scopes.BINDER_POSITIONS),
    "label": set(scopes.LABEL_POSITIONS),
    "module": set(scopes.MODULE_POSITIONS),
    "value reference": set(scopes.REFERENCE_POSITIONS),
    "reference": set(scopes.OTHER_REFERENCE_POSITIONS),
}


def test_every_identifier_position_is_classified_once() -> None:
    positions = _identifier_positions()
    classified = set().union(*TABLES.values())
    assert sorted(positions - classified) == []
    assert sorted(classified - positions) == []
    for left, left_table in TABLES.items():
        for right, right_table in TABLES.items():
            if left < right:
                assert left_table & right_table == set(), (left, right)


LIB = """\
export define total(x : Real) : Real !{} =
    let total = x + 1.0
    return total

export define scale(scale : Real) : Real !{} =
    return scale * 2.0

define helper(x : Real) : Real !{} =
    return x
"""


def _flat_text(root: str, modules: dict[str, str]) -> str:
    flat = interpret_source(root, loader=MappingLoader(modules))
    # The statements alone: a module's record of how each scope writes a
    # flat name mentions the names too.
    program = flat.module.with_(spellings=None)
    return json.dumps(json.loads(program.model_dump_json()), separators=(",", ":"))


def test_local_binders_of_an_imported_module_keep_their_names() -> None:
    text = _flat_text(
        "import lib as L\n\n"
        "define go(x : Real) : Real !{} =\n"
        "    let y <- L.total(x)\n"
        "    let z <- L.scale(y)\n"
        "    return z\n",
        {"lib": LIB},
    )
    # The declarations are qualified; the let binder `total` and the
    # parameter `scale` keep their names wherever they are in scope.
    assert '"name":"lib:total"' in text
    assert '"name":"lib:scale"' in text
    assert '"name":"lib:total.' not in text
    assert text.count('"lib:scale"') == 2  # the declaration and the call in go
    assert '"total"' in text and '"scale"' in text


def test_a_program_step_binder_scopes_over_later_steps_only() -> None:
    lib = (
        "export object Obs : FinSet 3\n"
        "export morphism prior : Obs -> Obs\n\n"
        "export program draw : Obs -> Obs\n"
        "    let first <- sample prior\n"
        "    let prior <- sample prior\n"
        "    return prior\n"
    )
    text = _flat_text("import lib\n", {"lib": lib})
    # The first draw's morphism is the declaration; after the second step
    # binds `prior`, `return prior` names the local.
    assert text.count('"morphism":"lib:prior"') == 2
    assert '"return_vars":["prior"]' in text


def test_a_bare_pattern_name_binds_unless_it_names_a_constructor() -> None:
    lib = (
        "export family Box : Type\n"
        "    constructor Empty : Box\n"
        "    constructor Full : Int -> Box\n\n"
        "export define unwrap(b : Box) : Int !{} =\n"
        "    case b motive => Int\n"
        "        Empty =>\n"
        "            return 0\n"
        "        Full(value) =>\n"
        "            return value\n"
    )
    text = _flat_text("import lib\n", {"lib": lib})
    assert '"lib:Empty"' in text
    assert '"lib:value"' not in text


def test_a_bound_variables_annotation_names_an_earlier_arguments_label() -> None:
    source = (
        "syntax Typed\n"
        "    sorts\n"
        "        Term : object\n"
        "        Type : object [dim=4]\n"
        "    constructors\n"
        "        Lam : (ty : Type), (x : Term : ty).Term -> Term\n"
    )
    names = file_names(parse_tree(source, "m.qvr"), "m.qvr")
    found = [
        (o.role, o.field, o.local) for o in names.occurrences if o.segments[0] == "ty"
    ]
    assert found == [("binder", "name", False), ("reference", "annotation", True)]
