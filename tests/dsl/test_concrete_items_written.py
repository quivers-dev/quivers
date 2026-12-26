"""A refusal names every item as the source at the refused use writes it.

The flat program names a declaration of any module but the root by its
module's display and its name (``main.Numbers:Item``), a spelling no
source writes. Module elaboration records how each region's scope writes
the items and modules it reaches, and every reporter writes a refusal's
names through the record of the refused line: bare where the region
declares the item or brings it in by an import list or an open, through
an import's alias or path, a module binding, or a module parameter
otherwise. The rule is one for abstract and concrete items, and the
module system's own diagnostics follow it too.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli.check import check_file
from quivers.dsl import loads
from quivers.dsl.ast_nodes.module import ScopeSpelling, Spellings, WrittenName
from quivers.dsl.modules.elaborate import written_item, written_text
from quivers.dsl.modules.errors import ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

NUMBERS = """\
export family Item : Type
    constructor Num : Int -> Item
"""

CONCRETE = """\
module Numbers
    export family Item : Type
        constructor Num : Int -> Item

define f(x : Numbers.Item) : Int !{} =
    return x
"""

OWN = """\
module Numbers
    export family Item : Type
        constructor Num : Int -> Item
    export define f(x : Item) : Int !{} =
        return x
"""

FUNCTOR = """\
signature Shape
    family T : Type

module Wrap(S : Shape)
    export family Box : Type
        constructor Put : Int -> Box
    export define f(x : Box) : Int !{} =
        return x

module Ints
    export family T : Type
        constructor Some : Int -> T

module W = Wrap(Ints)
"""

NESTED = """\
module Outer
    export family Item : Type
        constructor Num : Int -> Item
    module Inner
        export family Item : Type
            constructor Other : Int -> Item
        export define f(x : Outer.Item) : Int !{} =
            return x
"""

BOUND = """\
signature Shape
    family T : Type

module Wrap(S : Shape)
    export family Box : Type
        constructor Put : Int -> Box

module Ints
    export family T : Type
        constructor Some : Int -> T

module W = Wrap(Ints)

define f(x : W.Box) : Int !{} =
    return x
"""

IMPORTS = {
    "alias": ("import lib.numbers as N\n", "N.Item", "N.Item"),
    "path": ("import lib.numbers\n", "lib.numbers.Item", "lib.numbers.Item"),
    "open": ("import lib.numbers\nopen lib.numbers\n", "Item", "Item"),
    "list": ("import lib.numbers (Item)\n", "Item", "Item"),
    "hiding": ("import lib.numbers hiding (Num)\n", "Item", "Item"),
}


def _refusal(source: str, modules: dict[str, str] | None = None) -> QiecDiagnosticError:
    """The QIEC refusal compiling a source raises.

    Parameters
    ----------
    source : str
        The root module.
    modules : dict[str, str] | None
        Imported modules' sources by path.

    Returns
    -------
    QiecDiagnosticError
        The refusal.
    """
    with pytest.raises(QiecDiagnosticError) as caught:
        loads(source, modules=modules)
    return caught.value


@pytest.mark.parametrize(
    ("source", "written"),
    [
        (CONCRETE, "Numbers.Item"),
        (OWN, "Item"),
        (FUNCTOR, "Box"),
        (NESTED, "Outer.Item"),
        (BOUND, "W.Box"),
    ],
    ids=["root use", "own module", "functor body", "shadowed", "named application"],
)
def test_a_concrete_item_is_written_as_its_use_site_reaches_it(
    source: str, written: str
) -> None:
    refusal = _refusal(source)
    assert refusal.code == "qiec-type"
    assert refusal.message == f"computation body returns {written}, expected Int"


@pytest.mark.parametrize(
    ("header", "annotation", "written"), IMPORTS.values(), ids=list(IMPORTS)
)
def test_an_imported_item_is_written_as_the_import_brings_it_in(
    header: str, annotation: str, written: str
) -> None:
    source = f"{header}\ndefine f(x : {annotation}) : Int !{{}} =\n    return x\n"
    refusal = _refusal(source, {"lib.numbers": NUMBERS})
    assert refusal.message == f"computation body returns {written}, expected Int"


def test_the_checker_writes_an_imported_item_and_states_its_location_once(
    tmp_path: Path,
) -> None:
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib" / "numbers.qvr").write_text(NUMBERS)
    root = tmp_path / "alias.qvr"
    root.write_text(
        "import lib.numbers as N\n\ndefine f(x : N.Item) : Int !{} =\n    return x\n"
    )
    (diagnostic,) = check_file(root, roots=(tmp_path,))
    assert (diagnostic.line, diagnostic.code) == (3, "qiec-type")
    assert diagnostic.message == "computation body returns N.Item, expected Int"


def test_the_checker_writes_a_nested_module_item_from_its_own_module(
    tmp_path: Path,
) -> None:
    root = tmp_path / "own.qvr"
    root.write_text(OWN)
    (diagnostic,) = check_file(root)
    assert (diagnostic.line, diagnostic.col) == (4, 11)
    assert diagnostic.message == "computation body returns Item, expected Int"


def test_two_applications_in_a_body_are_written_by_their_bindings() -> None:
    source = """\
instance store : Param

signature S
    family T : Type

signature Boxed
    family Box : Type
    define wrap(x : Int) : Box !{}

module Wrap(A : S) : Boxed
    export define weight() : Real !{store} =
        perform store.get[Real]("w")
    export family Box : Type
        constructor Wrapped : Int -> Box
    export define wrap(x : Int) : Box !{} =
        return Wrapped(x)

module Use(A : S)
    module X = Wrap(A)
    module Y = Wrap(A)
    export define same(n : Int) : Y.Box !{} =
        X.wrap(n)
"""
    assert _refusal(source).message == "computation body returns X.Box, expected Y.Box"


SHARING = """\
signature Machine
    alphabet Input

module Symbols
    export object Input : {a, b}

module Other
    export object Input : {a, b}

module Run(M : Machine with alphabet Input = Symbols.Input)
    export define size() : Int !{} =
        return 1

module R = Run(Other)
"""


def test_a_sharing_constraint_names_its_items_as_the_application_writes_them() -> None:
    with pytest.raises(ModuleError) as caught:
        loads(SHARING)
    assert caught.value.code == "sharing-mismatch"
    message = caught.value.diagnostic.message
    assert "`with alphabet Input = Symbols.Input` does not hold" in message
    assert "since Input of Other is Other.Input" in message
    assert ":" not in message.split("does not hold")[0].split("`with")[1]


COVERAGE = """\
module Colors
    export family Color : Type
        constructor Red : Color
        constructor Green : Color

define name(c : Colors.Color) : Int !{} =
    case c
        Colors.Red =>
            return 1
"""


def test_a_coverage_witness_names_its_constructor_as_the_use_site_does() -> None:
    refusal = _refusal(COVERAGE)
    assert refusal.code == "qiec-coverage"
    assert "no branch matches Colors.Green" in refusal.message


IMPORTED_BODY = """\
export signature S
    define n() : Int !{}

export family Law : Type
    constructor A : Law
    constructor B : Law

export module Make(P : S)
    export define is_a(x : Law) : Bool !{} =
        case x
            A =>
                return true
"""
"""A functor whose body misses a constructor, at line 10 of its module."""


def test_the_checker_places_a_refusal_in_an_imported_functor_body_once(
    tmp_path: Path,
) -> None:
    (tmp_path / "lib.qvr").write_text(IMPORTED_BODY)
    root = tmp_path / "root.qvr"
    # The root is longer than the imported module's refused line, so moving
    # the refusal a second time would place it in the root.
    root.write_text(
        "import lib as L\n\n"
        + "\n".join(f"define f{n}() : Int !{{}} =\n    return {n}\n" for n in range(8))
        + "\nmodule Arg : L.S\n    export define n() : Int !{} =\n        return 0\n"
        "\nmodule I = L.Make(Arg)\n"
    )
    (diagnostic,) = check_file(root, roots=(tmp_path,))
    assert (Path(diagnostic.file).name, diagnostic.line) == ("lib.qvr", 10)
    assert diagnostic.code == "qiec-coverage"
    assert "no branch matches B;" in diagnostic.message


def test_a_codomain_is_written_as_the_program_writes_it() -> None:
    refusal = _refusal(
        "import lib as L\n\nobject Line : Real 1\n\n"
        "program p(x : Real) : Line -> L.Opt[L.Opt[Real]]\n"
        "    let v = L.Some(x)\n    return v\n",
        {
            "lib": "export family Opt[t : Type] : Type\n"
            "    constructor No : Opt[t]\n    constructor Some : t -> Opt[t]\n"
        },
    )
    assert refusal.code == "qiec-program"
    assert "of type L.Opt[Real] at its codomain `L.Opt[L.Opt[Real]]`" in refusal.message


def test_a_type_name_that_names_nothing_keeps_its_reason_written() -> None:
    refusal = _refusal(
        "import lib as L\n\nobject Line : Real 1\n\n"
        "program p(x : Real) : Line -> L.Vec[L.Item]\n    return x\n",
        {
            "lib": "export family Item : Type\n    constructor I : Item\n"
            "export family Vec[n : Nat] : Type = Real[Fin n]\n"
        },
    )
    assert "names no type: unknown index 'L.Item'" in refusal.message
    assert "lib:" not in refusal.message


def test_a_name_quoted_in_a_message_is_written_as_the_use_site_reaches_it() -> None:
    lib = "export define twice(x : Int) : Int !{} =\n    return x + x\n"
    refusal = _refusal(
        "import lib as L\n\ndefine f() : Int !{} =\n    let y <- L.twice(1, 2)\n"
        "    return y\n",
        {"lib": lib},
    )
    assert refusal.code == "qiec-call-arity"
    assert "'L.twice'" in refusal.message
    assert "lib:" not in str(refusal)


def test_only_a_recorded_flat_name_is_rewritten_in_a_message() -> None:
    inner = ScopeSpelling(
        first_line=1,
        last_line=9,
        items=(WrittenName(flat="main.M:T", written="T"),),
        modules=(WrittenName(flat="main.M", written=""),),
    )
    spellings = Spellings(scopes=(inner,))
    text = "'main.M:T' and main.M:T2, x:T, in main.M:T: none"

    def spell(name: str) -> str:
        return written_item(name, inner)

    assert written_text(text, spell, spellings) == (
        "'T' and main.M:T2, x:T, in T: none"
    )
    assert written_text(text, written_item, spellings).startswith("'M.T' and main.M:T2")
    assert written_text(text, spell, None) == text
