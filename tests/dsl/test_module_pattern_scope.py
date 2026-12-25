"""Constructor and variable patterns in module and functor bodies."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from textwrap import indent

import pytest

from quivers.dsl import QiecDiagnosticError, lower_flat_to_qiec
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.incremental.identity import IdentityError, check_source
from quivers.incremental.pipeline import ModuleBuild
from quivers.qiec import invoke_entry
from quivers.qiec.module import QiecModule

SHAPES = """\
export family Side : Type
    constructor Left : Side
    constructor Right : Side
"""

LAW = """\
export family Law : Type
    constructor A : Law
    constructor B : Law
    constructor C : Int -> Law

"""

FUNCTOR_ARGUMENT = """\
signature Argument
    define number() : Int !{}

module Arg : Argument
    export define number() : Int !{} =
        return 0

"""


type Build = Callable[[str], QiecModule]


@pytest.fixture(params=["graph", "incremental", "identity"])
def build(request: pytest.FixtureRequest, tmp_path: Path) -> Build:
    """Check the same module as a load, an incremental build and a hash do."""

    def elaborate(source: str) -> QiecModule:
        modules = {"shapes": SHAPES}
        if request.param == "graph":
            flat = interpret_source(source, loader=MappingLoader(modules))
            return lower_flat_to_qiec(flat)
        if request.param == "identity":
            (tmp_path / "shapes.qvr").write_text(SHAPES)
            return check_source(
                source.encode(),
                module_name="main",
                file_path=str(tmp_path / "main.qvr"),
                roots=(tmp_path,),
            )
        pipeline = ModuleBuild(MappingLoader({"main": source, **modules}))
        pipeline.load("main")
        return pipeline.elaborate.get("main")

    return elaborate


def _module(body: str, entry: str, *, opened: bool, applied: bool) -> str:
    imports = "import shapes as S\n" + ("open S\n" if opened else "")
    if applied:
        wrapped = FUNCTOR_ARGUMENT + "module Make(P : Argument)\n"
        wrapped += indent(LAW + body, "    ") + "\nmodule I = Make(Arg)\n"
    else:
        wrapped = "module I\n" + indent(LAW + body, "    ")
    return imports + "\n" + wrapped + "\n" + entry


@pytest.mark.parametrize("opened", [False, True], ids=["qualified", "open"])
@pytest.mark.parametrize("applied", [False, True], ids=["nested", "applied"])
def test_missing_nullary_constructor_is_reported(
    build: Build, opened: bool, applied: bool
) -> None:
    source = _module(
        """\
export define is_a(x : Law) : Bool !{} =
    case x
        C(_) =>
            return false
        A =>
            return true
""",
        """\
define main() : Bool !{} =
    I.is_a(I.B)
""",
        opened=opened,
        applied=applied,
    )
    with pytest.raises(
        (QiecDiagnosticError, IdentityError),
        match=r"\[qiec-coverage\] case is not exhaustive: no branch matches B; ",
    ):
        build(source)


@pytest.mark.parametrize("opened", [False, True], ids=["qualified", "open"])
@pytest.mark.parametrize("applied", [False, True], ids=["nested", "applied"])
def test_repeated_nullary_constructor_in_tuple_pattern(
    build: Build, opened: bool, applied: bool
) -> None:
    source = _module(
        """\
export define both_a(x : Law, y : Law) : Bool !{} =
    case (x, y)
        (A, A) =>
            return true
        _ =>
            return false
""",
        """\
define yes() : Bool !{} =
    I.both_a(I.A, I.A)

define no_first() : Bool !{} =
    I.both_a(I.B, I.A)

define no_second() : Bool !{} =
    I.both_a(I.A, I.B)
""",
        opened=opened,
        applied=applied,
    )
    module = build(source)
    assert invoke_entry(module, "yes", ()).value
    assert not invoke_entry(module, "no_first", ()).value
    assert not invoke_entry(module, "no_second", ()).value


@pytest.mark.parametrize("opened", [False, True], ids=["qualified", "open"])
@pytest.mark.parametrize("applied", [False, True], ids=["nested", "applied"])
def test_consecutive_nullary_constructors_match_distinct_values(
    build: Build, opened: bool, applied: bool
) -> None:
    source = _module(
        """\
export define classify(x : Law) : Int !{} =
    case x
        A =>
            return 1
        B =>
            return 2
        C(payload) =>
            return payload
""",
        """\
define first() : Int !{} =
    I.classify(I.A)

define second() : Int !{} =
    I.classify(I.B)

define third() : Int !{} =
    I.classify(I.C(7))
""",
        opened=opened,
        applied=applied,
    )
    module = build(source)
    assert [
        invoke_entry(module, entry, ()).value for entry in ("first", "second", "third")
    ] == [
        1,
        2,
        7,
    ]


@pytest.mark.parametrize(
    "imports",
    [
        "import shapes as S",
        "import shapes as S (Side, Right)",
        "import shapes as S hiding (Left)",
        "import shapes as S\nopen S (Side, Right)",
        "import shapes as S\nopen S hiding (Left)",
    ],
)
def test_unavailable_constructor_keeps_a_pattern_binding_local(
    build: Build, imports: str
) -> None:
    module = build(
        imports
        + """

module I
    define Left() : Int !{} =
        return 0

    export define value(x : Int) : Int !{} =
        case x
            Left =>
                return Left

define main() : Int !{} =
    I.value(7)
"""
    )
    assert invoke_entry(module, "main", ()).value == 7


def test_open_in_nested_module_makes_imported_constructor_a_pattern(
    build: Build,
) -> None:
    module = build(
        """\
import shapes as S

module I
    open S

    export define left(x : Side) : Bool !{} =
        case x
            Left =>
                return true
            Right =>
                return false

define yes() : Bool !{} =
    I.left(S.Left)

define no() : Bool !{} =
    I.left(S.Right)
"""
    )
    assert invoke_entry(module, "yes", ()).value
    assert not invoke_entry(module, "no", ()).value


def test_sibling_constructor_keeps_a_pattern_binding_local(build: Build) -> None:
    module = build(
        """\
module Shapes
    export family Side : Type
        constructor Left : Side

module I
    define Left() : Int !{} =
        return 0

    export define value(x : Int) : Int !{} =
        case x
            Left =>
                return Left

define main() : Int !{} =
    I.value(7)
"""
    )
    assert invoke_entry(module, "main", ()).value == 7


def test_enclosing_constructor_shadows_an_opened_constructor(build: Build) -> None:
    module = build(
        """\
import shapes as S
open S

module Outer
    export family Direction : Type
        constructor Left : Direction
        constructor Up : Direction

    export module Inner
        export define points_left(x : Direction) : Bool !{} =
            case x
                Left =>
                    return true
                Up =>
                    return false

define yes() : Bool !{} =
    Outer.Inner.points_left(Outer.Left)

define no() : Bool !{} =
    Outer.Inner.points_left(Outer.Up)

define imported() : Bool !{} =
    case S.Left
        S.Left =>
            return true
        S.Right =>
            return false
"""
    )
    assert invoke_entry(module, "yes", ()).value
    assert not invoke_entry(module, "no", ()).value
    assert invoke_entry(module, "imported", ()).value


def test_top_level_case_reports_missing_constructor_with_open(build: Build) -> None:
    source = (
        "import shapes as S\nopen S\n\n"
        + LAW.replace("export family", "family")
        + """\
define is_a(x : Law) : Bool !{} =
    case x
        C(_) =>
            return false
        A =>
            return true
"""
    )
    with pytest.raises(
        (QiecDiagnosticError, IdentityError),
        match=r"\[qiec-coverage\] case is not exhaustive: no branch matches (?:.*:)?B",
    ):
        build(source)


@pytest.mark.parametrize("opened", [False, True], ids=["qualified", "open"])
def test_qualified_constructor_patterns_still_match_in_nested_modules(
    build: Build, opened: bool
) -> None:
    imports = "import shapes as S\n" + ("open S\n" if opened else "")
    module = build(
        imports
        + """

module I
    export define is_left(x : S.Side) : Bool !{} =
        case x
            S.Left =>
                return true
            S.Right =>
                return false

define yes() : Bool !{} =
    I.is_left(S.Left)

define no() : Bool !{} =
    I.is_left(S.Right)
"""
    )
    assert invoke_entry(module, "yes", ()).value
    assert not invoke_entry(module, "no", ()).value
