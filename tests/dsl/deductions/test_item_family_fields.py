"""Fields of declared families whose types a deduction generates.

A constructor field may have the type of a deduction's items, ``D.Item``, or
of its certificates, whether the deduction is declared in the file, in an
imported module or by a functor's parameter, before the family or after it,
and whether or not its items hold values of the family in turn. These tests
run programs over such families, derive their classes, and pin the refusals.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl import loads
from quivers.dsl.meta import expand_meta, persisting_meta_library
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.incremental import ArtifactStore, engine_identity
from tests.dsl.deductions.test_deduction_bounds import _outcomes

CORE = """import std.semiring

object Domain : FinSet 1

export deduction signature Core
    atoms a, b
    constructor pair : Item, Item -> Item
    rule start : |- pair(a, b)

"""

DEDUCTION = """export deduction K[W = std.semiring.Boolean] : Domain -> Domain
    extends Core

"""

FRAME = """export family Frame : Type
    constructor Here : Frame
    constructor First : K.Item, Frame -> Frame

"""

DERIVED = FRAME.replace("Frame : Type\n", "Frame : Type deriving (Eq, Show)\n", 1)

LAST = """define last(frame : Frame, otherwise : K.Item) : K.Item !{} =
    case frame
        Here =>
            return otherwise
        First(item, rest) =>
            last(rest, item)

test "last" =
    expect last(First(K.a, First(K.pair(K.a, K.b), Here)), K.b) == K.pair(K.a, K.b)
"""

SEARCH = """define found() : Bool !{} =
    let result <- G.Certificate.search(G.weighted_nil, G.ok, 10, 100, G.SearchOrder.Earliest)
    case result
        G.WitnessResult.Proved(proof) =>
            return true
        _ =>
            return false

test "found" =
    expect found()
"""


def _refusal(text: str) -> QiecDiagnosticError:
    """The refusal of a program.

    Parameters
    ----------
    text : str
        The program.

    Returns
    -------
    QiecDiagnosticError
        The refusal.
    """
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(text)
    return raised.value


@pytest.mark.parametrize(
    "text",
    [CORE + DEDUCTION + FRAME + LAST, FRAME + CORE + DEDUCTION + LAST],
    ids=["after", "before"],
)
def test_a_field_holds_items_wherever_the_deduction_is_declared(text: str) -> None:
    """Mutation caught: a field's type read against the families declared
    so far."""
    if text.startswith("export"):
        text = "import std.semiring\n" + text.replace("import std.semiring\n", "")
    assert _outcomes(text, {}) == {"last": "passed"}


def test_a_field_holds_items_of_an_imported_deduction() -> None:
    root = "import calculi as C\n\n" + (FRAME + LAST).replace("K.", "C.K.")
    assert _outcomes(root, {"calculi": CORE + DEDUCTION}) == {"last": "passed"}


def test_a_field_holds_certificates_and_step_positions() -> None:
    """Any family a deduction generates is a field's type. Mutation caught:
    the item family's name alone admitted."""
    text = CORE + DEDUCTION
    text += """family Record : Type
    constructor Entry : K.Certificate, K.StructuralPosition -> Record

define kept() : Bool !{} =
    let result <- K.Certificate.search(K.weighted_nil, K.pair(K.a, K.b), 10, 100, K.SearchOrder.Earliest)
    case result
        K.WitnessResult.Proved(proof) =>
            case Entry(proof, K.StructuralPosition.end)
                Entry(held, _) =>
                    let again <- K.Certificate.check(K.weighted_nil, K.pair(K.a, K.b), held)
                    case again
                        K.WitnessResult.Valid =>
                            return true
                        _ =>
                            return false
        _ =>
            return false

test "kept" =
    expect kept()
"""
    assert _outcomes(text, {}) == {"kept": "passed"}


INSTANCES = """test "instances" =
    expect Frame.eq(First(K.pair(K.a, K.b), Here), First(K.pair(K.a, K.b), Here))
    expect not Frame.eq(First(K.a, Here), First(K.b, Here))
    expect Frame.show(First(K.pair(K.a, K.b), Here)) == "First(K.pair(K.a, K.b), Here)"
"""


@pytest.mark.parametrize(
    "clause",
    ["", "deriving (Eq, Show) for K.Item\n\n", "deriving (Show) for K.Item\n\n"],
    ids=["by-the-family", "by-a-clause", "one-by-a-clause"],
)
def test_a_family_s_instances_use_the_instances_at_items(clause: str) -> None:
    """The instance at the items is derived with the one that calls it,
    once, and a clause that names the items is that instance. Mutation
    caught: an instance generated beside the clause's own, or none."""
    assert _outcomes(CORE + DEDUCTION + DERIVED + clause + INSTANCES, {}) == {
        "instances": "passed"
    }


def test_a_clause_s_instance_is_derived_once() -> None:
    """Mutation caught: the clause's instance derived a second time for the
    family that calls it."""
    flat = interpret_source(CORE + DEDUCTION + DERIVED + "deriving (Eq) for K.Item\n")
    expansion = expand_meta(flat.module, module_name="main", file_path="main.qvr")
    names = [item.name for item in expansion.generated]
    assert "K.Item.eq" in names and "K.Item.show" in names
    assert len(names) == len(set(names))


def test_a_kept_derivation_brings_the_instances_it_calls(tmp_path: Path) -> None:
    """A second expansion reads every derivation from the store, with the
    result of the first. Mutation caught: the family's instances read and
    those they call left out."""
    flat = interpret_source(CORE + DEDUCTION + DERIVED)
    with persisting_meta_library(
        ArtifactStore(tmp_path / "cache"), engine=engine_identity()
    ):
        first, second = (
            expand_meta(flat.module, module_name="main", file_path="main.qvr")
            for _ in range(2)
        )
    assert "K.Item.eq" in {item.name for item in first.generated}
    assert second.generated == first.generated


def test_instances_at_certificates_come_with_the_family_s() -> None:
    """Every family a deduction generates has the instances its use in a
    field calls. Mutation caught: the items' instances alone."""
    text = CORE + DEDUCTION
    text += """family Step : Type deriving (Eq, Show)
    constructor At : K.StructuralPosition -> Step

test "steps" =
    expect Step.eq(At(K.StructuralPosition.end), At(K.StructuralPosition.end))
    expect not Step.eq(At(K.StructuralPosition.end), At(K.StructuralPosition.next(1, K.StructuralPosition.end)))
"""
    assert _outcomes(text, {}) == {"steps": "passed"}


def test_no_instance_at_items_is_declared_that_nothing_calls() -> None:
    """``Hash`` is derived for a family without items, so the items get no
    hash. Mutation caught: every class of the module derived for them."""
    text = CORE + DEDUCTION + DERIVED
    text += "family Plain : Type deriving (Hash)\n    constructor Only : Plain\n"
    module = loads(text).qiec
    assert module is not None
    names = {item.name for item in module.computations}
    assert {"K.Item.eq", "K.Item.show", "Plain.hash"} <= names
    assert "K.Item.hash" not in names


KNOWN = """meta define answer(d : Desc, instances : Seq[String], method : String) : Seq[SynDecl] !{} =
    case d
        Desc(family, parameters, _, _) =>
            let name <- instance_name(family, method)
            let items <- instance_name("K.Item", method)
            let present <- seq_contains(instances, items)
            let t <- family_type(family, parameters, (SeqNil : Seq[SynIndex]))
            let declaration : SynDecl = DeclComputation(name, parameters, SeqCons(Param("x", t), SeqNil), TypeName("Bool"), RowClosed(SeqNil), CompReturn(ValueBool(present)))
            return SeqCons(declaration, SeqNil)

meta define Known(d : Desc, instances : Seq[String]) : Seq[SynDecl] !{} =
    answer(d, instances, "known")

meta define KnownAs(d : Desc, instances : Seq[String], t : SynType) : Seq[SynDecl] !{} =
    answer(d, instances, "known_as")

"""


@pytest.mark.parametrize(
    ("clause", "known"),
    [("", "not "), ("deriving (KnownAs[Int]) for K.Item\n\n", "")],
    ids=["by-the-family", "by-a-clause"],
)
def test_a_class_with_static_arguments_has_an_instance_at_items_by_a_clause_alone(
    clause: str, known: str
) -> None:
    """A class without arguments has an instance at the items a field holds.
    ``KnownAs[Int]`` and ``KnownAs[Bool]`` would be two instances of one
    name, so a clause that names the items states which. Mutation caught:
    the instance at the items taken from the arguments of a family's clause."""
    frame = FRAME.replace("Type\n", "Type deriving (Known, KnownAs[Int])\n", 1)
    text = CORE + DEDUCTION + KNOWN + frame + clause
    text += f"""test "known" =
    expect Frame.known(Here)
    expect {known}Frame.known_as(Here)
"""
    assert _outcomes(text, {}) == {"known": "passed"}


def test_an_instance_at_items_is_refused_with_the_clause_that_needs_it() -> None:
    """An item holds a value whose family has no equality."""
    prefix = (
        CORE
        + "family Bare : Type\n    constructor Only : Bare\n\n"
        + DEDUCTION.rstrip()
        + "\n    constructor tag : Bare -> Item\n\n"
    )
    error = _refusal(prefix + DERIVED)
    assert error.code == "qiec-deriving"
    assert (
        "deriving Eq for K.Item refused: field arg0 of constructor K.tag"
        in error.message
    )
    assert error.line == prefix.count("\n") + 1


FUNCTOR = """export module Frames(D : Deduction[W = std.semiring.Boolean] extends Core)
    export family Frame : Type deriving (Eq, Show)
        constructor Here : Frame
        constructor First : D.Item, Frame -> Frame

    export define one(item : D.Item) : Frame !{} =
        return First(item, Here)

"""

APPLIED = """export deduction More[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
    atoms c

module F = Frames(K)
module G = Frames(More)

test "functor" =
    expect F.Frame.eq(F.First(K.a, F.Here), F.First(K.a, F.Here))
    expect not G.Frame.eq(G.First(More.a, G.Here), G.First(More.c, G.Here))
    expect G.Frame.show(G.one(More.c)) == "First(More.c, Here)"
"""


def test_a_functor_s_family_holds_the_items_of_its_parameter() -> None:
    """The family and its instances are checked at the parameter and serve
    each argument. Mutation caught: instances at the parameter's items
    missing from either program."""
    assert _outcomes(CORE + DEDUCTION + FUNCTOR + APPLIED, {}) == {"functor": "passed"}


def test_an_instance_at_a_parameter_s_items_is_stated_alone() -> None:
    """The checking program lists it with the computations it states and
    does not define. Mutation caught: the stand-in's instance checked as a
    definition, which calls itself."""
    flat = interpret_source(CORE + DEDUCTION + FUNCTOR + APPLIED)
    assert flat.checking is not None
    expansion = expand_meta(flat.checking, module_name="main", file_path="main.qvr")
    stated = {item.name for item in expansion.generated if "#D:Item." in item.name}
    assert stated
    assert stated <= set(expansion.module.abstract)


def test_an_imported_functor_s_family_holds_the_items_of_its_parameter() -> None:
    """Two modules derive classes over the items of one imported deduction,
    whose instances are declared once."""
    library = CORE + DEDUCTION + FUNCTOR
    root = "import std.semiring\nimport library as L\nobject Domain : FinSet 1\n"
    root += (
        (
            DERIVED
            + APPLIED.replace("extends Core", "extends L.Core").replace(
                "Frames(", "L.Frames("
            )
        )
        .replace("K.", "L.K.")
        .replace("(K)", "(L.K)")
    )
    assert _outcomes(root, {"library": library}) == {"functor": "passed"}


def test_an_abstract_type_of_a_module_brings_no_instance() -> None:
    """A module signature states what a type of its modules has, and a
    module need not define more. Mutation caught: an instance derived at the
    abstract type's stand-in, which no module's type owes."""
    text = """signature Typed
    family T : Type

module Boxes(M : Typed)
    export family Box : Type deriving (Eq)
        constructor Only : M.T -> Box
"""
    with pytest.raises(Exception, match="has no eq instance"):
        _outcomes(text, {})


def test_an_open_slot_of_a_parameter_has_the_instances() -> None:
    """The bound leaves the slot of ``box`` to its extensions."""
    text = CORE.replace("a, b\n", "a, b, box\n").replace(
        "|- pair(a, b)", "|- pair(a, b)\n    rule keep : box(X) |- box(X)"
    )
    assert _outcomes(text + DEDUCTION + FUNCTOR + APPLIED, {}) == {"functor": "passed"}


def test_the_items_of_a_parameter_have_no_open_constructor() -> None:
    """The type is known by the bound alone in the family's fields."""
    text = CORE + FUNCTOR.replace("First(item, Here)", "First(D.missing, Here)")
    with pytest.raises(Exception, match="exports no 'missing'"):
        interpret_source(text, loader=MappingLoader({}))


@pytest.mark.parametrize("name", ["K.Itme", "K.Certificate.rule", "K.a"])
def test_a_name_no_deduction_declares_is_refused_at_the_field(name: str) -> None:
    """Mutation caught: a name below a deduction admitted unchecked."""
    prefix = CORE + DEDUCTION
    text = prefix + f"family Bad : Type\n    constructor Row : Int, {name} -> Bad\n"
    error = _refusal(text)
    assert error.code == "qiec-unbound"
    assert f"unknown or unsaturated type {name!r}" in error.message
    assert (error.line, error.column) == (prefix.count("\n") + 2, 27)
