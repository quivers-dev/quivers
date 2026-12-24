"""A generated abstract item is spelled back as source writes it.

The elaborator names an abstract item of a functor parameter
``F#W:item``, of a sealed module ``(M:>S)#site:item``, and a static type
binder of a computation template ``template#T:type``. `written_item`
reads each form back to the spelling a client writes (``W.item``,
``P.item`` for ``module P = M :> S``, ``(M :> S).item`` for a sealing
inside a larger expression, ``T``); a concrete item is spelled through
its module's parts (``M.T``), or as a scope reaches it when the scope is
given; and a name with no module part is left as it is.
The names are generated here by the elaborator's own rendering, so the
reading and the generating cannot drift apart.
"""

from __future__ import annotations

import pytest

from quivers.dsl.ast_nodes.module import ScopeSpelling, WrittenName
from quivers.dsl.modules import interpret_source
from quivers.dsl.modules.elaborate import (
    BINDER_ITEM,
    PROBE_SITE,
    SITE_SEPARATOR,
    slot_class,
    abstract_openings,
    written_item,
    written_module,
)
from quivers.dsl.modules.identity import (
    AppliedModule,
    ModuleArgument,
    ModuleIdentity,
    NestedModule,
    ParameterModule,
    SealedModule,
    SourceModule,
    flat_name,
    module_display,
)

MAIN = SourceModule(path=("main",))
F = NestedModule(parent=MAIN, name="F")
G = NestedModule(parent=MAIN, name="G")
M = NestedModule(parent=MAIN, name="M")
P = NestedModule(parent=MAIN, name="P")
W = ParameterModule(functor=F, name="W")
SIGNATURE = module_display(NestedModule(parent=MAIN, name="S"))


def _applied(
    functor: ModuleIdentity, *arguments: ModuleIdentity, site: str = ""
) -> AppliedModule:
    return AppliedModule(
        functor=functor,
        arguments=tuple(
            ModuleArgument(parameter=f"X{index}", module=module)
            for index, module in enumerate(arguments)
        ),
        instance=site,
    )


def _sealed(module: ModuleIdentity, site: str) -> SealedModule:
    return SealedModule(module=module, signature=SIGNATURE, instance=site)


WHOLE = module_display(P)
INNER = f"{WHOLE}{SITE_SEPARATOR}1"

FORMS: list[tuple[str, ModuleIdentity, str, str]] = [
    ("parameter", W, "Item", "W.Item"),
    ("parameter member", W, "G.Item", "W.G.Item"),
    (
        "module item of a parameter",
        NestedModule(parent=W, name="Inner"),
        "T",
        "W.Inner.T",
    ),
    (
        "parameter of a nested functor",
        ParameterModule(functor=NestedModule(parent=F, name="H"), name="V"),
        "T",
        "V.T",
    ),
    (
        "parameter of a functor inside an application",
        ParameterModule(
            functor=NestedModule(parent=_applied(F, M), name="H"), name="V"
        ),
        "T",
        "V.T",
    ),
    ("whole-binding sealing", _sealed(M, WHOLE), "World", "P.World"),
    ("inner sealing", _sealed(M, INNER), "World", "(M :> S).World"),
    ("probe of a match", _sealed(M, f"{PROBE_SITE}3"), "World", "(M :> S).World"),
    ("sealing of a parameter", _sealed(W, INNER), "T", "(W :> S).T"),
    (
        "sealing of an application",
        _sealed(_applied(F, M, G), INNER),
        "T",
        "(F(M, G) :> S).T",
    ),
    (
        "sealing of a generative application",
        _sealed(_applied(F, M, site=WHOLE), INNER),
        "T",
        "(F(M) :> S).T",
    ),
    (
        "module item of a whole-binding sealing",
        NestedModule(parent=_sealed(M, WHOLE), name="Inner"),
        "T",
        "P.Inner.T",
    ),
    (
        "module item of an inner sealing",
        NestedModule(parent=_sealed(M, INNER), name="Inner"),
        "T",
        "(M :> S).Inner.T",
    ),
    (
        "module item of a module item of a sealing",
        NestedModule(
            parent=NestedModule(parent=_sealed(M, WHOLE), name="Inner"), name="Deeper"
        ),
        "T",
        "P.Inner.Deeper.T",
    ),
    (
        "binder of a template",
        ParameterModule(functor=NestedModule(parent=MAIN, name="describe"), name="K"),
        BINDER_ITEM,
        "K",
    ),
]

CONCRETE: list[tuple[str, str, str]] = [
    ("source module item", flat_name(M, "T"), "M.T"),
    ("application item", flat_name(_applied(F, M), "T"), "F(M).T"),
    (
        "generative application item",
        flat_name(_applied(F, M, site=WHOLE), "T"),
        "F(M).T",
    ),
    (
        "nested module of an application",
        flat_name(NestedModule(parent=_applied(F, M), name="Inner"), "T"),
        "F(M).Inner.T",
    ),
    (
        "nested module of a generative application",
        flat_name(NestedModule(parent=_applied(F, M, site=WHOLE), name="Inner"), "T"),
        "F(M).Inner.T",
    ),
]

UNCHANGED: list[tuple[str, str]] = [
    ("plain name", "Int"),
    ("member name", "Tree.Node"),
    ("marker", "@type3"),
]


@pytest.mark.parametrize(
    ("identity", "item", "written"),
    [form[1:] for form in FORMS],
    ids=[form[0] for form in FORMS],
)
def test_each_generated_form_is_spelled_as_written(
    identity: ModuleIdentity, item: str, written: str
) -> None:
    assert written_item(flat_name(identity, item)) == written


@pytest.mark.parametrize(
    "name", [name for _, name in UNCHANGED], ids=[label for label, _ in UNCHANGED]
)
def test_every_other_name_is_unchanged(name: str) -> None:
    assert written_item(name) == name


@pytest.mark.parametrize(
    ("name", "written"),
    [form[1:] for form in CONCRETE],
    ids=[form[0] for form in CONCRETE],
)
def test_a_concrete_item_no_scope_names_is_spelled_from_its_module(
    name: str, written: str
) -> None:
    assert written_item(name) == written


SCOPE = ScopeSpelling(
    first_line=1,
    last_line=9,
    items=(
        WrittenName(flat="main.Numbers:Item", written="Item"),
        WrittenName(flat="lib.syntax:G", written="G"),
    ),
    modules=(
        WrittenName(flat="main.Numbers", written=""),
        WrittenName(flat="lib.numbers", written="N"),
        WrittenName(flat="main.F(main.M)", written="W"),
        WrittenName(flat="main.F#X", written="Y"),
    ),
)


@pytest.mark.parametrize(
    ("name", "written"),
    [
        ("main.Numbers:Item", "Item"),
        ("main.Numbers:Other", "Other"),
        ("lib.numbers:Item", "N.Item"),
        ("lib.syntax:G.Item", "G.Item"),
        ("main.F(main.M):Box", "W.Box"),
        ("main.F(main.M).Inner:Box", "W.Inner.Box"),
        ("main.F#X:T", "Y.T"),
        ("main.Elsewhere:T", "Elsewhere.T"),
    ],
)
def test_a_scope_writes_each_item_as_it_reaches_it(name: str, written: str) -> None:
    assert written_item(name, SCOPE) == written


def test_a_module_spelling_names_its_parts() -> None:
    assert written_module(module_display(_applied(F, _sealed(M, INNER), W))) == (
        "F((M :> S), W)"
    )


SEALINGS = """\
signature S
    family T : Type

module M : S
    export family T : Type = Int

module F(A : S)
    export family U : Type = A.T

module Whole = M :> S
module Inner = F(M :> S)

define whole(x : Whole.T) : Whole.T !{} =
    return x

define inner(x : Inner.U) : Inner.U !{} =
    return x
"""


def _names(source: str) -> set[str]:
    """Every name the checking program generates for a sealed item."""
    flat = interpret_source(source)
    assert flat.checking is not None
    rendered = repr(flat.checking.statements)
    found: set[str] = set()
    for start in range(len(rendered)):
        if rendered.startswith("'(", start):
            stop = rendered.index("'", start + 1)
            found.add(rendered[start + 1 : stop])
    return found


def test_the_elaborator_stamps_the_whole_binding_and_numbers_inner_sites() -> None:
    names = _names(SEALINGS)
    assert "(main.M:>main.S)#main.Whole:T" in names
    assert "(main.M:>main.S)#main.Inner/1:T" in names
    assert {written_item(name) for name in names if name.endswith(":T")} == {
        "Whole.T",
        "(M :> S).T",
    }


def test_a_site_and_a_module_nested_in_its_sealing_are_told_apart() -> None:
    nested = NestedModule(parent=_sealed(M, WHOLE), name="Inner")
    longer = _sealed(M, f"{WHOLE}.Inner")
    assert module_display(nested) == "((main.M:>main.S)#main.P).Inner"
    assert module_display(longer) == "(main.M:>main.S)#main.P.Inner"
    assert written_item(flat_name(longer, "T")) == "Inner.T"
    assert written_item(flat_name(nested, "T")) == "P.Inner.T"


def test_a_module_nested_in_a_generative_application_is_told_apart() -> None:
    nested = NestedModule(parent=_applied(F, M, site=WHOLE), name="Inner")
    assert module_display(nested) == "(main.F(main.M)#main.P).Inner"
    assert module_display(_applied(F, M, site=f"{WHOLE}.Inner")) == (
        "main.F(main.M)#main.P.Inner"
    )


NESTED = """signature Carrier
    family T : Type

signature Outer
    module Inner : Carrier

module Impl : Outer
    export module Inner
        export family T : Type = Int

module Sealed = Impl :> Outer

define keep(x : Sealed.Inner.T) : Sealed.Inner.T !{} =
    return x
"""


def test_the_elaborator_names_a_sealed_module_item_by_its_parenthesized_sealing() -> (
    None
):
    names = _names(NESTED)
    item = "((main.Impl:>main.Outer)#main.Sealed).Inner:T"
    assert item in names
    assert written_item(item) == "Sealed.Inner.T"
    assert abstract_openings(f"a value of {item} is used") == frozenset(
        {"(main.Impl:>main.Outer)#main.Sealed"}
    )


def test_an_open_slot_class_is_described_by_its_first_slot() -> None:
    family = flat_name(ParameterModule(functor=F, name="D"), "Item")
    assert written_item(slot_class(family, "span", 1)) == "the type of slot 1 of D.span"


QUOTED = flat_name(W, 'G."a b"')
TRICKY = flat_name(W, 'G."(x#y{0}"')


def test_a_quoted_member_is_read_whole() -> None:
    assert written_item(QUOTED) == 'W.G."a b"'
    assert written_item(TRICKY) == 'W.G."(x#y{0}"'
