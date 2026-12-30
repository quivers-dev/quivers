"""Spelling-free identities of declarations the checked core does not keep.

A record, a signature, a nested module, a pattern synonym, a theory, a
deduction signature, a ``meta`` definition, and a notation are identified by
their resolved syntax (`quivers.packages.interface.SyntaxIdentities`). Each
test builds the same declarations in two places and checks what the
identity must ignore (the module, the import aliases, the declaration's own
name, comments and layout) and what it must not (a changed field type, a
changed referent). A theory is identified by its content hash, in which its
name is content (a theory's name is its identity of origin), so it moves
under its own name.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl.modules import ModuleIdentity
from quivers.packages.interface import PackageInterface, SyntaxIdentities
from quivers.packages.release import package_version_interface
from quivers.qiec.content_hash import CoreJson

from tests.packages._support import cache_at, package_manifest, write_package

BASE = """export family Nat : Type
    constructor Here : Nat
    constructor There : Nat -> Nat
"""

BASE_WIDER = BASE + "    constructor Elsewhere : Nat\n"

KINDS = (
    "record",
    "signature",
    "module",
    "pattern",
    "theory",
    "deduction_signature",
    "computation",
    "notation",
)
"""The kind of each placed declaration, in `NAMES` order."""

NAMES = ("R", "S", "M", "P", "T", "D", "K", "N")


def _placed(
    alias: str,
    names: tuple[str, ...],
    *,
    pad: str = "",
    field: str = "",
    item: str = "",
    body: str = "true",
    pattern: str = "",
    sorts: str = "W",
    rule: str = "span(I, J, Tns(A, B))",
    clause: str = "Product.Tns",
    production: str = '" "',
) -> str:
    """One module declaring one declaration of every kind.

    Parameters
    ----------
    alias : str
        The alias every import is spelled through.
    names : tuple[str, ...]
        The declarations' names, in `NAMES` order.
    pad : str
        Text put between declarations (comments, blank lines).
    field, item, body, pattern, sorts, rule, clause, production : str
        The parts a mutation changes.

    Returns
    -------
    str
        The module's source.
    """
    record, signature, module, synonym, theory, deduction, meta, notation = names
    field = field or f"{alias}.Nat"
    item = item or f"{alias}.Nat"
    pattern = pattern or f"{alias}.There({alias}.Here)"
    return f"""import lib.base as {alias}
import std.grammar.ccg as {alias}C
import std.syntax.lambda as {alias}L
{pad}
export record {record} {{x : {field}, y : Real}}
{pad}
export signature {signature}
    define holds(n : {item}) : Bool !{{}}
{pad}
export module {module}
    export define g(n : {alias}.Nat) : Bool !{{}} =
        return {body}
{pad}
export pattern {synonym}() = {pattern}
{pad}
export theory {theory}
    sorts {sorts}
{pad}
export deduction signature {deduction}
    extends {alias}C.Categorial
    atoms Tns
    rule product_introduction : span(I, K, A), span(K, J, B) |- {rule}
{pad}
export meta define {meta} : MorphClause !{{}} =
    return MorphClause("{clause}", ValueCall("C.Times", SeqNil))
{pad}
export notation {notation} for {alias}L.Lambda
    app : M {production} N [assoc=left] => {alias}L.App(M, N)
"""


def _interface(
    root: Path, label: str, module: str, source: str, base: str = BASE
) -> PackageInterface:
    directory = write_package(
        root / label,
        package_manifest("lib", "1.0.0", modules=(module,)),
        {"lib.base": base, module: source},
    )
    return package_version_interface(directory, cache_at(root)).interface


def _identities(interface: PackageInterface, module: str) -> dict[str, tuple[str, str]]:
    """Each placed declaration's kind and identity, by its position in `NAMES`."""
    found: dict[str, tuple[str, str]] = {}
    for symbol in interface.symbols:
        if symbol.module != module:
            continue
        local = symbol.path.removeprefix(module + ".")
        found[local.rstrip("2")] = (symbol.kind, symbol.identity)
    return found


@pytest.fixture(scope="module")
def placements(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, dict[str, tuple[str, str]]]:
    """The declarations built in four packages.

    ``original``: in ``lib.one`` through alias ``A``. ``moved``: renamed, in
    ``lib.two.deep`` through alias ``Other``, with comments and blank lines
    between them. ``mutated``: in ``lib.one`` with one structural change to
    each. ``deep``: unchanged text, over a base whose ``Nat`` gained a
    constructor.
    """
    root = tmp_path_factory.mktemp("identity")
    moved_names = tuple(name if name == "T" else f"{name}2" for name in NAMES)
    built = {
        "original": _interface(root, "original", "lib.one", _placed("A", NAMES)),
        "moved": _interface(
            root,
            "moved",
            "lib.two.deep",
            _placed("Other", moved_names, pad="\n# a comment\n\n"),
        ),
        "mutated": _interface(
            root,
            "mutated",
            "lib.one",
            _placed(
                "A",
                NAMES,
                field="Int",
                item="Int",
                body="false",
                pattern="A.There(A.There(A.Here))",
                sorts="W, V",
                rule="span(I, J, Tns(B, A))",
                clause="Product.Other",
                production='" + "',
            ),
        ),
        "deep": _interface(
            root, "deep", "lib.one", _placed("A", NAMES), base=BASE_WIDER
        ),
    }
    return {
        label: _identities(interface, "lib.two.deep" if label == "moved" else "lib.one")
        for label, interface in built.items()
    }


@pytest.mark.parametrize(("name", "kind"), tuple(zip(NAMES, KINDS, strict=True)))
def test_line_identified_symbols_ignore_aliases(
    placements: dict[str, dict[str, tuple[str, str]]], name: str, kind: str
) -> None:
    """Moving, renaming, and respelling the imports keeps the identity.

    Mutation caught: an identity read from the declaring line's text, which
    spells the alias, or one that includes the module or the name.
    """
    original = placements["original"][name]
    moved = placements["moved"][name]
    assert original[0] == kind
    assert moved == original


@pytest.mark.parametrize(("name", "kind"), tuple(zip(NAMES, KINDS, strict=True)))
def test_a_structural_change_changes_the_identity(
    placements: dict[str, dict[str, tuple[str, str]]], name: str, kind: str
) -> None:
    """A changed field type, item type, body, rule, or production is a new identity.

    Mutation caught: an identity that drops the declaration's content along
    with its spelling (a constant per kind, or the kind alone).
    """
    assert placements["mutated"][name][0] == kind
    assert placements["mutated"][name][1] != placements["original"][name][1]


@pytest.mark.parametrize("name", ("R", "S", "M", "P"))
def test_identity_follows_what_a_declaration_refers_to(
    placements: dict[str, dict[str, tuple[str, str]]], name: str
) -> None:
    """A referenced family that changed changes the identity, the text unchanged.

    Mutation caught: a reference encoded as its spelling or its name rather
    than the referent's content hash.
    """
    assert placements["deep"][name] != placements["original"][name]


@pytest.mark.parametrize("name", ("T", "D", "K", "N"))
def test_identity_ignores_what_a_declaration_does_not_refer_to(
    placements: dict[str, dict[str, tuple[str, str]]], name: str
) -> None:
    """A change to a family a declaration never names leaves its identity.

    Mutation caught: an identity that digests the whole module or its graph.
    """
    assert placements["deep"][name] == placements["original"][name]


def test_two_records_that_differ_only_in_a_field_type_differ(tmp_path: Path) -> None:
    """Records equal but for one field's type have different identities.

    Mutation caught: field types dropped from a record's identity.
    """
    interface = _interface(
        tmp_path,
        "records",
        "lib.one",
        "import lib.base as A\n\n"
        "export record First {x : A.Nat, y : Real}\n\n"
        "export record Second {x : A.Nat, y : Int}\n\n"
        "export record Third {x : A.Nat, y : Real}\n",
    )
    first = interface.symbol("lib.one.First")
    second = interface.symbol("lib.one.Second")
    third = interface.symbol("lib.one.Third")
    assert first is not None and second is not None and third is not None
    assert first.identity != second.identity
    assert first.identity == third.identity


def test_a_recursive_record_and_its_reference_are_stable(tmp_path: Path) -> None:
    """A record that refers to another record keeps its identity across modules.

    The referent's identity enters, not its name or module, so moving both
    and renaming the referent keeps the referring record's identity.

    Mutation caught: a reference to a line-identified declaration encoded
    by its flat name.
    """
    here = _interface(
        tmp_path,
        "here",
        "lib.one",
        "import lib.base as A\n\n"
        "export record Inner {x : A.Nat}\n\n"
        "export record Outer {inner : Inner, weight : Real}\n",
    )
    directory = write_package(
        tmp_path / "there",
        package_manifest("lib", "1.0.0", modules=("lib.two", "lib.three")),
        {
            "lib.base": BASE,
            "lib.three": "import lib.base as B\n\nexport record Moved {x : B.Nat}\n",
            "lib.two": "import lib.three as T\n\n"
            "export record Outer {inner : T.Moved, weight : Real}\n",
        },
    )
    there = package_version_interface(directory, cache_at(tmp_path)).interface
    outer_here = here.symbol("lib.one.Outer")
    outer_there = there.symbol("lib.two.Outer")
    inner_here = here.symbol("lib.one.Inner")
    inner_there = there.symbol("lib.three.Moved")
    assert outer_here is not None and outer_there is not None
    assert inner_here is not None and inner_there is not None
    assert inner_here.identity == inner_there.identity
    assert outer_here.identity == outer_there.identity


def test_signature_include_keeps_the_declaring_item_identity(tmp_path: Path) -> None:
    """A client of an included family depends on its actual declaration."""
    source = """export signature Timeline
    family Time : Type
    define before(s : Time, t : Time) : Bool !{}

export signature ExtendedTimeline
    include Timeline
    define never() : Time !{}
"""

    def identity(label: str, text: str) -> str:
        interface = _interface(tmp_path, label, "lib.time", text)
        item = interface.symbol("lib.time.ExtendedTimeline")
        assert item is not None
        return item.identity

    current = identity("original", source)
    assert current == identity("copy", source)
    assert current != identity("changed", source.replace("Bool", "Int"))


_LATTICE = """export theory Semilattice
    sorts V
    operations
        meet : V, V -> V
    equations
        idempotent : meet(x, x) = x
"""

_VIEWED = """
export signature Carrier
    family V : Type

export signature Values
    include Carrier
    define meet(x : V, y : V) : V !{}

view laws : Semilattice -> Values
    V => V
    meet => meet
"""

_INCLUDED = """
export signature Values
    include Semilattice
    define top() : V !{}
"""


@pytest.mark.parametrize("stated", [_VIEWED, _INCLUDED], ids=["view", "include"])
@pytest.mark.parametrize("reexported", [False, True], ids=["own", "imported"])
def test_a_signature_with_a_theorys_laws_is_identified(
    tmp_path: Path, stated: str, reexported: bool
) -> None:
    """A signature whose laws a theory states has one identity in every build.

    An item such a signature includes is read from the signature, whose laws
    are located where the theory and the view are declared: in the exposed
    module's file or in one it imports.
    """

    def identity(label: str, text: str) -> str:
        module = "lib.outer" if reexported else "lib.values"
        directory = write_package(
            tmp_path / label,
            package_manifest("lib", "1.0.0", modules=(module,)),
            {
                "lib.values": text,
                "lib.outer": """import lib.values as L

export signature Outer
    include L.Values
    define join(x : V, y : V) : V !{}
""",
            },
        )
        interface = package_version_interface(directory, cache_at(tmp_path)).interface
        item = interface.symbol(f"{module}.{'Outer' if reexported else 'Values'}")
        assert item is not None
        return item.identity

    source = _LATTICE + stated
    current = identity("original", source)
    assert current == identity("copy", source)
    assert current == identity("moved", "\n# A comment.\n\n" + source)
    changed = source.replace(
        "export signature Values\n",
        "export signature Values\n    define spare() : Bool !{}\n",
    )
    assert current != identity("changed", changed)


_RULES = 14
_STEPS = 12


def _calculus(rules: int = _RULES, last: str = "A.Name", base: str = "n") -> str:
    """A functor whose family has many constructors and whose code calls itself.

    Each computation calls the one before it twice, and every declaration
    refers to the functor through its parameter.

    Parameters
    ----------
    rules : int
        How many constructors the family has.
    last : str
        The field type of the last constructor.
    base : str
        What the first computation returns.

    Returns
    -------
    str
        The module's source.
    """
    names = [f"Rule{number}" for number in range(rules)]
    constructors = "".join(
        f"        constructor {name} : A.Name, Rule -> Rule\n" for name in names
    )
    steps = "".join(
        f"""
    export define step{number}(n : Int, r : Rule) : Int !{{}} =
        let left <- step{number - 1}(n, r)
        step{number - 1}(left, r)
"""
        for number in range(1, _STEPS)
    )
    return f"""export signature Atoms
    family Name : Type

export module Calculus(A : Atoms)
    export family Rule : Type
        constructor Start : {last} -> Rule
{constructors}
    export define step0(n : Int, r : Rule) : Int !{{}} =
        return {base}
{steps}"""


def test_a_functor_is_encoded_in_steps_linear_in_its_declarations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither the order of constructors nor the paths of calls are enumerated."""
    encoded: list[str] = []
    original = SyntaxIdentities._declaration_form

    def counted(self: SyntaxIdentities, module: ModuleIdentity, name: str) -> CoreJson:
        encoded.append(name)
        assert len(encoded) < 40 * (_RULES + _STEPS)
        return original(self, module, name)

    monkeypatch.setattr(SyntaxIdentities, "_declaration_form", counted)

    def identity(label: str, source: str) -> str:
        encoded.clear()
        item = _interface(tmp_path, label, "lib.calculus", source).symbol(
            "lib.calculus.Calculus"
        )
        assert item is not None
        assert encoded
        return item.identity

    current = identity("original", _calculus())
    assert current == identity("copy", _calculus())
    assert current != identity("fewer", _calculus(rules=_RULES - 1))
    assert current != identity("field", _calculus(last="Int"))
    assert current != identity("body", _calculus(base="n + 1"))


def test_the_constructors_of_a_functor_s_family_are_told_apart(tmp_path: Path) -> None:
    """A reference to a constructor says which one of its family it is."""

    def identity(label: str, chosen: str) -> str:
        source = f"""export signature Atoms
    family Name : Type

export module Calculus(A : Atoms)
    export family Side : Type
        constructor Left : Side
        constructor Right : Side
        constructor Named : A.Name -> Side

    export define side() : Side !{{}} =
        return {chosen}
"""
        item = _interface(tmp_path, label, "lib.calculus", source).symbol(
            "lib.calculus.Calculus"
        )
        assert item is not None
        return item.identity

    assert identity("left", "Left") == identity("again", "Left")
    assert identity("left_side", "Left") != identity("right", "Right")
