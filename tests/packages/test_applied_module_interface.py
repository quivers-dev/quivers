"""Interface symbols of modules a package declares, applied ones included.

A module's exports are symbols under the module's path. A member of a
module defined by applying a functor is identified by its specialized
declaration: the content hash of the declaration the application produces,
in which the arguments' declarations enter by their hashes. Each test
builds packages and checks what the identity must ignore (the package, the
module's spelling) and what it must not (an argument's declaration).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.packages.interface import InterfaceSymbol, PackageInterface
from quivers.packages.provenance import Export, label
from quivers.packages.release import package_version_interface

from tests.packages._support import cache_at, package_manifest, write_package

RATES = """signature Rates
    family State : Type
    define rate(x : State) : Real !{}

export module Fast
    export family State : Type = Real
    export define rate(x : State) : Real !{} =
        return FACTOR * x

export module Scale(R : Rates)
    export define rates(x : R.State, k : Real) : Real !{} =
        let r <- R.rate(x)
        return k * r
    export record Pair {value : R.State, weight : Real}

export module Classic = Scale(Fast)
"""

HAND = """export module Fast
    export family State : Type = Real
    export define rate(x : State) : Real !{} =
        return 2.0 * x

export module Classic
    export define rates(x : Fast.State, k : Real) : Real !{} =
        let r <- Fast.rate(x)
        return k * r
"""


def _interface(
    root: Path, label_: str, package: str, module: str, source: str
) -> PackageInterface:
    directory = write_package(
        root / label_,
        package_manifest(package, "1.0.0", modules=(module,)),
        {module: source},
    )
    return package_version_interface(directory, cache_at(root)).interface


def _symbol(interface: PackageInterface, path: str) -> InterfaceSymbol:
    found = interface.symbol(path)
    assert found is not None, sorted(symbol.path for symbol in interface.symbols)
    return found


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, PackageInterface]:
    """Interfaces of the applied module in three packages and a hand-written one.

    ``one`` and ``two`` apply the same functor to the same argument in two
    packages under different module paths; ``changed`` changes the
    argument's ``rate``; ``hand`` writes the application out by hand.
    """
    root = tmp_path_factory.mktemp("applied")
    return {
        "one": _interface(
            root, "one", "fmri", "fmri.vascular", RATES.replace("FACTOR", "2.0")
        ),
        "two": _interface(
            root, "two", "other", "other.deep.models", RATES.replace("FACTOR", "2.0")
        ),
        "changed": _interface(
            root, "changed", "fmri", "fmri.vascular", RATES.replace("FACTOR", "3.0")
        ),
        "hand": _interface(root, "hand", "manual", "manual.models", HAND),
    }


def test_an_applied_modules_exports_are_listed_under_its_path(
    built: dict[str, PackageInterface],
) -> None:
    """Mutation caught: listing only the module, not what it exports."""
    rates = _symbol(built["one"], "fmri.vascular.Classic.rates")
    pair = _symbol(built["one"], "fmri.vascular.Classic.Pair")
    assert rates.kind == "computation"
    assert rates.module == "fmri.vascular"
    assert rates.identity == rates.body
    assert pair.kind == "record"
    assert _symbol(built["one"], "fmri.vascular.Fast.rate").kind == "computation"


def test_a_functor_lists_no_members(built: dict[str, PackageInterface]) -> None:
    """A functor's members cannot be named until it is applied."""
    assert _symbol(built["one"], "fmri.vascular.Scale").kind == "module"
    assert not [
        symbol
        for symbol in built["one"].symbols
        if symbol.path.startswith("fmri.vascular.Scale.")
    ]


@pytest.mark.parametrize("member", ["rates", "Pair"])
def test_equal_applications_have_equal_identities(
    built: dict[str, PackageInterface], member: str
) -> None:
    """Mutation caught: an identity that includes the package or module path."""
    one = _symbol(built["one"], f"fmri.vascular.Classic.{member}")
    two = _symbol(built["two"], f"other.deep.models.Classic.{member}")
    assert (one.kind, one.identity, one.body) == (two.kind, two.identity, two.body)


@pytest.mark.parametrize("member", ["rates", "Pair"])
def test_changing_an_argument_changes_the_identity(
    built: dict[str, PackageInterface], member: str
) -> None:
    """Mutation caught: an identity read from the functor's body alone.

    ``Pair`` does not mention ``rate``, yet its identity changes: it is a
    member of an application whose argument changed.
    """
    one = _symbol(built["one"], f"fmri.vascular.Classic.{member}")
    changed = _symbol(built["changed"], f"fmri.vascular.Classic.{member}")
    assert one.identity != changed.identity


def test_a_hand_written_module_and_the_application_are_the_same(
    built: dict[str, PackageInterface],
) -> None:
    """The derivation labels the specialized declaration and its hand-written twin.

    Mutation caught: an applied member identified by its module rather than
    by the declaration the application produces.
    """
    hand = Export.of(_symbol(built["hand"], "manual.models.Classic.rates"))
    applied = Export.of(_symbol(built["one"], "fmri.vascular.Classic.rates"))
    assert label(hand, applied) == "same"
    renamed = applied.with_(path="fmri.vascular.Classic.rate_of")
    assert label(hand, renamed) == "renamed"
    changed = Export.of(_symbol(built["changed"], "fmri.vascular.Classic.rates"))
    assert label(hand, changed) == "adapted"


def test_a_semiring_bound_keeps_its_imported_identity(tmp_path: Path) -> None:
    """A private application must not change how a public bound is hashed."""
    source = """import std.semiring

deduction signature Core
    atoms seed

export module Reader(K : Deduction[W = std.semiring.Boolean] extends Core)
    export define seed() : K.Item !{} =
        return K.seed
"""
    applied = (
        source
        + """
object Domain : FinSet 1
deduction Cases[W = std.semiring.Boolean] : Domain -> Domain
    extends Core
module Private = Reader(Cases)
"""
    )
    renamed = source.replace("import std.semiring", "import std.semiring as S").replace(
        "std.semiring.Boolean", "S.Boolean"
    )

    def reader(directory: str, body: str) -> InterfaceSymbol:
        return _symbol(
            _interface(tmp_path, directory, "lib", "lib.main", body), "lib.main.Reader"
        )

    bound = reader("alone", source)
    assert reader("applied", applied).identity == bound.identity
    assert reader("renamed", renamed).identity == bound.identity
    assert (
        reader("changed", source.replace("Boolean", "Counting")).identity
        != bound.identity
    )
