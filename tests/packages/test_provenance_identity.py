"""Content identity across packages, the foundation of derivation labels.

A ``same`` pair asserts that a declaration crossed into another package or
module unchanged, so the identity and body of every kind of exported
symbol must ignore where the declaration lives, and must follow everything
it refers to: a declaration whose referent was adapted is itself adapted.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.packages.interface import PackageInterface
from quivers.packages.lineage import StrongRef
from quivers.packages.provenance import (
    ClaimRelease,
    Derivation,
    Export,
    check_derivation,
    export_digest,
    infer_pairs,
    label,
)
from quivers.packages.release import package_version_interface
from tests.packages._support import cache_at, package_manifest, write_package

CLOCK = """export family Clock : Type
    constructor Tick : Clock
"""

CLOCK_ADAPTED = CLOCK + "    constructor Tock : Clock\n"

PROBLEM = """import {package}.clock as T

object Obs : FinSet 4

export family Problem : Type
    constructor ClockProblem : T.Clock -> Problem

export define weight(x : Real) : Real !{{}} =
    return x * 2.0

export program fit(scale : Real) : Obs -> Real 1
    let mu <- sample Normal(loc=0.0, scale=scale)
    observe y : Obs <- Normal(loc=mu, scale=0.5)
    return mu
"""

KINDS = {
    "family",
    "constructor",
    "computation",
    "program",
    "site:sample",
    "site:observe",
}


def _interface(
    root: Path, package: str, module: str, clock: str = CLOCK
) -> PackageInterface:
    directory = write_package(
        root / f"{package}-{module}-{len(clock)}",
        package_manifest(
            package, "0.1.0", modules=(f"{package}.clock", f"{package}.{module}")
        ),
        {
            f"{package}.clock": clock,
            f"{package}.{module}": PROBLEM.format(package=package),
        },
    )
    return package_version_interface(directory, cache_at(root)).interface


def _by_local_name(interface: PackageInterface, module: str) -> dict[str, Export]:
    return {
        symbol.path.removeprefix(module + "."): Export.of(symbol)
        for symbol in interface.symbols
        if symbol.module == module
    }


@pytest.fixture(scope="module")
def original(tmp_path_factory: pytest.TempPathFactory) -> PackageInterface:
    return _interface(
        tmp_path_factory.mktemp("original"), "response_models", "likelihood"
    )


def test_a_declaration_moved_to_another_package_keeps_its_identity(
    original: PackageInterface, tmp_path: Path
) -> None:
    moved = _interface(tmp_path, "reading", "models")
    before = _by_local_name(original, "response_models.likelihood")
    after = _by_local_name(moved, "reading.models")
    assert set(before) == set(after)
    assert {export.kind for export in before.values()} >= KINDS
    for name, export in before.items():
        assert label(export, after[name]) == "same", name
    source = ClaimRelease(
        ref=StrongRef(
            uri="at://did:plc:bob/dev.quivers.package.version/r:0.1.0", cid="a"
        ),
        name="response_models",
        version="0.1.0",
        exports=export_digest(Export.of(symbol) for symbol in original.symbols),
    )
    target = ClaimRelease(
        ref=StrongRef(
            uri="at://did:plc:alice/dev.quivers.package.version/q:0.1.0", cid="b"
        ),
        name="reading",
        version="0.1.0",
        exports=export_digest(Export.of(symbol) for symbol in moved.symbols),
    )
    claim = Derivation(
        claim=StrongRef(
            uri="at://did:plc:alice/dev.quivers.package.derivation/3k", cid="c"
        ),
        author="did:plc:alice",
        sources=(source,),
        targets=(target,),
        pairs=infer_pairs((original.symbols,), (moved.symbols,)),
        complete=(0,),
    )
    found = check_derivation(
        claim,
        records={item.ref.uri: item.ref.cid for item in (source, target)},
        interfaces={source.ref.uri: original.symbols, target.ref.uri: moved.symbols},
    )
    assert found == ()


def test_identity_is_deep(original: PackageInterface, tmp_path: Path) -> None:
    adapted = _interface(tmp_path, "reading", "models", CLOCK_ADAPTED)
    before = _by_local_name(original, "response_models.likelihood")
    after = _by_local_name(adapted, "reading.models")
    assert label(before["Problem"], after["Problem"]) == "adapted"
    assert label(before["ClockProblem"], after["ClockProblem"]) == "adapted"
    assert label(before["weight"], after["weight"]) == "same"
