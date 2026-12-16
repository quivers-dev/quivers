"""Lenses built from a relation between coproducts of package interfaces.

`DependencyLens.from_relation` takes each side as a family of interfaces with
disjoint symbol paths and a relation pairing old paths with their images. It
must agree with `DependencyLens.between` on a version change (its special
case), map every used symbol to its one image (several old symbols may share
one, a merge), report the old symbols with no image, and refuse a relation
that is not a partial function or names a path no side has.
"""

from __future__ import annotations

import pytest

from quivers.packages.interface import InterfaceSymbol, PackageInterface
from quivers.packages.lenses import DependencyLens, LensError, Use
from quivers.packages.versions import Version


def _interface(package: str, version: str, *paths: str) -> PackageInterface:
    return PackageInterface(
        package=package,
        version=Version.parse(version),
        symbols=tuple(
            InterfaceSymbol(
                path=path,
                kind="computation",
                module=path.rsplit(".", 1)[0],
                identity=f"id:{path.rsplit('.', 1)[-1]}",
                body=f"body:{path.rsplit('.', 1)[-1]}",
            )
            for path in paths
        ),
    )


SOURCE = _interface(
    "models", "0.1.0", "models.a.f", "models.a.g", "models.b.h", "models.b.k"
)
CORE = _interface("core", "0.1.0", "core.x.f", "core.x.g", "core.y.extra")
FMRI = _interface("fmri", "0.1.0", "fmri.hrf.h", "fmri.hrf.h2", "models.b.k")


def _lens(pairs: list[tuple[str, str]]) -> DependencyLens:
    return DependencyLens.from_relation(
        (SOURCE,), (CORE, FMRI), pairs, "models@0.1.0..core, fmri"
    )


def test_a_relation_maps_each_use_to_its_image_and_reports_the_rest() -> None:
    lens = _lens(
        [
            ("models.a.f", "core.x.f"),
            ("models.a.g", "core.x.g"),
            ("models.b.h", "fmri.hrf.h"),
        ]
    )
    assert lens.package == "models@0.1.0..core, fmri"
    assert lens.old_version == Version.parse("0.1.0")
    assert lens.new_version is None
    assert [(rename.old, rename.new) for rename in lens.renames] == [
        ("models.a.f", "core.x.f"),
        ("models.a.g", "core.x.g"),
        ("models.b.h", "fmri.hrf.h"),
    ]
    # ``models.b.k`` has no image, although a new interface spells that path:
    # an added symbol that spells an old path is not that symbol.
    assert lens.removed == ("models.b.k",)
    assert lens.added == ("core.y.extra", "fmri.hrf.h2", "models.b.k")
    uses = (
        Use(symbol="models.a.f", place="1:2"),
        Use(symbol="models.b.h", place="3:4"),
        Use(symbol="models.b.k", place="5:6"),
    )
    (outcome,) = lens.apply({"dependent": uses})
    assert [(item.use.place, item.new) for item in outcome.renames] == [
        ("1:2", "core.x.f"),
        ("3:4", "fmri.hrf.h"),
    ]
    assert [item.use.symbol for item in outcome.unmigratable] == ["models.b.k"]
    assert "by models@0.1.0..core, fmri" in outcome.unmigratable[0].reason


def test_a_merge_maps_two_old_symbols_to_one_image() -> None:
    lens = _lens([("models.a.f", "core.x.f"), ("models.a.g", "core.x.f")])
    uses = (
        Use(symbol="models.a.f", place="a"),
        Use(symbol="models.a.g", place="b"),
    )
    (outcome,) = lens.apply({"dependent": uses})
    assert [item.new for item in outcome.renames] == ["core.x.f", "core.x.f"]
    assert outcome.unmigratable == ()


@pytest.mark.parametrize(
    ("pairs", "message"),
    [
        (
            [("models.a.f", "core.x.f"), ("models.a.f", "fmri.hrf.h")],
            "relates models.a.f to both core.x.f and fmri.hrf.h",
        ),
        ([("models.a.zz", "core.x.f")], "models.a.zz, which no old interface has"),
        ([("models.a.f", "core.x.zz")], "core.x.zz, which no new interface has"),
    ],
)
def test_a_relation_that_is_not_a_partial_function_on_known_paths_is_refused(
    pairs: list[tuple[str, str]], message: str
) -> None:
    with pytest.raises(LensError, match=message):
        _lens(pairs)


def test_summands_with_shared_paths_or_a_repeated_package_are_refused() -> None:
    clash = _interface("other", "1.0.0", "core.x.f")
    with pytest.raises(LensError, match="both have core.x.f"):
        DependencyLens.from_relation((SOURCE,), (CORE, clash), [], "l")
    again = _interface("core", "0.2.0", "core.z.q")
    with pytest.raises(LensError, match="names core twice"):
        DependencyLens.from_relation((SOURCE,), (CORE, again), [], "l")
    empty = DependencyLens.from_relation((SOURCE,), (), [], "l")
    assert empty.removed == tuple(sorted(s.path for s in SOURCE.symbols))
    assert empty.new_version is None


def test_between_is_from_relation_over_kept_paths_and_renames() -> None:
    old = _interface("w", "1.0.0", "w.m.f", "w.m.g", "w.m.gone")
    new = PackageInterface(
        package="w",
        version=Version.parse("2.0.0"),
        symbols=(
            old.symbols[0],
            old.symbols[1].with_(path="w.m.g2"),
            _interface("w", "2.0.0", "w.m.fresh").symbols[0],
        ),
    )
    lens = DependencyLens.between(old, new)
    same = DependencyLens.from_relation(
        (old,),
        (new,),
        [("w.m.f", "w.m.f"), ("w.m.g", "w.m.g2")],
        "w@1.0.0..2.0.0",
        package="w",
    )
    assert lens == same
    assert (lens.old_version, lens.new_version) == (
        Version.parse("1.0.0"),
        Version.parse("2.0.0"),
    )
    assert lens.removed == ("w.m.gone",)
    assert lens.added == ("w.m.fresh",)
    (outcome,) = lens.apply({"d": (Use(symbol="w.m.gone", place="p"),)})
    assert outcome.unmigratable[0].reason == (
        "w.m.gone was removed from w in 2.0.0 and has no replacement"
    )
    assert DependencyLens.from_json(lens.to_json()) == lens
