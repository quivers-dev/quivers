"""Incremental checking of a module graph, observed through the query log."""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.dsl.modules import ModuleSource, SourceModule, parse_module_path
from quivers.incremental.pipeline import ModuleBuild, specialization_key
from quivers.qiec.types import render_static
from quivers.incremental.store import ArtifactStore

MODULES = 10
"""The package's size: a chain of ten modules, each importing the previous."""


def module_text(
    index: int, scale: str | None = None, *, export_helper: bool = False
) -> str:
    """Module ``pkg.m<index>``: a private helper and an exported function."""
    head = f"import pkg.m{index - 1} as P\n\n" if index else ""
    first = f"    let y <- P.f{index - 1}(x)\n" if index else "    let y = x + 0.0\n"
    helper = "export define" if export_helper else "define"
    return (
        f"{head}{helper} p{index}(x : Real) : Real !{{}} =\n"
        f"    return x * {scale or f'{index + 1}.0'}\n\n"
        f"export define f{index}(x : Real) : Real !{{}} =\n"
        f"{first}"
        f"    let z <- p{index}(y)\n"
        f"    return z\n"
    )


class Package:
    """A loader over editable in-memory module texts."""

    def __init__(self) -> None:
        self.texts = {f"pkg.m{index}": module_text(index) for index in range(MODULES)}

    def find(self, path: tuple[str, ...]) -> tuple[ModuleSource, ...]:
        name = ".".join(path)
        if name not in self.texts:
            return ()
        return (
            ModuleSource(
                identity=SourceModule(path=parse_module_path(name)),
                label=f"{name.replace('.', '/')}.qvr",
                text=self.texts[name],
            ),
        )

    def available(self) -> tuple[str, ...]:
        return tuple(sorted(self.texts))


ROOT = f"pkg.m{MODULES - 1}"


def build_all(build: ModuleBuild) -> None:
    """Check every module and elaborate the root, as a full build does."""
    build.load(ROOT)
    for module in build.order.get(ROOT):
        build.check.get(module)
    build.hashes.get(ROOT)


def test_a_private_body_edit_rechecks_only_its_module() -> None:
    package = Package()
    build = ModuleBuild(package)
    build_all(build)
    assert set(build.executed("check")) == set(package.texts)
    before = build.hashes.get(ROOT)
    mark = len(build.engine.log)
    package.texts["pkg.m4"] = module_text(4, "50.0")
    assert build.reload("pkg.m4")
    build_all(build)
    assert build.executed("check", since=mark) == ("pkg.m4",)
    assert build.executed("parse", since=mark) == ("pkg.m4",)
    steps = [
        (event.action, event.query, event.key)
        for event in build.engine.events(since=mark)
    ]
    assert ("cutoff", "interface", "pkg.m4") in steps
    assert ("green", "check", "pkg.m5") in steps
    assert build.hashes.get(ROOT).module != before.module


def test_an_interface_change_rechecks_its_direct_importers_only() -> None:
    package = Package()
    build = ModuleBuild(package)
    build_all(build)
    mark = len(build.engine.log)
    package.texts["pkg.m4"] = module_text(4, export_helper=True)
    build.reload("pkg.m4")
    build_all(build)
    assert build.executed("check", since=mark) == ("pkg.m4", "pkg.m5")
    steps = [
        (event.action, event.query, event.key)
        for event in build.engine.events(since=mark)
    ]
    assert ("execute", "interface", "pkg.m4") in steps
    assert ("execute", "interface", "pkg.m5") not in steps
    assert ("green", "check", "pkg.m6") in steps


def test_a_comment_edit_reaches_no_check_and_no_hash() -> None:
    package = Package()
    build = ModuleBuild(package)
    build_all(build)
    before = build.hashes.get(ROOT)
    mark = len(build.engine.log)
    package.texts["pkg.m2"] = "# the third module\n" + package.texts["pkg.m2"]
    build.reload("pkg.m2")
    build_all(build)
    assert build.executed("check", since=mark) == ("pkg.m2",)
    assert build.hashes.get(ROOT).module == before.module


def test_an_unchanged_reload_does_nothing() -> None:
    package = Package()
    build = ModuleBuild(package)
    build_all(build)
    mark = len(build.engine.log)
    assert not build.reload("pkg.m3")
    build_all(build)
    assert build.executed("check", since=mark) == ()
    assert build.executed("elaborate", since=mark) == ()


def test_a_fresh_build_reuses_a_persisted_elaboration(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    first = ModuleBuild(Package(), store=store)
    build_all(first)
    second = ModuleBuild(Package(), store=store)
    build_all(second)
    assert second.executed("elaborate") == ()
    assert ("load", "elaborate", ROOT) in [
        (event.action, event.query, event.key) for event in second.engine.log
    ]
    assert second.hashes.get(ROOT) == first.hashes.get(ROOT)


def test_a_missing_module_is_refused() -> None:
    package = Package()
    del package.texts["pkg.m3"]
    build = ModuleBuild(package)
    with pytest.raises(Exception, match="no module pkg.m3"):
        build.load(ROOT)


def test_a_specialization_is_memoized_and_cut_off() -> None:
    package = Package()
    package.texts[ROOT] += "\ndefine ident[A : Type](x : A) : A !{} =\n    return x\n"
    build = ModuleBuild(package)
    build_all(build)
    key = specialization_key(ROOT, "ident", ("A=Real",))
    special = build.specialize.get(key)
    assert special.computation == "ident"
    assert render_static(special.type.result) == "Real"
    assert (
        build.specialize.get(specialization_key(ROOT, "ident", ("A=Real",))) is special
    )
    mark = len(build.engine.log)
    package.texts["pkg.m1"] = module_text(1, "20.0")
    build.reload("pkg.m1")
    build_all(build)
    build.specialize.get(key)
    steps = [
        (event.action, event.query, event.key)
        for event in build.engine.events(since=mark)
    ]
    assert ("execute", "elaborate", ROOT) in steps
    assert ("cutoff", "specialize", key) in steps
