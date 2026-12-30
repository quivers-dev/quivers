"""A fit's source digest covers the statements its entry reaches, and no others.

A fit is keyed by the content hash of its entry and by the alpha-normalized
source hashes of the statements the entry reaches, in the root module and in
every imported module, as a run or a draw is keyed by its entry's
declaration hash alone. Removing another program, adding an unrelated
declaration, or editing an imported statement the entry does not reach
leaves the digest, the fit key, and an experiment's point hash unchanged;
editing anything the entry reaches, through an import included, changes
them. A scope that leaves out an imported statement the entry reaches is
caught by the same check.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from quivers.dsl.modules.graph import ModuleGraph
from quivers.dsl.modules.identity import ModuleIdentity
from quivers.experiments import plan_experiment
from quivers.incremental import identity
from quivers.incremental.fits import FitCache, _entry_source_digest, entry_source_digest
from quivers.incremental.identity import IdentityError, entry_statements
from quivers.incremental.store import ArtifactStore
from quivers.modeling import Model, VariationalMethod
from quivers.modeling.source import ModuleText, ProgramSource

from tests.experiments._support import pin_of

LIB = """\
export define base_scale() : Real !{} =
    return 1.0

export define unused() : Real !{} =
    return 2.0
"""

ROOT = """\
import lib as L

object Obs : FinSet 4

program first(scale : Real, y : Real[Fin Obs]) : Obs -> Real 1
    let s <- L.base_scale()
    let sd = scale * s
    let a <- sample Normal(loc=0.0, scale=sd)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a

program second(scale : Real, y : Real[Fin Obs]) : Obs -> Real 1
    let a <- sample Normal(loc=0.0, scale=scale)
    observe y : Obs <- Normal(loc=a, scale=0.5)
    return a
"""

EXPERIMENTS = """
experiment fit_first
    program first
    fix scale = 1.0
    data y <- "y.json" {pin}
    infer svi(steps = 5, draws = 5)
    seed 3

experiment fit_second
    program second
    fix scale = 1.0
    data y <- "y.json" {pin}
    infer svi(steps = 5, draws = 5)
    seed 3
"""

WITHOUT_SECOND = ROOT.split("program second")[0]
UNRELATED = ROOT + "\ndefine other() : Real !{} =\n    return 3.0\n"
UNREACHED_IMPORT = LIB.replace("return 2.0", "return 5.0")
REACHED_IMPORT = LIB.replace("return 1.0", "return 5.0")
REACHED_ROOT = ROOT.replace(
    "scale=0.5)\n    return a\n\nprogram second",
    "scale=0.25)\n    return a\n\nprogram second",
)
COMMENTED = ROOT.replace("object Obs", "# the observations\nobject Obs")


@pytest.fixture(autouse=True)
def _fresh_digests() -> Iterator[None]:
    """Clear the digest cache, so a patched scope is read afresh."""
    _entry_source_digest.cache_clear()
    yield
    _entry_source_digest.cache_clear()


def _source(root: str = ROOT, lib: str = LIB) -> ProgramSource:
    return ProgramSource(root=root, modules=(ModuleText(path="lib", text=lib),))


def _digest(root: str = ROOT, lib: str = LIB, entry: str = "first") -> str:
    return entry_source_digest(_source(root, lib), entry)


UNREACHED = [
    pytest.param(WITHOUT_SECOND, LIB, id="another-program-removed"),
    pytest.param(UNRELATED, LIB, id="unrelated-define-added"),
    pytest.param(ROOT, UNREACHED_IMPORT, id="unreached-imported-define-edited"),
    pytest.param(COMMENTED, LIB, id="comment-added"),
]

REACHED = [
    pytest.param(REACHED_ROOT, LIB, id="entry-edited"),
    pytest.param(ROOT, REACHED_IMPORT, id="imported-define-edited"),
]


@pytest.mark.parametrize(("root", "lib"), UNREACHED)
def test_an_edit_the_entry_does_not_reach_keeps_the_digest(root: str, lib: str) -> None:
    assert _digest(root, lib) == _digest()


@pytest.mark.parametrize(("root", "lib"), REACHED)
def test_an_edit_the_entry_reaches_changes_the_digest(root: str, lib: str) -> None:
    assert _digest(root, lib) != _digest()


def test_the_other_program_has_its_own_scope() -> None:
    # the second program reads nothing from the library
    assert _digest(entry="second") != _digest()
    assert _digest(ROOT, REACHED_IMPORT, entry="second") == _digest(entry="second")


def test_the_reached_statements_cross_the_import() -> None:
    graph = _source().graph()
    reached = entry_statements(graph, "first")
    paths = {
        ".".join(getattr(file, "path", ())): indices
        for file, indices in reached.items()
    }
    # the import, the object, and the program in the root; the one define in lib
    assert paths == {"main": (0, 1, 2), "lib": (0,)}


def test_an_entry_no_statement_declares_is_refused() -> None:
    with pytest.raises(IdentityError, match="nowhere"):
        entry_statements(_source().graph(), "nowhere")


def test_a_scope_missing_an_imported_statement_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def root_only(
        graph: ModuleGraph, entry: str
    ) -> dict[ModuleIdentity, tuple[int, ...]]:
        reached = entry_statements(graph, entry)
        return {
            file: indices for file, indices in reached.items() if file == graph.root
        }

    monkeypatch.setattr(identity, "entry_statements", root_only)
    _entry_source_digest.cache_clear()
    # the over-narrow scope misses the edit the reached check exists for
    assert _digest(ROOT, REACHED_IMPORT) == _digest()


def _method() -> VariationalMethod:
    return VariationalMethod(num_steps=5, seed=0)


def _key(cache: FitCache, root: str, lib: str = LIB) -> str:
    model = Model(_source(root, lib), entry="first")
    data = {"scale": torch.tensor(1.0), "y": torch.tensor([0.1, 0.2, 0.3, 0.4])}
    return cache.fit_key(model, data, method=_method(), seed=0, prior_seed=1).digest()


@pytest.fixture
def cache(tmp_path: Path) -> FitCache:
    return FitCache(ArtifactStore(tmp_path / "store"))


@pytest.mark.parametrize(("root", "lib"), UNREACHED)
def test_the_fit_key_ignores_an_unreached_edit(
    cache: FitCache, root: str, lib: str
) -> None:
    assert _key(cache, root, lib) == _key(cache, ROOT)


@pytest.mark.parametrize(("root", "lib"), REACHED)
def test_the_fit_key_sees_a_reached_edit(cache: FitCache, root: str, lib: str) -> None:
    assert _key(cache, root, lib) != _key(cache, ROOT)


def _planned_hash(directory: Path, root: str, lib: str = LIB) -> str:
    directory.mkdir()
    (directory / "y.json").write_text("[0.1, 0.2, 0.3, 0.4]\n")
    (directory / "lib.qvr").write_text(lib)
    experiments = EXPERIMENTS
    if "program second" not in root:
        experiments = experiments.split("experiment fit_second")[0]
    path = directory / "main.qvr"
    path.write_text(root + experiments.replace("{pin}", pin_of(directory / "y.json")))
    plan = plan_experiment(path, "fit_first")
    return plan.points[0].hash


@pytest.mark.parametrize(("root", "lib"), UNREACHED)
def test_an_experiment_point_ignores_an_unreached_edit(
    tmp_path: Path, root: str, lib: str
) -> None:
    assert _planned_hash(tmp_path / "edited", root, lib) == _planned_hash(
        tmp_path / "base", ROOT
    )


@pytest.mark.parametrize(("root", "lib"), REACHED)
def test_an_experiment_point_sees_a_reached_edit(
    tmp_path: Path, root: str, lib: str
) -> None:
    assert _planned_hash(tmp_path / "edited", root, lib) != _planned_hash(
        tmp_path / "base", ROOT
    )


def _planned_literate_hash(directory: Path, root: str, *blocks: str) -> str:
    """The fit's point hash when the root module is a literate document.

    Parameters
    ----------
    directory : Path
        A fresh directory for the document, its library, and its data.
    root : str
        The root module's code, woven into the document's first block.
    *blocks : str
        The code of further blocks, each after a paragraph of prose.

    Returns
    -------
    str
        The hash of the first point of ``fit_first``.
    """
    directory.mkdir()
    (directory / "y.json").write_text("[0.1, 0.2, 0.3, 0.4]\n")
    (directory / "lib.qvr").write_text(LIB)
    experiments = EXPERIMENTS.replace("{pin}", pin_of(directory / "y.json"))
    document = "# A study\n\nThe programs.\n\n```qvr\n" + root + experiments + "```\n"
    for block in blocks:
        document += "\nMore code.\n\n```qvr\n" + block + "```\n"
    path = directory / "main.qvr.md"
    path.write_text(document)
    return plan_experiment(path, "fit_first").points[0].hash


ADDED_DEFINES = """\
define widened(x : Real) : Real !{} =
    return x * 2.0

define widened_scale() : Real !{} =
    let w <- widened(1.0)
    return w
"""


def test_defines_added_to_a_literate_module_keep_an_unreaching_fit(
    tmp_path: Path,
) -> None:
    assert _planned_literate_hash(
        tmp_path / "edited", ROOT, ADDED_DEFINES
    ) == _planned_literate_hash(tmp_path / "base", ROOT)


def test_an_edit_a_literate_fit_reaches_changes_its_hash(tmp_path: Path) -> None:
    assert _planned_literate_hash(
        tmp_path / "edited", REACHED_ROOT, ADDED_DEFINES
    ) != _planned_literate_hash(tmp_path / "base", ROOT, ADDED_DEFINES)
