"""An incremental build, a module's identity and a full build refuse alike."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from quivers.dsl import loads
from quivers.dsl.modules import FileSystemLoader, ModuleError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.incremental.identity import IdentityError, check_source
from quivers.incremental.pipeline import ModuleBuild

LIBRARY = """\
export signature Numbers
    define number() : Int !{}

export family Law : Type
    constructor A : Law
    constructor B : Law

export module Partial(P : Numbers)
    export define is_a(x : Law) : Bool !{} =
        case x
            A =>
                return true
"""

ROOT = """\
signature Numbers
    define number() : Int !{}

module Zero : Numbers
    export define number() : Int !{} =
        return 0

family Law : Type
    constructor A : Law
    constructor B : Law

"""

PARTIAL_BODY = """\
    export define is_a(x : Law) : Bool !{} =
        case x
            A =>
                return true
"""

REFUSED = {
    "an applied functor's case": (
        ROOT
        + "module Make(P : Numbers)\n"
        + PARTIAL_BODY
        + "\nmodule Made = Make(Zero)\n\n"
        "define main() : Bool !{} =\n    Made.is_a(A)\n",
        "qiec-coverage",
    ),
    "an unapplied functor's case": (
        ROOT + "module Make(P : Numbers)\n" + PARTIAL_BODY,
        "qiec-coverage",
    ),
    "a computation with a module parameter": (
        ROOT.replace("module Zero", "implicit module Zero")
        + "define is_a({module P : Numbers}, x : Law) : Bool !{} =\n"
        "    case x\n        A =>\n            return true\n\n"
        "define main() : Bool !{} =\n    is_a(A)\n",
        "qiec-coverage",
    ),
    "an applied functor's result type": (
        ROOT + "module Make(P : Numbers)\n"
        "    export define n() : Int !{} =\n        return true\n"
        "\nmodule Made = Make(Zero)\n",
        None,
    ),
    "an imported functor's case": (
        "import lib as L\n\nmodule Zero : L.Numbers\n"
        "    export define number() : Int !{} =\n        return 0\n\n"
        "module Made = L.Partial(Zero)\n",
        "qiec-coverage",
    ),
    "a nested module's case": (
        ROOT + "module Inner\n" + PARTIAL_BODY,
        "qiec-coverage",
    ),
}
"""Refused root modules by what refuses them, with the refusal's code where
the case is about one."""


def _full(source: str, folder: Path) -> str:
    """The refusal a full build of a root module raises, written as an identity's.

    Parameters
    ----------
    source : str
        The root module.
    folder : Path
        The folder that has its imports.

    Returns
    -------
    str
        ``FILE:LINE:COLUMN: [CODE] MESSAGE``.
    """
    with pytest.raises((QiecDiagnosticError, ModuleError)) as caught:
        loads(source, roots=(folder,), file_path=folder / "main.qvr")
    error = caught.value
    if isinstance(error, ModuleError):
        at = error.diagnostic.location
        return (
            f"{at.file}:{at.line}:{at.column}: [{error.code}] "
            f"{error.diagnostic.message}"
        )
    return f"{error.file}:{error.line}:{error.column}: [{error.code}] {error.message}"


def _incremental(source: str, folder: Path) -> None:
    """Build a root module's executable module through the query engine."""
    (folder / "main.qvr").write_text(source)
    pipeline = ModuleBuild(FileSystemLoader([folder]))
    pipeline.load("main")
    pipeline.elaborate.get("main")


def _identity(source: str, folder: Path) -> None:
    """Check a root module as `qvr hash` does."""
    check_source(
        source.encode(),
        module_name="main",
        file_path=str(folder / "main.qvr"),
        roots=(folder,),
    )


@pytest.mark.parametrize("build", [_incremental, _identity])
@pytest.mark.parametrize(("source", "code"), REFUSED.values(), ids=list(REFUSED))
def test_a_source_a_full_build_refuses_is_refused_alike(
    build: Callable[[str, Path], None], source: str, code: str | None, tmp_path: Path
) -> None:
    (tmp_path / "lib.qvr").write_text(LIBRARY)
    full = _full(source, tmp_path)
    if code is not None:
        assert f"[{code}]" in full
    with pytest.raises(IdentityError) as caught:
        build(source, tmp_path)
    assert str(caught.value) == full


@pytest.mark.parametrize("build", [_incremental, _identity])
def test_a_source_a_full_build_accepts_is_accepted(
    build: Callable[[str, Path], None], tmp_path: Path
) -> None:
    (tmp_path / "lib.qvr").write_text(LIBRARY)
    whole = PARTIAL_BODY + "            B =>\n                return false\n"
    source = (
        ROOT + "module Make(P : Numbers)\n" + whole + "\nmodule Made = Make(Zero)\n"
    )
    loads(source, roots=(tmp_path,), file_path=tmp_path / "main.qvr")
    build(source, tmp_path)
