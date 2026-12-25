"""The `std.data` list and option families are read by their shape.

Generated members read `std.data`'s ``List`` and ``Option`` by their
constructors: one nullary constructor and one taking the element (and the
rest of the list). A `std.data` whose families have another shape, such as
a source written for an earlier grammar in which ``Cons : A * List[A]``
takes one product field, is refused at the family's declaration in the file
that declares it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import quivers.dsl.modules.sources as sources
from quivers.dsl.loading import load
from quivers.dsl.modules.loader import StandardLibraryLoader
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

_LIST = """export family List[A : Type] : Type
    constructor Nil : List[A]
    constructor Cons : A, List[A] -> List[A]
"""

_OPTION = """export family Option[A : Type] : Type
    constructor None : Option[A]
    constructor Some : A -> Option[A]
"""


def _standard_library(tmp_path: Path, data: str) -> Path:
    """Write a standard library whose `std/data.qvr` is the given source.

    Parameters
    ----------
    tmp_path : Path
        Where the library goes, outside the source tree.
    data : str
        The source of `std/data.qvr`.

    Returns
    -------
    Path
        The library's root.
    """
    root = tmp_path / "stdlib"
    (root / "std").mkdir(parents=True)
    (root / "std" / "data.qvr").write_text(data, encoding="utf-8")
    return root


def _load_importing_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, root: Path
) -> None:
    """Load a module that imports `std.data` from the given standard library.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Points module loading at ``root``.
    tmp_path : Path
        Where the importing module is written.
    root : Path
        The standard library to load.
    """
    monkeypatch.setattr(
        sources, "StandardLibraryLoader", lambda: StandardLibraryLoader(root)
    )
    main = tmp_path / "project" / "main.qvr"
    main.parent.mkdir()
    main.write_text("import std.data\n\nobject X : FinSet 2\n", encoding="utf-8")
    load(main)


def _declaration_line(root: Path, family: str) -> int:
    """The line of `std/data.qvr` that declares a family.

    Parameters
    ----------
    root : Path
        The standard library.
    family : str
        The family's name.

    Returns
    -------
    int
        The 1-based line of ``export family <family>[``.
    """
    lines = (root / "std" / "data.qvr").read_text(encoding="utf-8").splitlines()
    return next(
        index
        for index, line in enumerate(lines, start=1)
        if line.startswith(f"export family {family}[")
    )


def test_families_of_the_shape_members_read_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = _standard_library(tmp_path, _LIST + "\n" + _OPTION)
    _load_importing_data(monkeypatch, tmp_path, root)


def test_a_list_whose_cons_takes_one_product_field_is_refused_at_its_family(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # the 0.97 spelling of Cons, read at this grammar: one field, a product
    old = _LIST.replace("A, List[A] -> List[A]", "A * List[A] -> List[A]")
    root = _standard_library(tmp_path, _OPTION + "\n" + old)
    with pytest.raises(QiecDiagnosticError) as raised:
        _load_importing_data(monkeypatch, tmp_path, root)
    error = raised.value
    assert error.code == "qiec-index"
    assert Path(error.file) == root / "std" / "data.qvr"
    assert error.line == _declaration_line(root, "List")
    assert (
        "the family 'std.data.List' must have one nullary constructor and one "
        "taking 2 fields, but it declares std.data.Nil (0 fields), "
        "std.data.Cons (1 field)"
    ) in str(error)


def test_a_list_with_a_third_constructor_is_refused_at_its_family(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # one nullary and one two-field constructor are present, so only the
    # count of constructors tells this family from the one members read
    extended = _LIST + "    constructor Single : A -> List[A]\n"
    root = _standard_library(tmp_path, _OPTION + "\n" + extended)
    with pytest.raises(QiecDiagnosticError) as raised:
        _load_importing_data(monkeypatch, tmp_path, root)
    error = raised.value
    assert Path(error.file) == root / "std" / "data.qvr"
    assert error.line == _declaration_line(root, "List")
    assert "std.data.Single (1 field)" in str(error)
