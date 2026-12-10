"""A program lowered once under a placeholder name, then named.

`lower_once` records every digest that depends on the placeholder module name;
`PlaceholderLowering.named` re-derives them under a real name. The named result
must equal lowering the module under that name directly, so the hashes stored
in experiment records and lockfiles do not depend on which route made it.
"""

from __future__ import annotations

import ast
import hashlib
import json
import shutil
from pathlib import Path
from typing import cast

import pytest

import quivers.qiec.serialization as serialization
from quivers.cli import main
from quivers.dsl import Module, parse
from quivers.dsl.modules import interpret_file
from quivers.dsl.qiec_lowering import (
    CheckedQvrQiec,
    PlaceholderLowering,
    _lower_qvr_with_companions,
    placeholder_name,
)
from quivers.modeling.model import Model, lower_once
from quivers.modeling.source import ProgramSource
from quivers.qiec.digests import Rederivation, Renaming, recording_name
from quivers.qiec.module_names import renamed

from tests.cli.test_module_cache import FIT

_ROOT = Path(__file__).resolve().parents[2]
_KEY = "0123456789abcdef" * 4

_PATTERNS = """\
family Color : Type
    constructor Red : Color
    constructor Green : Color

family Term : Type
    constructor Var : Int -> Term
    constructor Lam : Term -> Term
    constructor App : Term * Term -> Term

define wide(a : Color, b : Color) : Real !{} =
    case (a, b)
        (Red, _) =>
            return 1.0
        (_, Red) =>
            return 2.0
        _ =>
            return 0.5

define shape(t : Term, k : Int) : Real !{} =
    case t
        App(Lam(body), Var(n)) if n > k =>
            return 1.5
        Var(0) =>
            return 3.5
        _ =>
            return 0.25
"""


def _fit_project(tmp_path: Path) -> Path:
    """Write the fit program and its table.

    Parameters
    ----------
    tmp_path : Path
        The project directory.

    Returns
    -------
    Path
        The module file.
    """
    (tmp_path / "vocab.tsv").write_text("piece\tp\np a\t0.25\n")
    module = tmp_path / "fit.qvr"
    module.write_text(FIT, encoding="utf-8")
    return module


def _modules(tmp_path: Path) -> dict[str, tuple[Module, str]]:
    """Programs whose lowerings carry the module name in different ways.

    Parameters
    ----------
    tmp_path : Path
        A directory for the fit program's table.

    Returns
    -------
    dict
        Each program's flat module and the file it is lowered at.
    """
    fit = _fit_project(tmp_path)
    scores = _ROOT / "docs" / "examples" / "qiec" / "typed-score-bindings.qvr"
    return {
        "relation table": (interpret_file(fit).module, str(fit)),
        "relation scores": (interpret_file(scores).module, str(scores)),
        "generated selectors": (parse(_PATTERNS), "patterns.qvr"),
    }


@pytest.mark.parametrize(
    "program", ["relation table", "relation scores", "generated selectors"]
)
def test_a_named_lowering_is_the_lowering_under_that_name(
    program: str, tmp_path: Path
) -> None:
    module, file_path = _modules(tmp_path)[program]
    once = lower_once(module, key=_KEY, program=_KEY, file_path=file_path)
    assert once.gap is None
    for name in ("source", "study"):
        checked, gap = once.named(name)
        assert gap is None
        assert checked == _lower_qvr_with_companions(
            module, module_name=name, file_path=file_path
        )


def test_generated_selector_names_are_renamed_by_their_prefix() -> None:
    module = parse(_PATTERNS)
    once = lower_once(module, key=_KEY, program=_KEY, file_path="patterns.qvr")
    selectors = [
        family.name
        for family in once.checked.module.families
        if family.name.startswith("__select_")
    ]
    assert selectors
    checked, _ = once.named("source")
    renamed_selectors = {
        family.name
        for family in checked.module.families
        if family.name.startswith("__select_")
    }
    assert renamed_selectors.isdisjoint(selectors)


def test_an_unrecorded_fingerprint_breaks_the_naming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a relation score's handler identity hashes a fingerprint of its
    # relation, whose weight parameters depend on the module name
    module, file_path = _modules(tmp_path)["relation scores"]
    direct = _lower_qvr_with_companions(
        module, module_name="source", file_path=file_path
    )
    monkeypatch.setattr(
        serialization,
        "digest_text",
        lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )
    once = lower_once(module, key=_KEY, program=_KEY, file_path=file_path)
    checked, _ = once.named("source")
    assert checked != direct


def test_a_renaming_rewrites_names_digests_and_their_prefixes() -> None:
    recorded, fresh = "ab" * 32, "cd" * 32
    renaming = Renaming(
        placeholder="unnamed_p",
        name="study",
        digests=(Rederivation(recorded=recorded, renamed=fresh),),
    )
    assert renamed("unnamed_p.score", renaming) == "study.score"
    assert renamed(f"qiec:handler:{recorded}", renaming) == f"qiec:handler:{fresh}"
    assert renamed(f"__select_{recorded[:16]}", renaming) == f"__select_{fresh[:16]}"
    assert renamed(("unnamed_p", 3, None), renaming) == ("study", 3, None)


def test_a_fragment_left_of_a_recorded_digest_is_refused() -> None:
    renaming = Renaming(
        placeholder="unnamed_p",
        name="study",
        digests=(Rederivation(recorded="ab" * 32, renamed="cd" * 32),),
    )
    with pytest.raises(ValueError, match="'abababab'"):
        renamed("instance:abababab", renaming)


def test_a_part_the_walk_cannot_see_into_is_refused() -> None:
    renaming = Renaming(placeholder="unnamed_p", name="study", digests=())
    with pytest.raises(TypeError, match="Path"):
        renamed(cast(tuple[str, ...], (Path("unnamed_p"),)), renaming)


def test_the_placeholder_spells_no_hex_digits() -> None:
    placeholder = placeholder_name(_KEY, 0x1F)
    assert placeholder == "unnamed_" + "ghijklmnopqrstuv" * 4 + "_hv"
    assert not any(
        c in "0123456789abcdef" for c in placeholder.removeprefix("unnamed_")
    )


def test_a_placeholder_is_recorded_once_per_process() -> None:
    placeholder = placeholder_name(_KEY, 10**9)
    with recording_name(placeholder):
        pass
    with pytest.raises(RuntimeError, match="recorded before"):
        with recording_name(placeholder):
            pass


def test_a_program_lowered_twice_in_one_process_is_named_exactly() -> None:
    # the structural families of a signature are memoized by module name,
    # so a second lowering under a reused placeholder would read identities
    # its recording never saw
    path = _ROOT / "tests" / "fixtures" / "notation" / "lexicon_notation.qvr"
    module = interpret_file(path).module
    direct = _lower_qvr_with_companions(
        module, module_name="source", file_path=str(path)
    )
    for _ in range(2):
        checked, gap = lower_once(
            module, key=_KEY, program=_KEY, file_path=str(path)
        ).named("source")
        assert gap is None
        assert checked == direct


def test_a_model_refuses_the_lowering_of_another_program(tmp_path: Path) -> None:
    module = _fit_project(tmp_path)
    source = ProgramSource.of_file(module)
    other = lower_once(
        parse(_PATTERNS), key=_KEY, program=_KEY, file_path="patterns.qvr"
    )
    with pytest.raises(ValueError, match="another program"):
        Model(source, entry="draw", lowering=other)


def _run(module: Path, capsys: pytest.CaptureFixture[str]) -> list[dict[str, str]]:
    """Run the fit experiment and read each point's hashes.

    Parameters
    ----------
    module : Path
        The module file.
    capsys : pytest.CaptureFixture
        Captured output.

    Returns
    -------
    list of dict
        Each point's entry, point, and experiment hashes.
    """
    capsys.readouterr()
    assert main(["experiment", "run", f"{module}:fitted", "--json"]) == 0
    run = json.loads(capsys.readouterr().out)
    return [
        {
            "entry": point["record"]["inputs"]["entry_hash"],
            "point": point["record"]["hash"],
            "experiment": point["record"]["experiment_hash"],
        }
        for point in run["points"]
    ]


def test_experiment_records_keep_the_hashes_of_lowering_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _fit_project(tmp_path)
    (tmp_path / ".qvr").mkdir()

    def direct(
        _lowering: PlaceholderLowering, module_name: str
    ) -> tuple[CheckedQvrQiec, None]:
        return (
            _lower_qvr_with_companions(
                interpret_file(module).module,
                module_name=module_name,
                file_path=str(module),
            ),
            None,
        )

    with monkeypatch.context() as patched:
        patched.setattr(PlaceholderLowering, "named", direct)
        expected = _run(module, capsys)
    shutil.rmtree(tmp_path / ".qvr")
    (tmp_path / ".qvr").mkdir()
    assert _run(module, capsys) == expected


def _digest_imports(path: Path) -> list[str]:
    """The identity digest algorithms a source file imports.

    Parameters
    ----------
    path : Path
        A Python source file.

    Returns
    -------
    list of str
        Each import of ``blake3``, of ``hashlib`` as a whole, or of a SHA
        function from ``hashlib``, as ``file:line``.
    """
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
            if any(name in ("hashlib", "blake3") for name in names):
                found.append(f"{path.name}:{node.lineno}")
        elif isinstance(node, ast.ImportFrom) and node.module in ("hashlib", "blake3"):
            names = [alias.name for alias in node.names]
            if node.module == "blake3" or any(
                name.startswith("sha") or name == "new" for name in names
            ):
                found.append(f"{path.name}:{node.lineno}")
    return found


def test_every_kernel_digest_is_made_where_it_is_recorded() -> None:
    sources = _ROOT / "src" / "quivers"
    escaped = [
        site
        for package in ("dsl", "qiec")
        for path in sorted((sources / package).rglob("*.py"))
        if path != sources / "qiec" / "digests.py"
        for site in _digest_imports(path)
    ]
    assert escaped == []


def test_the_digest_scan_sees_each_import_form(tmp_path: Path) -> None:
    for line in (
        "import hashlib",
        "import blake3",
        "from hashlib import sha256",
        "from hashlib import new",
        "from blake3 import blake3",
    ):
        source = tmp_path / "module.py"
        source.write_text(line + "\n", encoding="utf-8")
        assert _digest_imports(source) == ["module.py:1"]
    source.write_text("from hashlib import blake2b\n", encoding="utf-8")
    assert _digest_imports(source) == []
