"""Literate ``.qvr.md`` modules: tangling, imports, examples, and references.

A ``.qvr.md`` document is a module: its code blocks tangle in document order
to source whose lines are the document's, it imports and is imported like a
``.qvr`` file, its prose never enters a content hash, its example fences are
tests, and its prose references resolve like names in its code.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli import main

from quivers.dsl import Compiler
from quivers.dsl.literate import prose_references, scan_blocks, tangle
from quivers.dsl.modules import ModuleError, interpret, interpret_file, load_file_graph
from quivers.dsl.parser import ParseError
from quivers.incremental.identity import statements_digest
from quivers.literate import (
    check_references,
    compile_unit,
    declared_names,
    document_examples,
    document_units,
)
from quivers.packages.workspace import Workspace
from quivers.qiec.content_hash import module_hashes
from quivers.qiec.entries import invoke_entry
from quivers.testing import run_paths

FRONT_MATTER = """---
title: "Arithmetic: doubling and quadrupling"
description: "Compute 2 × n and 4 × n by repeated addition."
---

"""

ARITH = """# Arithmetic

Doubling adds a number to itself: {qvr:ref}`double`.

```qvr
export define double(n : Int) : Int !{} =
    return n + n
```

An illustration that is not code:

<!-- compile: false -->
```qvr
double(oops
```

Quadrupling doubles twice, by {qvr:ref}`quad`.

```qvr
export define quad(n : Int) : Int !{} =
    let d <- double(n)
    double(d)
```

```qvr example
expect quad(2) == 8
expect double(21) == 42
```
"""

USER = """Uses the literate module {qvr:ref}`A.quad`.

```qvr
import pkg.arith as A

define eight() : Int !{} =
    A.quad(2)
```
"""


def _project(root: Path) -> Path:
    (root / "pkg").mkdir(parents=True, exist_ok=True)
    (root / "pkg" / "arith.qvr.md").write_text(ARITH)
    (root / "user.qvr.md").write_text(USER)
    return root / "user.qvr.md"


def _checked(path: Path):
    flat = interpret_file(path)
    return flat, Compiler(flat.module).qiec_module


def test_the_tangle_keeps_every_code_line_on_its_document_line() -> None:
    source = tangle(ARITH)
    document = ARITH.split("\n")
    lines = source.split("\n")
    assert len(lines) == len(document)
    assert lines[5] == "export define double(n : Int) : Int !{} =" == document[5]
    assert lines[13] == ""  # the compile: false fragment is not code
    assert lines[25] == ""  # an example fence is a test, not code
    assert "Doubling" not in source


def test_front_matter_preserves_code_imports_hashes_and_examples(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    user = _project(tmp_path)
    arith = tmp_path / "pkg" / "arith.qvr.md"
    _, original = _checked(user)
    assert original is not None
    revised = FRONT_MATTER + ARITH.removeprefix("# Arithmetic\n\n")
    arith.write_text(revised, encoding="utf-8")
    user.write_text('---\ntitle: "Using arithmetic"\n---\n\n' + USER, encoding="utf-8")

    assert tangle(revised) == "\n" * 3 + tangle(ARITH)
    assert statements_digest(tangle(revised)) == statements_digest(tangle(ARITH))
    _, updated = _checked(user)
    assert updated is not None
    assert module_hashes(updated).module == module_hashes(original).module
    assert invoke_entry(updated, "eight").value == 8

    (example,) = document_examples(revised, str(arith))
    assert example.name == f"{arith}:28"
    assert main(["check", str(user)]) == 0
    assert main(["test", str(arith), "--no-cache"]) == 0
    assert "1 passed (0 cached)" in capsys.readouterr().out


def test_a_literate_module_is_imported_and_imports_like_a_qvr_module(
    tmp_path: Path,
) -> None:
    user = _project(tmp_path)
    (tmp_path / "plain.qvr").write_text(
        "import user as U\n\ndefine sixteen() : Int !{} =\n"
        "    let e <- U.eight()\n    return e + e\n"
    )
    (tmp_path / "user.qvr.md").write_text(
        USER.replace("define eight", "export define eight")
    )
    flat, module = _checked(user)
    assert module is not None
    assert invoke_entry(module, "eight").value == 8
    _, plain = _checked(tmp_path / "plain.qvr")
    assert plain is not None
    assert invoke_entry(plain, "sixteen").value == 16


def test_literate_package_discovers_pins_and_tests_its_modules(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "qvr.toml"
    manifest.write_text('[package]\nname = "pkg"\nversion = "0.1.0"\n')
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/arith.qvr.md").write_text(ARITH)
    user = tmp_path / "pkg/user.qvr.md"
    user.write_text(USER + "\n```qvr example\nexpect eight() == 8\n```\n")

    workspace = Workspace(tmp_path)
    workspace.lock()
    _, built = workspace.build()
    assert {module.path for module in built} == {"pkg.arith", "pkg.user"}
    assert main(["test", str(user), "--no-cache"]) == 0
    assert "1 passed (0 cached)" in capsys.readouterr().out


def test_literate_tests_resolve_imports_at_explicit_roots(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _project(tmp_path)
    suite = tmp_path / "examples"
    suite.mkdir()
    user = suite / "user.qvr.md"
    user.write_text(USER + "\n```qvr example\nexpect eight() == 8\n```\n")

    assert main(["test", str(user), "--no-cache"]) == 1
    assert "module-unknown" in capsys.readouterr().out
    assert main(["test", str(user), "--root", str(tmp_path), "--no-cache"]) == 0
    assert "1 passed (0 cached)" in capsys.readouterr().out


@pytest.mark.parametrize("header", ["", FRONT_MATTER], ids=["bare", "front-matter"])
def test_a_diagnostic_names_the_document_line(tmp_path: Path, header: str) -> None:
    _project(tmp_path)
    broken = header + USER.replace("A.quad(2)", "A.quadruple(2)")
    (tmp_path / "user.qvr.md").write_text(broken)
    with pytest.raises(ModuleError) as caught:
        interpret_file(tmp_path / "user.qvr.md")
    location = caught.value.diagnostic.location
    assert location is not None
    assert (location.line, location.column) == (7 + header.count("\n"), 6)
    assert str(location.file).endswith("user.qvr.md")


def test_a_qvr_and_a_qvr_md_of_one_path_are_ambiguous(tmp_path: Path) -> None:
    user = _project(tmp_path)
    (tmp_path / "pkg" / "arith.qvr").write_text(
        "export define double(n : Int) : Int !{} =\n    return n\n"
    )
    with pytest.raises(ModuleError) as caught:
        interpret_file(user)
    assert caught.value.code == "module-ambiguous-path"


def test_prose_is_excluded_from_every_hash(tmp_path: Path) -> None:
    _project(tmp_path)
    arith = tmp_path / "pkg" / "arith.qvr.md"
    _, before = _checked(arith)
    before_source = statements_digest(tangle(arith.read_text()))
    reworded = ARITH.replace(
        "Doubling adds a number to itself",
        "Doubling,\nwhich adds a number to itself,\nis linear",
    ).replace("# Arithmetic", "# Arithmetic, explained\n\nWith a longer preface.\n")
    arith.write_text(reworded)
    _, after = _checked(arith)
    assert before is not None and after is not None
    assert module_hashes(after).module == module_hashes(before).module
    assert statements_digest(tangle(reworded)) == before_source
    arith.write_text(ARITH.replace("return n + n", "return n + n + 0"))
    _, changed = _checked(arith)
    assert changed is not None
    assert module_hashes(changed).module != module_hashes(before).module


def test_example_fences_are_tests_named_by_their_lines(tmp_path: Path) -> None:
    _project(tmp_path)
    arith = tmp_path / "pkg" / "arith.qvr.md"
    (example,) = document_examples(ARITH, str(arith))
    assert example.name == f"{arith}:25"
    report = run_paths([arith])
    (module,) = report.modules
    assert [(item.kind, item.status) for item in module.results] == [
        ("example", "passed")
    ]
    arith.write_text(
        ARITH.replace("expect double(21) == 42", "expect double(21) == 43")
    )
    (module,) = run_paths([arith]).modules
    (result,) = module.results
    assert result.status == "failed"
    assert "line 27" in result.message


def test_a_malformed_example_fence_is_refused_at_its_line() -> None:
    with pytest.raises(ParseError, match="doc.qvr.md:3"):
        document_examples(
            "Text\n\n```qvr example\ndefine x() : Int !{} =\n    return 1\n```\n",
            "doc.qvr.md",
        )


def test_the_scanner_reads_modes_examples_and_includes() -> None:
    text = (
        "```qvr\nx\n```\n\n<!-- compile: false -->\n```qvr\ny\n```\n\n"
        "```qvr example\nexpect 1 == 1\n```\n\n"
        '```qvr\n--8<-- "docs/examples/source/pcfg.qvr"\n```\n'
    )
    literate = [
        (block.line, block.mode, block.include)
        for block in scan_blocks(text, literate=True)
    ]
    assert literate == [
        (1, "cumulative", ""),
        (6, "false", ""),
        (10, "example", ""),
        (14, "cumulative", "docs/examples/source/pcfg.qvr"),
    ]
    plain = [block.mode for block in scan_blocks(text, literate=False)]
    assert plain == ["standalone", "false", "example", "standalone"]


def test_prose_references_resolve_like_code(tmp_path: Path) -> None:
    user = _project(tmp_path)
    graph = load_file_graph(user)
    flat = interpret(graph)
    module = Compiler(flat.module).qiec_module
    references = prose_references(USER)
    assert [item.target for item in references] == ["A.quad"]
    assert check_references(references, graph, declared_names(flat, module)) == ()


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("A.quadruple", "quadruple"),
        ("eleven", "names no declaration"),
        ("B.quad", "names no declaration"),
    ],
)
def test_a_broken_prose_reference_fails_with_its_location(
    tmp_path: Path, target: str, message: str
) -> None:
    user = _project(tmp_path)
    text = USER.replace("{qvr:ref}`A.quad`", "{qvr:ref}`" + target + "`")
    user.write_text(text)
    graph = load_file_graph(user)
    flat = interpret(graph)
    module = Compiler(flat.module).qiec_module
    (problem,) = check_references(
        prose_references(text), graph, declared_names(flat, module)
    )
    assert (problem.reference.line, problem.reference.column) == (1, 35)
    assert message in problem.message


def test_a_reference_inside_a_fence_is_code_not_prose() -> None:
    text = "```text\n{qvr:ref}`nothing`\n```\n{qvr:ref}`G.Item`\n"
    assert [(item.target, item.line) for item in prose_references(text)] == [
        ("G.Item", 4)
    ]


def test_a_generated_member_is_a_valid_reference(tmp_path: Path) -> None:
    document = tmp_path / "grammar.qvr.md"
    document.write_text(
        "Terms compare with {qvr:ref}`Term.eq`.\n\n```qvr\n"
        "family Term : Type deriving (Eq)\n"
        "    constructor Leaf : Term\n"
        "    constructor Node : Term * Term -> Term\n```\n"
    )
    graph = load_file_graph(document)
    flat = interpret(graph)
    module = Compiler(flat.module).qiec_module
    text = document.read_text()
    assert (
        check_references(prose_references(text), graph, declared_names(flat, module))
        == ()
    )
    broken = text.replace("Term.eq", "Term.equal")
    (problem,) = check_references(
        prose_references(broken), graph, declared_names(flat, module)
    )
    assert problem.reference.target == "Term.equal"


def test_a_document_compiles_as_its_units(tmp_path: Path) -> None:
    guide = tmp_path / "guide.md"
    guide.write_text(
        "A first block.\n\n<!-- compile: cumulative -->\n```qvr\n"
        "define one() : Int !{} =\n    return 1\n```\n\nThen:\n\n"
        "<!-- compile: cumulative -->\n```qvr\ndefine two() : Int !{} =\n"
        "    let a <- one()\n    return a + a\n```\n\n```qvr\n"
        "define alone() : Int !{} =\n    return 3\n```\n"
    )
    units = document_units(guide)
    assert [(unit.line, unit.blocks, unit.routes) for unit in units] == [
        (4, (4, 12), ("module",)),
        (18, (18,), ("module",)),
    ]
    for unit in units:
        compile_unit(unit)
    guide.write_text(guide.read_text().replace("let a <- one()", "let a <- zero()"))
    (chain, _) = document_units(guide)
    with pytest.raises(Exception, match=str(guide)) as caught:
        compile_unit(chain)
    assert "13" in str(caught.value.__cause__)


def test_a_qiec_unit_lowers_through_its_module_graph(tmp_path: Path) -> None:
    (tmp_path / "arith.qvr").write_text(
        "export define double(n : Int) : Int !{} =\n    return n + n\n"
    )
    guide = tmp_path / "guide.md"
    guide.write_text(
        "<!-- compile: qiec -->\n```qvr\nimport arith\n\n"
        "define four() : Int !{} =\n    let a <- arith.double(2)\n    return a\n```\n"
    )
    (unit,) = document_units(guide)
    assert "qiec" in unit.routes
    compile_unit(unit)
    guide.write_text(guide.read_text().replace("arith.double", "arith.triple"))
    (unit,) = document_units(guide)
    with pytest.raises(Exception, match=str(guide)) as caught:
        compile_unit(unit)
    assert isinstance(caught.value.__cause__, ModuleError)
