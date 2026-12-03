"""The generated ``Show`` instances print through the active notations.

A program that opens notations gets ``Sig.S.show`` generated from them:
ordinary QIEC code that runs on the reference machine and prints exactly
what the host printer prints (with bound variables named by level). The
differential test compares the two on seeded random terms of every
constructor; the generated text also reads back to the term it printed.
"""

from __future__ import annotations

import random
from pathlib import Path

import didactic.api as dx
import pytest

from quivers.dsl import parse
from quivers.dsl.ast_nodes.notation import NameSpellingsDecl
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.notation import print_term, show
from quivers.dsl.notation.elaborate import expand_notation
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.notation.elaborate import notation_program, quote
from quivers.dsl.notation.syntax_values import SyntaxValue
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.execution import run_named
from quivers.qiec.module import QiecModule
from quivers.structural.families import signature_families
from quivers.testing.runner import run_module
from tests.dsl.notation._support import ACTIVE, LAMBDA_SOURCE, T, V, random_term

SEED = 4822
SAMPLES = 60
DEPTH = 4

SOURCE = LAMBDA_SOURCE + "\nopen notation LambdaNotation\n"
PROGRAM = notation_program(parse(SOURCE).statements, file="s.qvr")
TABLE = PROGRAM.table(ACTIVE, file="s.qvr", line=0, col=0)
FAMILIES = signature_families(PROGRAM.syntaxes["Lambda"].signature, "shown")


@pytest.fixture(scope="module")
def module() -> QiecModule:
    return lower_qvr_to_qiec(parse(SOURCE), module_name="shown", file_path="s.qvr")


def _show(module: QiecModule, term: object) -> str:
    value = run_named(module, "Lambda.Term.show", (FAMILIES.value(term, "Term"),)).value
    assert isinstance(value, str)
    return value


def test_the_generated_show_prints_in_the_notation(module: QiecModule) -> None:
    term = T("Lam", T("Lam", T("App", V(1), T("App", V(1), V(0)))))
    assert _show(module, term) == "λx0. λx1. x0 (x0 x1)"


def test_the_generated_show_agrees_with_the_host_printer(module: QiecModule) -> None:
    rng = random.Random(SEED)
    for _ in range(SAMPLES):
        term = random_term(rng, DEPTH, 0)
        expected = print_term(term, TABLE, "Lambda", "Term", naming="level")
        shown = _show(module, term)
        assert shown == expected
        assert quote(PROGRAM, ACTIVE, shown).term() == term


def test_without_an_open_notation_the_signature_show_is_generated() -> None:
    module = lower_qvr_to_qiec(
        parse(LAMBDA_SOURCE), module_name="shown", file_path="s.qvr"
    )
    term = T("Lam", T("App", V(0), V(0)))
    value = run_named(module, "Lambda.Term.show", (FAMILIES.value(term, "Term"),)).value
    assert value == "Lam(x0. App(x0, x0))"


def test_the_root_modules_open_notations_decide_the_programs_show() -> None:
    middle = "import lam as L\n\nopen notation L\n\nexport define unit() : Int !{} =\n    return 0\n"
    for root, expected in (
        ("import lam as L\nimport middle as M\n\nopen notation L\n", "λx0. x0 x0"),
        ("import lam as L\nimport middle as M\n", None),
    ):
        flat = interpret_source(
            root, loader=MappingLoader({"lam": LAMBDA_SOURCE, "middle": middle})
        )
        module = lower_qvr_to_qiec(flat.module, module_name="shown", file_path="r.qvr")
        program = notation_program(flat.module.statements, file="r.qvr")
        families = signature_families(program.syntaxes["lam:Lambda"].signature, "shown")
        term = T("lam:Lam", T("lam:App", V(0), V(0)))
        value = run_named(
            module, "lam:Lambda.Term.show", (families.value(term, "Term"),)
        ).value
        if expected is None:
            # The signature's own show, not the notation the dependency opened.
            assert isinstance(value, str) and "λ" not in value
        else:
            assert value == expected


def test_a_failing_test_reports_terms_in_the_open_notation(tmp_path: Path) -> None:
    source = SOURCE + (
        "\ndefine left() : Lambda.Term !{} =\n    return [| λx. x x |]\n\n"
        "define right() : Lambda.Term !{} =\n    return [| λx. x |]\n\n"
        'test "terms" =\n    expect left() == right()\n'
    )
    path = tmp_path / "terms.qvr"
    path.write_text(source, encoding="utf-8")
    report = run_module(path)
    (result,) = report.results
    assert result.status == "failed"
    assert "λx0. x0 x0" in result.message and "λx0. x0" in result.message


@pytest.mark.parametrize(
    ("root", "expected"),
    [
        ("import lam as L\n", "L.Lam(x0. L.App(x0, x0))"),
        ("import lam\n", "lam.Lam(x0. lam.App(x0, x0))"),
        ("import lam as L\n\nopen L\n", "Lam(x0. App(x0, x0))"),
    ],
)
def test_the_signature_show_writes_constructors_as_the_root_module_does(
    root: str, expected: str
) -> None:
    flat = interpret_source(root, loader=MappingLoader({"lam": LAMBDA_SOURCE}))
    module = lower_qvr_to_qiec(flat.module, module_name="shown", file_path="r.qvr")
    program = notation_program(flat.module.statements, file="r.qvr")
    families = signature_families(program.syntaxes["lam:Lambda"].signature, "shown")
    term = T("lam:Lam", T("lam:App", V(0), V(0)))
    value = run_named(
        module, "lam:Lambda.Term.show", (families.value(term, "Term"),)
    ).value
    assert value == expected


def _lines(node: SyntaxValue) -> set[tuple[int, int]]:
    found: set[tuple[int, int]] = set()
    pending: list[SyntaxValue] = [node]
    while pending:
        current = pending.pop()
        if isinstance(current, tuple):
            pending.extend(current)
        elif isinstance(current, dx.Model):
            fields = type(current).__field_specs__
            if "line" in fields and "col" in fields:
                found.add((current.line, current.col))
            pending.extend(getattr(current, name) for name in fields)
    return found


def test_generated_printers_are_located_at_the_open_notation() -> None:
    expanded = expand_notation(parse(SOURCE), file_path="s.qvr")
    generated = [
        s
        for s in expanded.statements
        if getattr(s, "name", "").startswith("__notation")
    ]
    assert generated
    line = SOURCE.splitlines().index("open notation LambdaNotation") + 1
    for statement in generated:
        assert _lines(statement) == {(line, 0)}


def test_a_diagnostic_inside_a_generated_printer_points_at_the_open_notation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(self: show._Generator) -> str:
        return "define __notation_broken() : Int !{} =\n    return missing_name\n"

    monkeypatch.setattr(show._Generator, "name_function", broken)
    with pytest.raises(QiecDiagnosticError) as caught:
        lower_qvr_to_qiec(parse(SOURCE), module_name="shown", file_path="s.qvr")
    assert (
        caught.value.line
        == SOURCE.splitlines().index("open notation LambdaNotation") + 1
    )


FUNCTOR_ROOT = """\
import lam as L

signature Unit
    define tag() : Int !{}

module One : Unit
    export define tag() : Int !{} =
        return 1

module Terms(U : Unit)
    open notation L
    export define selfapply() : L.Lambda.Term !{} =
        return [| λx. x x |]

module T = Terms(One)

define shown() : String !{} =
    let t <- T.selfapply()
    let s <- L.Lambda.Term.show(t)
    return s
"""


def test_a_functor_body_quotation_prints_with_the_root_spellings() -> None:
    flat = interpret_source(FUNCTOR_ROOT, loader=MappingLoader({"lam": LAMBDA_SOURCE}))
    assert any(isinstance(s, NameSpellingsDecl) for s in flat.module.statements)
    module = lower_qvr_to_qiec(flat.module, module_name="shown", file_path="r.qvr")
    assert run_named(module, "shown", ()).value == "L.Lam(x0. L.App(x0, x0))"
