"""Quotations as values and patterns, across modules, on the reference machine.

A quotation elaborates to the constructor tree of the signature's family,
so the reference machine computes with it like hand-written code; these
tests compare each quotation against its hand-written de Bruijn encoding.
Notations are module items: exported, imported, active only under ``open
notation``, and two libraries may use the same tokens. Two active
notations that overlap without a precedence relation are refused, naming
both modules.
"""

from __future__ import annotations

import textwrap

import pytest

from quivers.dsl import parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.notation.elaborate import notation_program
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.execution import run_named
from quivers.qiec.module import QiecModule
from quivers.structural.families import signature_families
from quivers.structural.signature import Term
from tests.dsl.notation._support import LAMBDA_SOURCE, T, V

MODULE = "quoted"


def _lower(source: str) -> QiecModule:
    return lower_qvr_to_qiec(parse(source), module_name=MODULE, file_path="q.qvr")


def _term(module: QiecModule, source: str, name: str, *args: object) -> Term:
    program = notation_program(parse(source).statements, file="q.qvr")
    signature = program.syntaxes["Lambda"].signature
    value = run_named(module, name, tuple(args)).value
    assert isinstance(value, RuntimeConstructor)
    return signature_families(signature, MODULE).term(value, "Term")


BODY = """
open notation LambdaNotation

define compose() : Lambda.Term !{} =
    return [| λf. λg. λx. f (g x) |]

define compose_by_hand() : Lambda.Term !{} =
    return Lam(Lam(Lam(App(Lambda.Term.var(2), App(Lambda.Term.var(1), Lambda.Term.var(0))))))

define apply_to(t : Lambda.Term) : Lambda.Term !{} =
    return [| λx. $t x |]

define apply_to_by_hand(t : Lambda.Term) : Lambda.Term !{} =
    return Lam(App(t, Lambda.Term.var(0)))

define body_of(t : Lambda.Term) : Lambda.Term !{} =
    case t
        [| λx. $b |] =>
            return b
        [| $f $a |] =>
            return a
        other =>
            return other

define eta(t : Lambda.Term) : Lambda.Term !{} =
    case t
        [| λx. $f x |] =>
            return f
        other =>
            return other

define probe_body() : Lambda.Term !{} =
    let t <- compose()
    let b <- body_of(t)
    return b

define probe_apply() : Lambda.Term !{} =
    let inner = [| ⟨"c", "d"⟩ |]
    let t <- apply_to(inner)
    let u <- eta(t)
    return u
"""

SOURCE = LAMBDA_SOURCE + BODY


@pytest.fixture(scope="module")
def module() -> QiecModule:
    return _lower(SOURCE)


def test_a_quotation_computes_its_hand_written_encoding(module: QiecModule) -> None:
    quoted = _term(module, SOURCE, "compose")
    assert quoted == _term(module, SOURCE, "compose_by_hand")
    assert quoted == T("Lam", T("Lam", T("Lam", T("App", V(2), T("App", V(1), V(0))))))


def test_an_antiquotation_splices_a_value_in_the_authors_context(
    module: QiecModule,
) -> None:
    pair = T("Pair", T("Const", "c"), T("Const", "d"))
    families = signature_families(
        notation_program(parse(SOURCE).statements, file="q.qvr")
        .syntaxes["Lambda"]
        .signature,
        MODULE,
    )
    argument = families.value(pair, "Term")
    assert _term(module, SOURCE, "apply_to", argument) == _term(
        module, SOURCE, "apply_to_by_hand", argument
    )


def test_quotation_patterns_bind_subterms(module: QiecModule) -> None:
    assert _term(module, SOURCE, "probe_body") == T(
        "Lam", T("Lam", T("App", V(2), T("App", V(1), V(0))))
    )
    assert _term(module, SOURCE, "probe_apply") == T(
        "Pair", T("Const", "c"), T("Const", "d")
    )


def test_a_splice_under_a_notation_binder_is_weakened() -> None:
    source = (
        LAMBDA_SOURCE
        + """
notation Twice for Lambda
    twice : "twice " F => Lam(y. App(F, App(F, y)))

open notation Twice

define twice_of(t : Lambda.Term) : Lambda.Term !{} =
    return [| twice $t |]

define probe() : Lambda.Term !{} =
    let t <- twice_of(Lam(Lambda.Term.var(1)))
    return t
"""
    )
    module = _lower(source)
    # The free variable 0 of the spliced `λ. 1` stays free past `y`.
    assert _term(module, source, "probe") == T(
        "Lam",
        T("App", T("Lam", V(2)), T("App", T("Lam", V(2)), V(0))),
    )


def test_a_pattern_cannot_strengthen_past_a_notation_binder() -> None:
    source = (
        LAMBDA_SOURCE
        + """
notation Twice for Lambda
    twice : "twice " F => Lam(y. App(F, App(F, y)))

open notation Twice

define f(t : Lambda.Term) : Lambda.Term !{} =
    case t
        [| twice $g |] =>
            return g
        other =>
            return other
"""
    )
    with pytest.raises(QiecDiagnosticError, match="cannot strengthen") as caught:
        _lower(source)
    assert caught.value.code == "qiec-notation"


def test_an_antiquotation_of_the_wrong_type_is_refused_where_it_is_written() -> None:
    source = LAMBDA_SOURCE + textwrap.dedent(
        """
        open notation LambdaNotation

        define f(n : Int) : Lambda.Term !{} =
            return [| λx. $n |]
        """
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        _lower(source)
    lines = source.splitlines()
    assert caught.value.line == lines.index("    return [| λx. $n |]") + 1


def test_a_quotation_without_an_open_notation_is_refused() -> None:
    source = (
        LAMBDA_SOURCE + "\ndefine f() : Lambda.Term !{} =\n    return [| λx. x |]\n"
    )
    with pytest.raises(QiecDiagnosticError, match="no notation is active"):
        _lower(source)


def test_an_unbound_name_in_a_quotation_is_refused() -> None:
    source = (
        LAMBDA_SOURCE
        + "\nopen notation LambdaNotation\n\ndefine f() : Lambda.Term !{} =\n"
        "    return [| λx. y |]\n"
    )
    with pytest.raises(QiecDiagnosticError, match="`y` is not bound"):
        _lower(source)


# ---------------------------------------------------------------------------
# modules


LIB = LAMBDA_SOURCE

ARROWS = """\
import lam as L

export notation Arrow for L.Lambda
    arrow : x " ↦ " M => L.Lam(x. M)
    app : M " " N [assoc=left] => L.App(M, N)
    app > arrow
"""

ROOT = """\
import lam as L
import arrows as A

open notation {target}

define f() : L.Lambda.Term !{{}} =
    return [| {text} |]
"""


def _flat_term(target: str, text: str) -> Term:
    root = ROOT.format(target=target, text=text)
    flat = interpret_source(root, loader=MappingLoader({"lam": LIB, "arrows": ARROWS}))
    module = lower_qvr_to_qiec(flat.module, module_name="root", file_path="root.qvr")
    program = notation_program(flat.module.statements, file="root.qvr")
    signature = program.syntaxes["lam:Lambda"].signature
    value = run_named(module, "f", ()).value
    assert isinstance(value, RuntimeConstructor)
    term = signature_families(signature, "root").term(value, "Term")
    return _local(term)


def _local(term: Term) -> Term:
    args = tuple(_local(a) if isinstance(a, Term) else a for a in term.args)
    return Term(op=term.op.split(":")[-1], args=args)


def test_an_imported_notation_is_active_under_open_notation_of_its_module() -> None:
    assert _flat_term("L", "λx. x x") == T("Lam", T("App", V(0), V(0)))


def test_an_imported_notation_opens_by_qualified_name() -> None:
    assert _flat_term("A.Arrow", "x ↦ x x") == T("Lam", T("App", V(0), V(0)))


def test_two_libraries_use_the_same_tokens_when_one_is_open() -> None:
    # Both notations declare juxtaposition; each module opens only one.
    assert _flat_term("L", "λx. x") == _flat_term("A", "x ↦ x")


def test_overlapping_notations_without_a_relation_are_refused_naming_both_modules() -> (
    None
):
    root = textwrap.dedent(
        """\
        import lam as L
        import arrows as A

        open notation L.LambdaNotation
        open notation A.Arrow

        define f() : L.Lambda.Term !{} =
            return [| λx. x |]
        """
    )
    with pytest.raises(QiecDiagnosticError) as caught:
        flat = interpret_source(
            root, loader=MappingLoader({"lam": LIB, "arrows": ARROWS})
        )
        lower_qvr_to_qiec(flat.module, module_name="root", file_path="root.qvr")
    message = str(caught.value)
    assert "module lam" in message and "module arrows" in message
    assert caught.value.code == "qiec-notation"


def test_unrelated_productions_that_nest_are_refused_naming_both_modules() -> None:
    other = textwrap.dedent(
        """\
        import lam as L

        export notation Arrow for L.Lambda
            arrow : x " ↦ " M => L.Lam(x. M)
        """
    )
    root = textwrap.dedent(
        """\
        import lam as L
        import arrows as A

        open notation L
        open notation A

        define f() : L.Lambda.Term !{} =
            return [| x ↦ λy. y x |]
        """
    )
    with pytest.raises(QiecDiagnosticError, match="no precedence relation") as caught:
        flat = interpret_source(
            root, loader=MappingLoader({"lam": LIB, "arrows": other})
        )
        lower_qvr_to_qiec(flat.module, module_name="root", file_path="root.qvr")
    message = str(caught.value)
    assert "module lam" in message and "module arrows" in message


def test_a_relation_across_modules_resolves_the_nesting() -> None:
    other = textwrap.dedent(
        """\
        import lam as L

        export notation Arrow for L.Lambda
            arrow : x " ↦ " M => L.Lam(x. M)
            arrow = L.LambdaNotation.lam
        """
    )
    root = textwrap.dedent(
        """\
        import lam as L
        import arrows as A

        open notation L
        open notation A

        define f() : L.Lambda.Term !{} =
            return [| x ↦ λy. y x |]
        """
    )
    flat = interpret_source(root, loader=MappingLoader({"lam": LIB, "arrows": other}))
    module = lower_qvr_to_qiec(flat.module, module_name="root", file_path="root.qvr")
    program = notation_program(flat.module.statements, file="root.qvr")
    signature = program.syntaxes["lam:Lambda"].signature
    value = run_named(module, "f", ()).value
    assert isinstance(value, RuntimeConstructor)
    term = signature_families(signature, "root").term(value, "Term")
    assert _local(term) == T("Lam", T("Lam", T("App", V(0), V(1))))


def test_an_importer_does_not_see_the_notations_its_dependency_opened() -> None:
    middle = textwrap.dedent(
        """\
        import lam as L

        open notation L

        export define identity() : L.Lambda.Term !{} =
            return [| λx. x |]
        """
    )
    root = textwrap.dedent(
        """\
        import lam as L
        import middle as M

        define f() : L.Lambda.Term !{} =
            return [| λx. x |]
        """
    )
    with pytest.raises(QiecDiagnosticError, match="no notation is active"):
        flat = interpret_source(
            root, loader=MappingLoader({"lam": LIB, "middle": middle})
        )
        lower_qvr_to_qiec(flat.module, module_name="root", file_path="root.qvr")


def test_open_notation_of_an_unknown_name_is_refused() -> None:
    root = "import lam as L\n\nopen notation Nope\n"
    with pytest.raises(QiecDiagnosticError, match="names no notation"):
        interpret_source(root, loader=MappingLoader({"lam": LIB}))


MULTI_LINE = (
    LAMBDA_SOURCE
    + """
open notation LambdaNotation

define compose() : Lambda.Term !{} =
    let c = [|
        λf.
            λg. λx.
                f (g x)
    |]
    return c
"""
)


def test_a_quotation_may_span_lines() -> None:
    module = _lower(MULTI_LINE)
    assert _term(module, MULTI_LINE, "compose") == T(
        "Lam", T("Lam", T("Lam", T("App", V(2), T("App", V(1), V(0)))))
    )


def test_a_multi_line_quotation_emits_and_reparses() -> None:
    emitted = module_to_source(parse(MULTI_LINE))
    assert "    let c = [|\n        λf.\n" in emitted
    module = _lower(emitted)
    assert _term(module, emitted, "compose") == _term(
        _lower(MULTI_LINE), MULTI_LINE, "compose"
    )
