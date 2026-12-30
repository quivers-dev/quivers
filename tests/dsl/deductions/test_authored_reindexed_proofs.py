"""Authored static index maps, named lexical entries and weighted proof folds."""

from pathlib import Path

import pytest
import torch

from quivers.dsl import loads as load_source
from quivers.dsl.modules import interpret_source
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.qiec._reindexed_deduction_proofs import ReindexedDeductionProofs
from quivers.qiec.evaluator import RuntimeConstructor
from quivers.qiec.execution import run_named
from quivers.qiec.program_runtime import run_program
from quivers.qiec.serialization import dumps, loads
from quivers.transpile import UnsupportedConstruct, transpile


EXAMPLES = Path(__file__).resolve().parents[3] / "docs/reference/qvr/source"
CCG = (EXAMPLES / "reindexed_question.qvr").read_text()


@pytest.fixture(scope="module")
def checked_ccg():
    compiled = load_source(CCG)
    module = compiled.qiec
    assert module is not None
    restored = loads(dumps(module))
    assert restored == module
    assert any(
        isinstance(handler.foreign, ReindexedDeductionProofs)
        and handler.foreign.namespace == "meaning"
        for handler in restored.handlers
    )
    return restored


@pytest.mark.parametrize("punctuation", [(), ("?",)])
def test_authored_ccg_folds_reindexed_proofs(checked_ccg, punctuation):
    log_mass = torch.tensor([-1.2, -0.25], dtype=torch.float64, requires_grad=True)
    result = run_program(
        checked_ccg,
        "example",
        data={"sentence": ("how", "tall", "is", "jo", *punctuation)},
        sites={},
        parameters=dict(
            zip(("Scale.lex.3", "Scale.lex.4"), log_mass.unbind(), strict=True)
        ),
    )
    torch.testing.assert_close(result.value, log_mass.exp().sum())
    (gradient,) = torch.autograd.grad(result.value, log_mass)
    torch.testing.assert_close(gradient, log_mass.exp())


def test_derived_reindexed_fold_keeps_the_proof_indices_and_the_gradient():
    """Interpret each entry under its own indices before accumulating the weighted sum."""
    source = (
        CCG
        + """
deriving (Fold) for meaning.Proofs

define mass_scaled(rows : meaning.Proofs, scale : Real) : Real !{} =
    meaning.Proofs.fold[Real](empty, step, rows)
where
    define empty(u : Unit) : Real !{} =
        return 0.0
    define step(row : meaning.proof_entry.Fields[Real]) : Real !{} =
        let meaning.proof_entry.fields[i, j, cat, ty](proof, weight, rest) = row
        let value <- meaning[i, j, cat, ty](proof)
        return rest + scale * exp(weight)

program scaled : Word -> Mass
    let rows = parse_proofs(Scale, sentence, 2, meaning)
    let mass <- mass_scaled(rows, 2.0)
    return mass

export scaled
"""
    )
    module = load_source(source).qiec
    assert module is not None
    weights = torch.tensor([-1.2, -0.25], dtype=torch.float64, requires_grad=True)
    result = run_program(
        module,
        "scaled",
        data={"sentence": ("how", "tall", "is", "jo")},
        sites={},
        parameters=dict(
            zip(("Scale.lex.3", "Scale.lex.4"), weights.unbind(), strict=True)
        ),
    )
    torch.testing.assert_close(result.value, 2 * weights.exp().sum())
    (gradient,) = torch.autograd.grad(result.value, weights)
    torch.testing.assert_close(gradient, 2 * weights.exp())


def test_lexical_jo_meanings_build_closed_lambda_terms(checked_ccg):
    constructors = {
        node.id: node.name.rsplit(":", 1)[-1] for node in checked_ccg.constructors
    }

    def shape(node):
        if isinstance(node, str):
            return node
        assert isinstance(node, RuntimeConstructor)
        return constructors[node.constructor], tuple(
            shape(child) for child in node.fields
        )

    for computation, constant in (("jo_meaning", "Jo"), ("bo_meaning", "OtherJo")):
        value = run_named(checked_ccg, computation).value
        body = ("App", (("Var", (("Here", ()),)), ("Const", (constant,))))
        assert shape(value) == ("Pure", (("Lam", (body,)),))


def test_authored_proof_queries_can_normalize_and_keep_ordinary_proofs():
    extra = """
program normalized : Word -> Mass
    let proofs = parse_normalized_proofs(Scale, sentence, 2, meaning)
    let mass <- question_mass(proofs)
    return mass

define count_ordinary(rows : Scale.Proofs) : Real !{} =
    case rows
        Scale.proof_end =>
            return 0.0
        Scale.proof_entry[i, j, c](proof, weight, tail) =>
            let rest <- count_ordinary(tail)
            return rest + 1.0

program ordinary : Word -> Mass
    let proofs = parse_proofs(Scale, sentence, 2)
    let count <- count_ordinary(proofs)
    return count

export normalized
export ordinary
"""
    compiled = load_source(CCG + extra)
    data = {"sentence": ("how", "tall", "is", "jo")}
    assert float(compiled.run("normalized", data=data).value) == pytest.approx(1.0)
    assert float(compiled.run("ordinary", data=data).value) == 2.0


@pytest.mark.parametrize(
    ("positional", "forms"), [(False, False), (True, False), (False, True)]
)
def test_authored_ir_translation_preserves_source_type_distinctions(positional, forms):
    source = (EXAMPLES / "reindexed_ir.qvr").read_text()
    if positional:
        source = source.replace(
            "[reindex=Layout, mapped=representation] : Expressions -> Code(representation)",
            "[reindex=Layout] : Expressions -> Code(x3)",
        )
    if forms:
        source = source.replace(
            "span(I, K, Fn(A, B)), span(K, J, A) |- span(I, J, B)",
            "span(I, K, Fn(A, B), F), span(K, J, A, X) |- span(I, J, B, X)",
        )
        source = source.replace("#[entry=callee]", "= SrcInt #[entry=callee]")
        source = source.replace("#[entry=boolean]", "= SrcBool #[entry=boolean]")
        source = source.replace("[i, j, c, layout]", "[i, j, c, form, layout]")
    compiled = load_source(source)
    accepts = compiled.run("example", data={"sentence": ("f", "bool")})
    refuses = compiled.run("example", data={"sentence": ("f", "flag")})
    assert float(accepts.value) == 1.0
    assert float(refuses.value) == 0.0


def test_polymorphic_lexical_entries_and_rule_schemata_share_handlers():
    source = (
        CCG.replace(
            "    atoms NP, AP, DEG, Q",
            "    atoms NP, AP, DEG, Q\n    categories Mark = Q, DEG",
        )
        .replace(
            '"?" : Bwd(Q, Q) #[entry=mark_word]',
            '"?" : ∀ X in Mark. Bwd(X, X) #[entry=mark_word]',
        )
        .replace(
            "rule forward_crossed_1_Bwd = compose_right",
            "rule forward_crossed = compose_right",
        )
    )
    module = load_source(source).qiec
    assert module is not None
    result = run_program(
        module,
        "example",
        data={"sentence": ("how", "tall", "is", "jo", "?")},
        sites={},
        parameters={"Scale.lex.3": torch.tensor(0.0), "Scale.lex.4": torch.tensor(0.0)},
    )
    assert float(result.value) == pytest.approx(2.0)


@pytest.mark.parametrize("inline", [False, True])
def test_guards_keep_only_admitted_rule_occurrences_in_an_indexed_fold(inline):
    source = (EXAMPLES / "reindexed_ir.qvr").read_text()
    declaration = (
        "deduction Expressions[W = std.semiring.LogProb] : Token -> Token "
        "[start=SrcInt]"
    )
    rule = "    rule invoke : span(I, K, Fn(A, B)), span(K, J, A) |- span(I, J, B)"
    source = (
        source.replace(declaration, "deduction signature ExpressionRules")
        .replace(
            rule,
            f"{rule} #[guard=admitted]\n"
            f"{rule.replace('rule invoke', 'rule rejected')} #[guard=excluded]",
        )
        .replace(
            "    lexicon\n",
            "\n"
            + declaration.replace("[start=SrcInt]", "[start=SrcInt, proof_nodes=3]")
            + "\n    extends ExpressionRules\n    lexicon\n",
        )
        .replace(
            "    rule invoke = emit_invoke\n",
            "    rule invoke = emit_invoke\n    rule rejected = emit_invoke\n",
        )
        + """
define admitted(i : Int, k : Int, argument : Expressions.Item, result : Expressions.Item, j : Int) : Bool !{} =
    case argument motive => Bool
        Expressions.SrcBool =>
            return j == 2
        _ =>
            return false

define excluded(i : Int, k : Int, argument : Expressions.Item, result : Expressions.Item, j : Int) : Bool !{} =
    return false

program normalized : Token -> Mass
    let proofs = parse_normalized_proofs(Expressions, sentence, 1, emit_code)
    let mass <- code_mass(proofs)
    return mass

export normalized
"""
    )
    selected_end = "return j == 2"
    if inline:
        source = source.replace("#[guard=admitted]", "when J == 2").replace(
            "#[guard=excluded]", "when false"
        )
        selected_end = "when J == 2"
    loaded = load_source(source).qiec
    module = loads(dumps(loaded))
    assert module == loaded
    for entry in ("example", "normalized"):
        result = run_program(module, entry, data={"sentence": ("f", "bool")}, sites={})
        assert float(result.value) == 1.0
        (trace,) = (
            event.detail
            for event in result.result.trace
            if event.event == "deduction.proofs"
        )
        assert trace["checked_rule_guards"] == 2
        assert trace["structural_goal_proofs"] == trace["positive_rows"] == 1
        assert trace["proof_node_budget"] == 3
        assert [
            event.detail["computation"]
            for event in result.result.trace
            if event.event == "call.entered"
            and event.detail["computation"] == "emit_invoke"
        ] == ["emit_invoke"]
    guarded = load_source(source.replace(selected_end, selected_end[:-1] + "3"))
    result = guarded.run("example", data={"sentence": ("f", "bool")})
    assert float(result.value) == 0.0


def test_reindexed_proof_query_retains_the_target_refusal():
    with pytest.raises(UnsupportedConstruct, match="deduction-outcomes"):
        transpile(interpret_source(CCG).module, target="stan")


def test_lexical_entry_without_logical_form_requires_a_name():
    source = CCG.replace("entry=bo_word, learnable", "learnable")
    with pytest.raises(ParseError, match="without a logical form requires"):
        load_source(source)


@pytest.mark.parametrize(
    ("old", "new", "diagnostic"),
    [
        ("    DEG => Deg\n", "", "missing index map clauses.*DEG"),
        (
            "reindex=Sem, mapped=semantic_type",
            "mapped=semantic_type",
            "mapped=NAME requires reindex=MAP",
        ),
        (
            "mapped=semantic_type] : Scale -> Expr(semantic_type)",
            "mapped=x2] : Scale -> Expr(x2)",
            "mapped name 'x2' already names a source proof index",
        ),
        (
            'property -> property("Jo")',
            "property -> missing",
            "unbound lambda variable: missing",
        ),
        (
            'property -> property("Jo")',
            "property -> property(property)",
            "qiec-index",
        ),
        (
            "axiom jo_word = jo_meaning",
            "axiom jo_word = tall_meaning",
            "tall_meaning.*indexed",
        ),
        (
            "rule backward_crossed_1_Fwd = compose_left",
            "rule backward_crossed_1_Fwd = apply_right",
            "apply_right.*indexed",
        ),
        ("entry=bo_word", "entry=jo_word", "duplicate lexical entry.*jo_word"),
        (
            "sentence, 2, meaning",
            "sentence, 2, tall_meaning",
            "requires a reindexed proof interpretation",
        ),
    ],
)
def test_authored_reindexing_rejects_bad_declarations(old, new, diagnostic):
    assert CCG.count(old) == 1
    with pytest.raises(QiecDiagnosticError, match=diagnostic):
        load_source(CCG.replace(old, new))
