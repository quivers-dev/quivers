"""The QVR surface of equations and judgments, end to end.

A signature's equations compile to a checked theory and to generated QIEC
normalizers, which agree with the host rewrite system under each strategy;
a judgment declared in QVR infers the types algorithm W does; and the
compile-time checks are located at the declaration they refuse.
"""

from __future__ import annotations

import random
import textwrap
from pathlib import Path

import pytest

from quivers.dsl import load, loads, parse
from quivers.dsl.emit import module_to_source
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.structural.theories.judgments import ContextValue
from quivers.structural.theories.nbe import _ground
from quivers.structural.signature import Term
from tests.structural import stlc
from tests.structural.stlc import HandInference, canonical_type
from tests.structural.test_nbe import _reduce

SEED = 4803
SAMPLES = 40

JUDGMENT = Path(__file__).with_name("stlc_judgment.qvr")

SIGNATURE = JUDGMENT.read_text().split("\njudgment")[0]

EQUATIONS = """
    equations [strategy={strategy}]
        beta : App(Lam(x. M[x]), N) ~> M[N]
        fst : Fst(Pair(A, B)) ~> A
        snd : Snd(Pair(A, B)) ~> B
        left_unit : Bind(Ret(A), x. K[x]) ~> K[A]
        assoc : Bind(Bind(M, x. K[x]), y. H[y]) ~> Bind(M, x. Bind(K[x], y. H[y]))
        assume terminating
"""


def _terms(count: int = SAMPLES) -> list[Term]:
    """Seeded random closed well-typed terms of the fixture calculus.

    Parameters
    ----------
    count : int
        How many.

    Returns
    -------
    list of Term
        The terms.
    """
    rng = random.Random(SEED)
    return [
        stlc.random_term(rng, (), stlc.random_type(rng, 2), 3) for _ in range(count)
    ]


def test_judgment_declared_in_qvr_is_short_and_agrees_with_algorithm_w() -> None:
    """Require the QVR judgment to fit in 40 lines and infer algorithm W's types."""
    assert len(JUDGMENT.read_text().splitlines()) < 40
    program = load(JUDGMENT)
    system = program.judgments["Ty"]
    empty = ContextValue(entries=())
    for term in _terms(120):
        expected = HandInference().infer(term)
        assert expected is not None
        (outputs,) = system.infer("Ty", empty, term, None)
        assert canonical_type(_ground(outputs[0])) == canonical_type(expected)


@pytest.mark.parametrize("strategy", ["innermost", "outermost", "nodewise"])
def test_generated_qiec_normalizer_agrees_with_the_host(strategy: str) -> None:
    """Differential: the generated normalizer equals the host and the reducer."""
    program = loads(SIGNATURE + EQUATIONS.format(strategy=strategy))
    theory = program.theories["Lambda"]
    for term in _terms():
        expected = _reduce(term)
        assert theory.normalize(term) == expected
        assert program.run("Lambda.Term.normalize", term).value == expected
    if strategy == "nodewise":
        names = {c.name for c in program.qiec.computations}
        assert "Lambda.Term.build.App" in names


def test_equal_modulo_is_generated() -> None:
    """Require equal_modulo to compare normal forms."""
    program = loads(SIGNATURE + EQUATIONS.format(strategy="innermost"))
    c = Term(op="Const", args=("c",))
    redex = Term(
        op="Fst", args=(Term(op="Pair", args=(c, Term(op="Const", args=("d",)))),)
    )
    assert bool(program.run("Lambda.Term.equal_modulo", redex, c).value)
    assert not bool(
        program.run(
            "Lambda.Term.equal_modulo", redex, Term(op="Const", args=("d",))
        ).value
    )


def _located(source: str) -> QiecDiagnosticError:
    """Compile source that must fail and return the error.

    A syntax's theory and its judgments are checked when the module's QIEC
    part is elaborated, which `loads` does first.

    Parameters
    ----------
    source : str
        The source.

    Returns
    -------
    QiecDiagnosticError
        The error.
    """
    with pytest.raises(QiecDiagnosticError) as refused:
        loads(textwrap.dedent(source))
    return refused.value


def test_a_non_terminating_theory_is_refused_at_compile_time() -> None:
    """Require beta without an assumption to be refused, naming the rule."""
    error = _located(
        SIGNATURE + "\n    equations\n        beta : App(Lam(x. M[x]), N) ~> M[N]\n"
    )
    assert "'beta'" in str(error) and "assume terminating" in str(error)


def test_a_non_confluent_theory_is_refused_with_its_peak() -> None:
    """Require a non-joinable critical pair to be reported at compile time."""
    error = _located(
        SIGNATURE
        + "\n    equations\n        fst : Fst(Pair(A, B)) ~> A\n"
        + '        drop : Fst(P) ~> Const("c")\n'
    )
    assert "do not join" in str(error) and "Fst(Pair(?A, ?B))" in str(error)


def test_an_ill_sorted_equation_is_located() -> None:
    """Require an ill-sorted equation to be refused at its line."""
    source = SIGNATURE + '\n    equations\n        bad : Fst(A) ~> Base("o")\n'
    error = _located(source)
    assert "equation 'bad'" in str(error)
    assert error.line == len(SIGNATURE.splitlines()) + 3


def test_type_directed_laws_need_a_typing_judgment() -> None:
    """Require eta to name the judgment normalization by evaluation reads."""
    laws = (
        "\n    equations\n"
        "        beta : App(Lam(x. M[x]), N) = M[N]\n"
        "        eta : Lam(x. App(F, x)) = F\n"
    )
    error = _located(SIGNATURE + laws)
    assert "typing=J" in str(error)
    source = JUDGMENT.read_text().replace(
        "\njudgment",
        laws.replace("equations", "equations [typing=Ty]") + "\njudgment",
        1,
    )
    theory = loads(source).theories["Lambda"]
    succ = Term(op="Const", args=("succ",))
    assert theory.normalize(succ) == Term(
        op="Lam",
        args=(Term(op="App", args=(succ, Term(op="BoundVar", args=("Term", 0)))),),
    )


def test_an_ill_moded_rule_is_located() -> None:
    """Require the mode check's refusal to point at the rule."""
    source = (
        JUDGMENT.read_text()
        + "    rule weird : Ty(ctx, M, B) |- Ty(ctx, Fst(M), Arr(A, B))\n"
    )
    error = _located(source)
    assert "output variable 'A'" in str(error)
    assert error.line == len(JUDGMENT.read_text().splitlines()) + 1


LEXICON = """
object Word : FinSet 3

deduction G : Word -> Word [start=S, depth=2]
    atoms S, NP, Const, App
    rule app : span(I, K, NP), span(K, J, S) |- span(I, J, S)
    lexicon
        "c" : NP = Const("c")
        "succ" : S = App(Const("succ"), Const("zero"))
"""


def test_a_well_typed_lexicon_passes_static_discharge() -> None:
    """Require every entry of a checked lexicon to have a typing."""
    source = JUDGMENT.read_text().replace(
        "judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out)",
        "judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out) [lexicon=G]",
    )
    loads(source + LEXICON)


def test_an_ill_typed_lexical_entry_fails_at_the_entry() -> None:
    """Require the entry's location and the unsolvable constraint."""
    source = JUDGMENT.read_text().replace(
        "judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out)",
        "judgment Ty(ctx : Context[Type] in, t : Term in, ty : Type out) [lexicon=G]",
    ) + LEXICON.replace(
        'App(Const("succ"), Const("zero"))', 'App(Const("succ"), Const("c"))'
    )
    error = _located(source)
    message = str(error)
    assert "lexicon entry for 'succ'" in message
    assert "cannot unify" in message and "Base('o')" in message
    lines = source.splitlines()
    assert lines[error.line - 1].strip().startswith('"succ"')


def test_equations_and_judgments_emit_to_a_fixed_point() -> None:
    """Require parse and emit to round-trip the new declarations exactly."""
    source = (
        JUDGMENT.read_text()
        .replace(
            "\njudgment",
            EQUATIONS.format(strategy="nodewise")
            + '        weird : Const("a\\"b") ~> Const("c")\n'
            + "        sp : Pair(Fst(P), Snd(P)) = P\n\njudgment",
            1,
        )
        .replace(
            'rule c : |- Ty(ctx, Const("c"), Base("o"))',
            'rule c : |- Ty(ctx, Const("c"), Base("o")) #[weight=0.5]',
        )
    )
    first = module_to_source(parse(source))
    assert module_to_source(parse(first)) == first
    assert "assume terminating" in first and "~> M[N]" in first
    assert "Ty((ctx, x : A), M[x], B)" in first
    assert 'Const("a\\"b")' in first and "#[weight=0.5]" in first
