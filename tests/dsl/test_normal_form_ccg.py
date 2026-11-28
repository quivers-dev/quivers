"""Check the history-tagged CCG against independent finite derivations."""

from collections import Counter
from itertools import product
import math
from pathlib import Path
from typing import NamedTuple

import pytest
import torch

from quivers.dsl import loads as load_source
from quivers.qiec import QiecModule, RuntimeConstructor, dumps, loads, run_program
from quivers.qiec.types import IndexConstructor


SOURCE = (
    Path(__file__).resolve().parents[2] / "docs/examples/qiec/normal-form-ccg.qvr"
).read_text()
PROOF_PROGRAMS = """
program full_proofs : Token -> Weight
    let rows = parse_proofs(FullCCG, sentence, 64)
    return rows

program normal_proofs : Token -> Weight
    let rows = parse_proofs(NormalCCG, sentence, 64)
    return rows

export full_proofs
export normal_proofs
"""

LEXICON = {
    "f": (("Fwd", 0),),
    "s": (("S", 1),),
    "b": (("Bwd", 2),),
    "x": (("Fwd", 3), ("Bwd", 4)),
}

# A complete tree keeps each syntactic rule and lexical occurrence. Its
# recipe lists unary operators in scope order, ending with the atom when
# the category is S. For a functor, the list composes over an open argument.
type Lexical = tuple[int, int]
type Tree = Lexical | tuple[str, Tree, Tree]


class Derivation(NamedTuple):
    category: str
    recipe: tuple[Lexical, ...]
    tree: Tree


_COMBINATIONS = {
    ("Fwd", "S"): (("fwd_app", "S"),),
    ("S", "Bwd"): (("bwd_app", "S"),),
    ("Fwd", "Fwd"): (("fwd_comp", "Fwd"),),
    ("Bwd", "Bwd"): (("bwd_comp", "Bwd"),),
    ("Fwd", "Bwd"): (("fwd_cross", "Bwd"), ("bwd_cross", "Fwd")),
}


def _trees(tokens, offset=0):
    """Enumerate complete binary trees, applying their operators directly."""
    if len(tokens) == 1:
        for category, entry in LEXICON[tokens[0]]:
            occurrence = (offset, entry)
            yield Derivation(category, (occurrence,), occurrence)
    for mid in range(1, len(tokens)):
        for left, right in product(
            _trees(tokens[:mid], offset), _trees(tokens[mid:], offset + mid)
        ):
            for rule, result in _COMBINATIONS.get((left.category, right.category), ()):
                primary, argument = (
                    (left, right) if rule.startswith("fwd") else (right, left)
                )
                yield Derivation(
                    result,
                    primary.recipe + argument.recipe,
                    (rule, left.tree, right.tree),
                )


def _normal(tree):
    """Test the primary-child prohibition on an already enumerated tree."""
    if len(tree) == 2:
        return True
    rule, left, right = tree
    primary = left if rule.startswith("fwd") else right
    if len(primary) == 3:
        producing_rule = primary[0]
        if producing_rule[:3] == rule[:3] and not producing_rule.endswith("app"):
            return False
    return _normal(left) and _normal(right)


@pytest.fixture(scope="module")
def checked():
    source = SOURCE.replace("export full_score", PROOF_PROGRAMS + "\nexport full_score")
    wire = dumps(load_source(source).qiec)
    module = loads(wire)
    assert isinstance(module, QiecModule) and dumps(module) == wire
    return module


def _typed_tree(proof, names, tokens, stem):
    """Read nominal rule constructors and lexical occurrences from checked output."""
    assert isinstance(proof, RuntimeConstructor)
    scope, constructor = names[proof.constructor].split("__", 1)
    assert scope == stem
    if constructor == "axiom_span":
        start, end, category, history = proof.static_arguments
        assert end.value == start.value + 1 and history.value == "ot"
        category_name = (
            category.name if isinstance(category, IndexConstructor) else category.value
        )
        (entry,) = [
            index
            for label, index in LEXICON[tokens[start.value]]
            if label == category_name
        ]
        return start.value, entry
    rule = constructor.removeprefix("rule_")
    if stem == "NormalCCG":
        rule, _ = rule.rsplit("_", 1)
    left, right = proof.fields
    return (
        rule,
        _typed_tree(left, names, tokens, stem),
        _typed_tree(right, names, tokens, stem),
    )


def _rows(result, module, tokens, stem):
    names = {item.id: item.name for item in module.constructors}
    rows = result.value
    while (
        isinstance(rows, RuntimeConstructor)
        and names[rows.constructor] == f"{stem}__proof_entry"
    ):
        start, end, category, history = rows.static_arguments
        assert (start.value, end.value, category.value, history.value) == (
            0,
            len(tokens),
            "S",
            "ot",
        )
        proof, weight, rows = rows.fields
        yield _typed_tree(proof, names, tokens, stem), weight
    assert (
        isinstance(rows, RuntimeConstructor)
        and names[rows.constructor] == f"{stem}__proof_end"
    )


def _expected(tokens):
    full = tuple(tree for tree in _trees(tokens) if tree.category == "S")
    normal = tuple(tree for tree in full if _normal(tree.tree))
    assert Counter(tree.recipe for tree in normal) == {tree.recipe: 1 for tree in full}
    return full, normal


@pytest.mark.parametrize("length", (1, 2, 3, 4))
def test_full_and_tagged_qvr_return_exact_derivations(checked, length):
    for tokens in product(LEXICON, repeat=length):
        expected = _expected(tokens)
        for program, stem, trees in zip(
            ("full_proofs", "normal_proofs"),
            ("FullCCG", "NormalCCG"),
            expected,
            strict=True,
        ):
            result = run_program(checked, program, data={"sentence": tokens}, sites={})
            actual = tuple(_rows(result, checked, tokens, stem))
            assert Counter(tree for tree, _ in actual) == Counter(
                item.tree for item in trees
            ), tokens
            assert all(float(weight) == 0.0 for _, weight in actual)


def test_two_scopes_and_both_crossed_compositions_are_retained():
    full, normal = _expected(("f", "s", "b"))
    assert len(full) == len(normal) == 2
    assert {tuple(position for position, _ in tree.recipe) for tree in normal} == {
        (0, 2, 1),
        (2, 0, 1),
    }
    for tokens, crossed in (("sfb", "fwd_cross"), ("fbs", "bwd_cross")):
        (normal,) = _expected(tuple(tokens))[1]
        assert crossed in (normal.tree[1][0], normal.tree[2][0])


def _lexical_counts(recipe):
    counts = Counter(index for _, index in recipe)
    return tuple(counts[index] for index in range(5))


def test_live_lexical_gradient_changes_when_weighted_support_changes(checked):
    tokens = tuple("xxs")
    full, normal = _expected(tokens)
    logs = torch.tensor(
        (-0.2, -1.1, -0.5, -0.9, -1.6), dtype=torch.float64, requires_grad=True
    )
    full_counts = logs.new_tensor([_lexical_counts(item.recipe) for item in full])
    normal_counts = logs.new_tensor([_lexical_counts(item.recipe) for item in normal])
    for _ in range(2):
        observed = []
        for program, stem, counts in (
            ("full_score", "FullCCG", full_counts),
            ("normal_score", "NormalCCG", normal_counts),
        ):
            parameters = {
                f"{stem}.lex.{index}": weight
                for index, weight in enumerate(logs.unbind())
            }
            run = run_program(
                checked,
                program,
                data={"sentence": tokens},
                parameters=parameters,
                sites={},
            )
            totals = counts @ logs
            torch.testing.assert_close(run.value, totals.logsumexp(0))
            torch.testing.assert_close(run.log_joint, run.value)
            (gradient,) = torch.autograd.grad(run.value, logs)
            torch.testing.assert_close(gradient, totals.detach().softmax(0) @ counts)
            observed.append((run.value.detach(), gradient))
        assert float(observed[0][0] - observed[1][0]) > 0
        assert not torch.allclose(observed[0][1], observed[1][1])
        with torch.no_grad():
            logs.add_(0.1 * observed[1][1])


def test_unit_weights_distinguish_derivations_while_counting_both_scopes():
    compiled = load_source(SOURCE)
    for tokens, weights in (
        (("f", "f", "s"), (math.log(2), 0)),
        (("f", "s", "b"), (math.log(2),) * 2),
    ):
        for entry, weight in zip(("full_score", "normal_score"), weights, strict=True):
            run = compiled.run(entry, data={"sentence": tokens})
            assert float(run.log_joint) == pytest.approx(weight)


def test_restricted_grammar_can_lose_its_only_recipe():
    # Eisner's restricted-grammar witness. Only the left parse is legal
    # until B/C C -> B is restored. The tagged parser should not restore
    # that missing rule or silently take the full grammar's proof instead.
    restricted = """object Token : FinSet 3
object Weight : Real 1

deduction Restricted : Token -> Token [semiring=LogProb, start=A]
    atoms span, Fwd, A, B, C, ot, fc
    rule compose : span(I, K, Fwd(A,B), ot), span(K, J, Fwd(B,C), ot) |- span(I, J, Fwd(A,C), fc)
    rule apply_left : span(I, K, Fwd(A,C), H), span(K, J, C, ot) |- span(I, J, A, ot)
    rule apply_outer : span(I, K, Fwd(A,B), ot), span(K, J, B, ot) |- span(I, J, A, ot)
    lexicon
        "first" : Fwd(A,B) = ot
        "second" : Fwd(B,C) = ot
        "third" : C = ot

program answer : Token -> Weight
    let chart = parse(Restricted, sentence)
    score mass = chart.goal_weight()
    return mass

export answer
"""
    normal = restricted.replace("Fwd(A,C), H", "Fwd(A,C), ot")
    restored = normal.replace(
        "    lexicon",
        """\
    rule apply_inner : span(I, K, Fwd(B,C), ot), span(K, J, C, ot) |- span(I, J, B, ot)
    lexicon""",
    )

    tokens = ("first", "second", "third")
    values = [
        run_program(
            load_source(source).qiec, "answer", data={"sentence": tokens}, sites={}
        ).value
        for source in (restricted, normal, restored)
    ]
    assert tuple(map(float, values)) == (0.0, -math.inf, 0.0)
