"""A program that folds a deduction's proofs through an index map loads and runs.

An ``interpret`` declaration interprets a structural signature or a deduction,
and either may write options. A model reads the scoped contracts of the first
kind only; the second is folded over the deduction's own items.

The deduction here reads each ``cat`` two ways and each ``dog`` one, and every
entry and rule weighs one, so a sentence of two words has as many proofs as the
product of its words' readings, and that is the mass the program adds.
"""

from __future__ import annotations

import pytest
import torch

from quivers.modeling import Model
from quivers.qiec.program_runtime import run_program

_SOURCE = """\
import std.semiring

index Ty = Entity | Truth

family Meaning(t : Ty) : Type
    constructor Word[a : Ty] : Meaning(a)
    constructor Join : Meaning(Entity), Meaning(Entity) -> Meaning(Truth)

object Token : FinSet 2
object Mass : Real 1

deduction Pairs[W = std.semiring.LogProb] : Token -> Token [start=S, proof_nodes=40]
    atoms span, S, N
    rule pair : span(I, K, N), span(K, J, N) |- span(I, J, S)
    lexicon
        "cat" : N #[entry=feline]
        "cat" : N #[entry=whip]
        "dog" : N #[entry=canine]

index map Sem : Pairs.Term -> Ty
    N => Entity
    S => Truth

interpret meaning [reindex=Sem, mapped=ty] : Pairs -> Meaning(ty)
    rule pair = join
    axiom feline = word
    axiom whip = word
    axiom canine = word

define join(left : Meaning(Entity), right : Meaning(Entity)) : Meaning(Truth) !{} =
    return Join(left, right)

define word[a : Ty]() : Meaning(a) !{} =
    return Word

define mass_of(rows : meaning.Proofs) : Real !{} =
    case rows
        meaning.proof_end =>
            return 0.0
        meaning.proof_entry[i, j, cat, ty](proof, weight, tail) =>
            let value <- meaning[i, j, cat, ty](proof)
            let rest <- mass_of(tail)
            return rest + exp(weight)

program count : Token -> Mass
    let proofs = parse_proofs(Pairs, sentence, 4, meaning)
    let mass <- mass_of(proofs)
    score evidence = mass
    return mass

export count
"""


@pytest.mark.parametrize(
    ("sentence", "proofs"),
    [(["cat", "dog"], 2.0), (["cat", "cat"], 4.0), (["dog", "dog"], 1.0)],
)
def test_a_reindexed_interpretation_weighs_each_proof_once(
    sentence: list[str], proofs: float
) -> None:
    model = Model(_SOURCE)
    run = run_program(
        model.checked_module, "count", data={"sentence": sentence}, sites={}
    )
    assert run.log_joint.item() == pytest.approx(proofs, abs=1e-12)
    bound = model.bind({"sentence": sentence})
    scored = bound.program.log_joint(bound.input, bound.tensor_data())
    assert scored.shape == torch.Size([1])
    assert scored.item() == pytest.approx(proofs, abs=1e-12)


def test_a_deduction_interpretation_has_no_scoped_contract() -> None:
    assert Model(_SOURCE).schema.scoped_interpretations == ()
