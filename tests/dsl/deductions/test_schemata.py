"""Rule schemata expand to exactly the rules they stand for.

Two schemata, forward and backward generalized composition over a slash
spine of length ``n`` and slash ``e``, instantiated at ``n <= 2``, are
CCG application, harmonic and crossed composition, and their degree-two
generalizations: the ten hand-written rules of `_schemata.HAND`, with the
same charts on the compiled agenda and the same weights on the reference
machine. A constraint removes exactly the instance it excludes, and a
shared weight family is one parameter that every instance naming it
trains.
"""

from __future__ import annotations

import pytest
import torch

from quivers.dsl import Compiler, CompileError, parse
from quivers.dsl.ast_nodes import DeductionDecl
from quivers.dsl.deduction_composition import CompositionError, compose_deductions
from quivers.dsl.deduction_schemata import canonical_rule, family_parameter_key
from quivers.dsl.emit import module_to_source
from quivers.dsl.parser import ParseError
from quivers.dsl.qiec_lowering import lower_qvr_to_qiec

from tests.dsl.deductions._schemata import HAND, SCHEMATA, SENTENCES
from tests.dsl.deductions._support import deduction_system, families, reference_weight

INSTANCES = (
    "forward_0_Fwd",
    "forward_1_Fwd",
    "forward_1_Bwd",
    "forward_2_Fwd",
    "forward_2_Bwd",
    "backward_0_Bwd",
    "backward_1_Fwd",
    "backward_1_Bwd",
    "backward_2_Fwd",
    "backward_2_Bwd",
)


def _deduction(source: str) -> DeductionDecl:
    """The composed deduction of a source."""
    (deduction,) = [
        statement
        for statement in compose_deductions(parse(source)).statements
        if isinstance(statement, DeductionDecl)
    ]
    return deduction


def _shapes(deduction: DeductionDecl) -> list[str]:
    """The rules of a deduction up to the names of rules and variables."""
    atoms = frozenset(deduction.atoms)
    return sorted(canonical_rule(rule, atoms) for rule in deduction.rules)


def _charts(source: str) -> list[tuple[float, list[tuple[str, float]]]]:
    """Each sentence's goal weight and chart on the compiled agenda."""
    system = deduction_system(source)
    out = []
    for sentence in SENTENCES:
        view = system(list(sentence))
        chart = sorted(
            (repr(item), float(weight.detach())) for item, weight in view.chart.items()
        )
        out.append((float(view.goal_weight().detach()), chart))
    return out


def test_the_schemata_instantiate_to_the_hand_written_rules() -> None:
    schemata = _deduction(SCHEMATA)
    assert tuple(rule.name for rule in schemata.rules) == INSTANCES
    assert all(not rule.parameters for rule in schemata.rules)
    assert _shapes(schemata) == _shapes(_deduction(HAND))
    assert len(set(_shapes(schemata))) == 10


def test_a_degree_two_instance_is_the_nested_spine() -> None:
    rule = next(
        rule for rule in _deduction(SCHEMATA).rules if rule.name == "backward_2_Fwd"
    )
    assert canonical_rule(rule, frozenset(_deduction(SCHEMATA).atoms)) == (
        "span(_0, _1, Fwd(Fwd(_2, _3), _4)), span(_1, _5, Bwd(_6, _2)) "
        "|- span(_0, _5, Fwd(Fwd(_6, _3), _4))"
    )


_NAME_SEQUENCES = """\
object Word : FinSet 8

deduction Meanings : Word -> Word [start=S, depth=4, tolerance=0.0]
    atoms S, NP, Fwd, Bwd, span, App, kim, sleeps
    binders Lam
    rule compose[n : Nat] : span(I, K, Fwd(X, Y), F), span(K, J, Y |Fwd Z ... n, G) |- span(I, J, X |Fwd Z ... n, Lam(z ... n, App(F, G |App z ... n)))
    rules compose[n <= 2]
    lexicon
        "Kim" : NP = kim
        "sleeps" : Bwd(S, NP) = sleeps
"""


def test_a_name_sequence_folds_right_and_binds_the_left_spines_names() -> None:
    written = _NAME_SEQUENCES.replace(
        """    rule compose[n : Nat] : span(I, K, Fwd(X, Y), F), span(K, J, Y |Fwd Z ... n, G) |- span(I, J, X |Fwd Z ... n, Lam(z ... n, App(F, G |App z ... n)))
    rules compose[n <= 2]""",
        """    rule compose_0 : span(I, K, Fwd(X, Y), F), span(K, J, Y, G) |- span(I, J, X, App(F, G))
    rule compose_1 : span(I, K, Fwd(X, Y), F), span(K, J, Fwd(Y, A), G) |- span(I, J, Fwd(X, A), Lam(a, App(F, App(G, a))))
    rule compose_2 : span(I, K, Fwd(X, Y), F), span(K, J, Fwd(Fwd(Y, A), B), G) |- span(I, J, Fwd(Fwd(X, A), B), Lam(a, Lam(b, App(F, App(App(G, a), b)))))""",
    )
    emitted = module_to_source(parse(_NAME_SEQUENCES))
    assert _shapes(_deduction(emitted)) == _shapes(_deduction(written))
    assert _shapes(_deduction(_NAME_SEQUENCES)) == _shapes(_deduction(emitted))


def test_the_schemata_give_the_hand_written_charts() -> None:
    hand = _charts(HAND)
    assert _charts(SCHEMATA) == hand
    goals = [goal for goal, _ in hand]
    assert goals[1] == pytest.approx(1.0986122886681098, abs=1e-6)
    assert goals[-1] == float("-inf")


def test_the_reference_machine_scores_the_schemata_like_the_rules() -> None:
    hand = lower_qvr_to_qiec(parse(HAND), file_path="hand.qvr")
    schemata = lower_qvr_to_qiec(parse(SCHEMATA), file_path="schemata.qvr")
    for sentence in SENTENCES[:3]:
        expected = reference_weight(hand, sentence)
        assert reference_weight(schemata, sentence) == expected


def test_a_constraint_removes_exactly_the_instance_it_excludes() -> None:
    restricted = SCHEMATA.replace(
        "forward[n <= 2] where n > 0 || e == Fwd",
        "forward[n <= 2] where (n > 0 || e == Fwd) && not (n == 1 && e == Bwd)",
    )
    full = _deduction(SCHEMATA)
    kept = _deduction(restricted)
    assert {rule.name for rule in full.rules} - {rule.name for rule in kept.rules} == {
        "forward_1_Bwd"
    }
    removed = next(rule for rule in full.rules if rule.name == "forward_1_Bwd")
    atoms = frozenset(full.atoms)
    assert sorted(set(_shapes(full)) - set(_shapes(kept))) == [
        canonical_rule(removed, atoms)
    ]
    assert len(kept.rules) == len(full.rules) - 1


def test_a_membership_constraint_keeps_only_the_listed_values() -> None:
    narrowed = SCHEMATA.replace(
        "backward[n <= 2] where n > 0 || e == Bwd", "backward[n <= 1, e in {Bwd}]"
    )
    names = [rule.name for rule in _deduction(narrowed).rules]
    assert [name for name in names if name.startswith("backward")] == [
        "backward_0_Bwd",
        "backward_1_Bwd",
    ]


SIGNED = """\
index Dir = Fwd | Bwd

object Word : FinSet 32

deduction signature Combinators
    atoms S, NP, Fwd, Bwd, span
    rule forward[n : Nat, e : Dir] : span(I, K, Fwd(X, Y)), span(K, J, Y |e Z ... n) |- span(I, J, X |e Z ... n)
    rules forward[n <= 2] where n > 0 || e == Fwd

deduction CCG : Word -> Word [start=S]
    extends Combinators[n <= 1]
    atoms mary
    lexicon
        "Mary" : NP = mary
"""


def test_an_extension_restricts_the_instances_of_a_signature() -> None:
    names = [rule.name for rule in _deduction(SIGNED).rules]
    assert names == ["forward_0_Fwd", "forward_1_Fwd", "forward_1_Bwd"]


def test_a_restriction_naming_no_parameter_of_the_signature_is_refused() -> None:
    with pytest.raises(CompositionError, match="constrains m, which no rule schema"):
        compose_deductions(
            parse(SIGNED.replace("Combinators[n <= 1]", "Combinators[m <= 1]"))
        )


SHARED = SCHEMATA.replace(
    "|- span(I, J, X |e Z ... n)\n    rule backward",
    "|- span(I, J, X |e Z ... n) #[shared = composition(n)]\n    rule backward",
).replace(
    "|- span(I, J, X |e Z ... n)\n    rules",
    "|- span(I, J, X |e Z ... n) #[shared = composition(n)]\n    rules",
)

SPLIT = SHARED.replace(
    "#[shared = composition(n)]\n    rule backward",
    "#[shared = forward(n, e)]\n    rule backward",
).replace(
    "#[shared = composition(n)]\n    rules", "#[shared = backward(n, e)]\n    rules"
)


def _gradients(source: str, sentence: tuple[str, ...]) -> dict[str, float]:
    """The gradient of a sentence's log weight at every shared family index."""
    system = deduction_system(source)
    found = families(system)
    view = system(list(sentence))
    view.goal_weight().backward()
    return {
        key: float(parameter.grad) if parameter.grad is not None else 0.0
        for key, parameter in found.items()
    }


@pytest.mark.parametrize(
    ("sentence", "both"),
    [
        (("Mary", "probably", "sleeps", "today"), 1),
        (("Mary", "might", "give", "Sue", "books"), 0),
    ],
)
def test_a_shared_weight_receives_the_gradient_of_every_instance(
    sentence: tuple[str, ...], both: int
) -> None:
    shared = _gradients(SHARED, sentence)
    split = _gradients(SPLIT, sentence)
    for n in (0, 1, 2):
        instances = {
            key: value
            for key, value in split.items()
            if any(
                key.endswith(family_parameter_key(f"[{n},{e}]")) for e in ("Fwd", "Bwd")
            )
        }
        assert shared[family_parameter_key(f"composition[{n}]")] == pytest.approx(
            sum(instances.values()), abs=1e-6
        )
    # A forward and a backward instance of degree `both` both fire, and the
    # shared weight's gradient is the sum of theirs.
    firing = [
        key
        for key, value in split.items()
        if value > 0
        and any(
            key.endswith(family_parameter_key(f"[{both},{e}]")) for e in ("Fwd", "Bwd")
        )
    ]
    assert len(firing) == 2, firing
    assert {key.split("_L")[0] for key in firing} == {"forward", "backward"}


def test_every_instance_naming_a_family_reads_one_parameter() -> None:
    system = deduction_system(SHARED)
    system(list(SENTENCES[1]))
    keys = sorted(families(system).keys())
    assert keys == [family_parameter_key(f"composition[{n}]") for n in (0, 1, 2)]


def test_both_engines_read_a_shared_weight_by_its_family() -> None:
    module = lower_qvr_to_qiec(parse(SHARED), file_path="shared.qvr")
    system = deduction_system(SHARED)
    sentence = list(SENTENCES[1])
    system(sentence)
    values = {0: -0.4, 1: 0.3, 2: -1.2}
    with torch.no_grad():
        for n, value in values.items():
            families(system)[family_parameter_key(f"composition[{n}]")].fill_(value)
    classic = float(system(sentence).goal_weight().detach())
    weight = reference_weight(
        module,
        sentence,
        {f"CCG.family.composition[{n}]": v for n, v in values.items()},
    )
    assert weight == pytest.approx(classic, abs=1e-6)
    assert classic != pytest.approx(1.0986122886681098, abs=1e-3)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            ("forward[n <= 2] where n > 0 || e == Fwd", "forward where e == Fwd"),
            "parameter 'n' ranges over Nat; bound it",
        ),
        (
            ("forward[n <= 2] where", "forward[m <= 2] where"),
            "schema 'forward' has no parameter or variable 'm'",
        ),
        (
            ("forward[n <= 2] where n > 0 || e == Fwd", "forward[n <= 2]"),
            "instances 'forward_0_Fwd' and 'forward_0_Bwd' of schema 'forward' are "
            "the same rule",
        ),
        (
            ("rules forward[n <= 2]", "rules fwd[n <= 2]"),
            "`rules fwd` names no rule schema in scope",
        ),
        (
            ("index Dir = Fwd | Bwd", "index Dir = Fwd | Bwd | Nest(Dir)"),
            "whose constructor 'Nest' takes arguments",
        ),
        (
            (
                "span(K, J, Y |e Z ... n) |- span(I, J, X |e Z ... n)\n    rule backward",
                "span(K, J, Y |e Z ... n) |- span(I, J, X |e Z ... 2)\n    rule backward",
            ),
            "the sequence variable 'Z' has length 'n' in one place and '2' in another",
        ),
        (
            (
                "span(I, J, X |e Z ... n)\n    rule backward",
                "span(I, J, X |e Z ... n) #[shared = composition(n), parent = backward]\n    rule backward",
            ),
            "reads the shared weight composition",
        ),
        (
            ("e == Fwd, backward", "e == Up, backward"),
            "schema 'forward' has no parameter or variable 'Up'",
        ),
        (
            (
                "|- span(I, J, X |e Z ... n)\n    rule backward",
                "|- span(I, J, Z)\n    rule backward",
            ),
            "'Z' is a sequence variable and cannot also be an ordinary",
        ),
        (
            (
                "|- span(I, J, X |e Z ... n)\n    rule backward",
                "|- span(I, J, Fwd(X |e Z ... n, Z_1))\n    rule backward",
            ),
            "stands for the name 'Z_1', which the rule already uses",
        ),
    ],
)
def test_an_ill_formed_schema_is_refused(edit: tuple[str, str], message: str) -> None:
    old, new = edit
    assert old in SCHEMATA
    with pytest.raises(CompositionError, match=message.replace("[", r"\[")):
        compose_deductions(parse(SCHEMATA.replace(old, new, 1)))


def test_the_compiler_reports_a_schema_error_where_it_is() -> None:
    bad = SCHEMATA.replace("forward[n <= 2] where", "forward[m <= 2] where")
    with pytest.raises(CompileError) as caught:
        Compiler(parse(bad))
    assert "schema 'forward' has no parameter or variable 'm'" in str(caught.value)


def test_a_spine_outside_a_rule_schema_does_not_parse() -> None:
    with pytest.raises(ParseError, match="a slash spine"):
        parse("object A : Y |e Z ... n\n")


def test_an_instance_named_like_a_rule_is_refused() -> None:
    clash = SCHEMATA.replace(
        "    rules forward",
        "    rule forward_1_Fwd : span(I, J, X) |- span(I, J, X)\n    rules forward",
    )
    with pytest.raises(CompositionError, match="has the name of another rule"):
        compose_deductions(parse(clash))
