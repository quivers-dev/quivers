"""Refinements: features on a base's atoms, checked as restrictions, with forgetful maps.

``Agree refines CCG`` gives nouns, noun phrases, and verbs a number. The
tests pin that it accepts the grammatical sentences and rejects the
ungrammatical ones the base accepts, that the forgetful image of every
derivation of the refinement is a derivation of the base, that a rule or
an entry with no base counterpart is refused, and that reification
transported along the forgetful map agrees with the base's reification of
the forgotten item.
"""

from __future__ import annotations

import pickle

import pytest

from quivers.dsl import CompileError, loads, parse
from quivers.dsl.lexical import Derivation, LexicalError, expand_lexical
from quivers.dsl.lexical.features import Features

from tests.dsl.lexical._refinement import AGREE, BASE, GRAMMATICAL, UNGRAMMATICAL
from tests.dsl.meta._support import ValueSampler, compile_source, plain, run

SAMPLES = 120
"""Random refined items the transport law is checked on."""


def test_feature_maps_keep_their_values_in_equality_and_pickle() -> None:
    values = {"NP": (("sg",),)}
    singular = Features(sets={"NP": ("Number",)}, values=values)
    same = pickle.loads(pickle.dumps(singular))
    values["NP"] = (("pl",),)
    plural = Features(sets={"NP": ("Number",)}, values=values)

    assert singular == same
    assert hash(singular) == hash(same)
    assert singular != plural
    assert singular.instances() == same.instances() == {"NP__sg": "NP"}
    assert plural.instances() == {"NP__pl": "NP"}


def test_derivation_equality_includes_item_identity_and_premises() -> None:
    item = object()
    premise = Derivation(item=object())
    step = Derivation(item=item, rule="apply", premises=(premise,))
    same = Derivation(item=item, rule="apply", premises=(premise,))

    assert step == same
    assert hash(step) == hash(same)
    assert step != Derivation(item=item, rule="apply")
    assert step != Derivation(item=object(), rule="apply", premises=(premise,))


@pytest.fixture(scope="module")
def program():
    return loads(BASE + AGREE)


def _derivations(chart, item, depth: int = 0) -> list[Derivation]:
    """Every derivation of an item in a chart.

    Parameters
    ----------
    chart : ChartView
        The chart.
    item : tuple
        The item.
    depth : int
        The recursion depth, bounding cyclic charts.

    Returns
    -------
    list[Derivation]
        The derivations.
    """
    assert depth < 12
    found = [Derivation(item=item)] if not chart.derivations(item) else []
    for _, rule, premises in chart.derivations(item):
        combos: list[tuple[Derivation, ...]] = [()]
        for premise in premises:
            below = _derivations(chart, premise, depth + 1)
            combos = [(*c, d) for c in combos for d in below]
        found.extend(Derivation(item=item, rule=rule, premises=c) for c in combos)
    return found


def _is_base_derivation(chart, derivation: Derivation) -> bool:
    """Whether a derivation is one the base's chart holds.

    Parameters
    ----------
    chart : ChartView
        The base's chart.
    derivation : Derivation
        A derivation of the base's items.

    Returns
    -------
    bool
        Whether each step is an application the chart records, or a
        lexical item of it.
    """
    if not derivation.rule:
        return chart.try_weight(derivation.item) is not None
    premises = tuple(p.item for p in derivation.premises)
    if (derivation.rule, premises) not in {
        (rule, below) for _, rule, below in chart.derivations(derivation.item)
    }:
        return False
    return all(_is_base_derivation(chart, p) for p in derivation.premises)


def test_the_refinement_rejects_disagreement_the_base_accepts(program) -> None:
    base = program.deductions["CCG"]
    agree = program.deductions["Agree"]
    for sentence in (*GRAMMATICAL, *UNGRAMMATICAL):
        assert float(base(sentence.split()).goal_weight()) > -1e300, sentence
    for sentence in GRAMMATICAL:
        assert float(agree(sentence.split()).goal_weight()) > -1e300, sentence
    for sentence in UNGRAMMATICAL:
        assert float(agree(sentence.split()).goal_weight()) < -1e300, sentence


def test_every_refined_derivation_forgets_to_a_base_derivation(program) -> None:
    refinement = program.refinements["Agree"]
    assert refinement.base == "CCG"
    checked = 0
    for sentence in GRAMMATICAL:
        refined = program.deductions["Agree"](sentence.split())
        base = program.deductions["CCG"](sentence.split())
        for item, _ in refined.goal_items:
            for derivation in _derivations(refined, item):
                image = refinement.forget_derivation(derivation)
                assert _is_base_derivation(base, image), image
                checked += 1
        for item, _ in refined.chart.items():
            assert base.try_weight(refinement.forget_item(item)) is not None, item
    assert checked >= 2


def test_rule_images_name_base_rules(program) -> None:
    images = program.refinements["Agree"].rule_images
    assert images == {"fwd_app": "fwd_app", "bwd_app": "bwd_app"}


def test_a_rule_with_no_base_counterpart_is_refused() -> None:
    extra = AGREE.replace(
        "    lexicon\n",
        "    rule raise : span(I, J, NP[n]) |- span(I, J, Fwd(S, Bwd(S, NP[n])))\n"
        "    lexicon\n",
    )
    with pytest.raises(
        LexicalError, match="rule 'raise__pl' has no counterpart in 'CCG'"
    ):
        expand_lexical(parse(BASE + extra), module_name="t", file_path="t.qvr")


def test_an_entry_with_no_base_counterpart_is_refused() -> None:
    extra = AGREE.replace(
        '        "dogs" : N[pl] = dog\n', '        "dogs" : NP[pl] = dog\n'
    )
    with pytest.raises(LexicalError, match="lexicon entry 'dogs' : NP .* is no entry"):
        expand_lexical(parse(BASE + extra), module_name="t", file_path="t.qvr")


def test_a_refinement_without_features_is_refused() -> None:
    plain_copy = (
        "\ndeduction Copy : Word -> Word [start=S]\n    refines CCG\n    atoms S\n"
    )
    with pytest.raises(CompileError, match="declares no atom with features"):
        loads(BASE + plain_copy)


def test_features_outside_their_set_are_refused() -> None:
    wrong = AGREE.replace('"dog" : N[sg]', '"dog" : N[S]')
    with pytest.raises(LexicalError, match="S is no member of Num"):
        expand_lexical(parse(BASE + wrong), module_name="t", file_path="t.qvr")


def test_a_featured_atom_written_bare_is_refused() -> None:
    wrong = AGREE.replace('"dog" : N[sg]', '"dog" : N')
    with pytest.raises(
        LexicalError, match=r"N has features, so it is written N\[\.\.\.\]"
    ):
        expand_lexical(parse(BASE + wrong), module_name="t", file_path="t.qvr")


@pytest.fixture(scope="module")
def checked():
    return compile_source(BASE + AGREE)


def test_transported_reification_agrees_with_forgetting_first(checked) -> None:
    sampler = ValueSampler(checked, seed=494)
    roots = set()
    for _ in range(SAMPLES):
        item = sampler.sample("Agree.Item", 4)
        transported = run(checked, "Agree.Item.quote", item)
        forgotten = run(checked, "Agree.Item.forget", item)
        assert plain(transported) == plain(run(checked, "CCG.Item.quote", forgotten))
        roots.add(str(run(checked, "Agree.Item.show", item)).split("(")[0])
    assert {"Agree.NP__sg", "Agree.span"} & roots


def test_the_transport_law_is_a_generated_property() -> None:
    module = expand_lexical(parse(BASE + AGREE), module_name="t", file_path="t.qvr")
    names = [getattr(test, "name", "") for test in module.module.tests]
    assert any("Agree.Item.quote transports CCG.Item.quote" in n for n in names)


LAZY_BASE = BASE.replace(
    '        "the" : Fwd(NP, N) = the\n',
    '        "the" : ∀ D in Det. D = the #[instantiate=lazy]\n',
).replace("    lexicon\n", "    categories Det = Fwd(NP, N)\n    lexicon\n", 1)
LAZY_AGREE = AGREE.replace(
    "Fwd(NP[n], N[n]) = the", "Fwd(NP[n], N[n]) = the #[instantiate=lazy]"
)


def test_a_lazy_refinement_of_a_lazy_base_forgets_to_its_derivations() -> None:
    program = loads(LAZY_BASE + LAZY_AGREE)
    refinement = program.refinements["Agree"]
    for sentence in GRAMMATICAL:
        refined = program.deductions["Agree"](sentence.split())
        base = program.deductions["CCG"](sentence.split())
        assert float(refined.goal_weight()) > -1e300, sentence
        for item, _ in refined.goal_items:
            for derivation in _derivations(refined, item):
                assert _is_base_derivation(
                    base, refinement.forget_derivation(derivation)
                )
    for sentence in UNGRAMMATICAL:
        assert (
            float(program.deductions["Agree"](sentence.split()).goal_weight()) < -1e300
        )


def test_a_lazy_refinement_of_a_bounded_entry_forgets_to_its_derivations() -> None:
    program = loads(BASE + LAZY_AGREE)
    refinement = program.refinements["Agree"]
    for sentence in GRAMMATICAL:
        refined = program.deductions["Agree"](sentence.split())
        base = program.deductions["CCG"](sentence.split())
        assert float(refined.goal_weight()) > -1e300, sentence
        for item, _ in refined.goal_items:
            for derivation in _derivations(refined, item):
                assert _is_base_derivation(
                    base, refinement.forget_derivation(derivation)
                )
    for sentence in UNGRAMMATICAL:
        assert (
            float(program.deductions["Agree"](sentence.split()).goal_weight()) < -1e300
        )


def test_a_lazy_base_derives_its_quotation_and_transports_it() -> None:
    module = expand_lexical(
        parse(LAZY_BASE + LAZY_AGREE), module_name="t", file_path="t.qvr"
    )
    names = [getattr(test, "name", "") for test in module.module.tests]
    assert any("Agree.Item.quote transports CCG.Item.quote" in n for n in names)


_LAYOUT = """    sorts
        Mode : object
    atoms Plain : Mode
    constructor Modal : Mode, Item -> Item
"""


def _sorted_base(*, signature: bool = False) -> str:
    source = BASE.replace(", Quote[Category via ccg_quote]", "")
    if signature:
        return source.replace(
            "deduction CCG", "deduction signature Modes\n" + _LAYOUT + "\ndeduction CCG"
        ).replace("    atoms S,", "    extends Modes\n    atoms S,")
    return source.replace("    atoms S,", _LAYOUT + "    atoms S,")


@pytest.mark.parametrize("signature", [False, True])
@pytest.mark.parametrize("restate", [False, True])
def test_a_refinement_inherits_sorted_constructors(
    signature: bool, restate: bool
) -> None:
    refined = (
        AGREE.replace("    atoms NP", _LAYOUT + "    atoms NP") if restate else AGREE
    )
    checked = compile_source(
        _sorted_base(signature=signature)
        + refined
        + """
define forgotten : CCG.Item !{} =
    let result <- Agree.Item.forget(Agree.Modal(Agree.Plain, Agree.NP__sg))
    return result

define expected : CCG.Item !{} =
    return CCG.Modal(CCG.Plain, CCG.NP)
"""
    )
    assert plain(run(checked, "forgotten")) == plain(run(checked, "expected"))


def test_inherited_patterns_use_the_refining_sort() -> None:
    from quivers.dsl.deduction_composition import compose_deductions

    source = _sorted_base().replace(
        "    rule fwd_app",
        "    rule modal : span(I, J, Modal(Plain, X)) |- span(I, J, X)\n    rule fwd_app",
    )
    expanded = expand_lexical(
        compose_deductions(parse(source + AGREE)), module_name="t", file_path="t.qvr"
    )
    refined = expanded.refinements["Agree"]
    assert refined.atom_images["Agree.Mode::Agree.Plain"] == "CCG.Mode::CCG.Plain"
    assert refined.rule_images["modal"] == "modal"
    agree = next(
        s for s in expanded.module.statements if getattr(s, "name", None) == "Agree"
    )
    modal = next(rule for rule in agree.rules if rule.name == "modal")
    assert modal.premises[0].args[2].args[0].name == "Agree.Mode::Agree.Plain"


def test_a_refinement_cannot_change_a_constructors_slots() -> None:
    refined = AGREE.replace(
        "    atoms NP", "    constructor Modal : Item -> Item\n    atoms NP"
    )
    with pytest.raises(CompileError, match="Modal.*CCG.*Agree"):
        loads(_sorted_base() + refined)


def test_imported_refinement_exposes_inherited_sorts() -> None:
    grammar = _sorted_base(signature=True) + AGREE.replace(
        "deduction Agree", "export deduction Agree"
    )
    loads(
        """import grammars.agree as G

define modal(mode : G.Agree.Mode, item : G.Agree.Item) : G.Agree.Item !{} =
    return G.Agree.Modal(mode, item)
""",
        modules={"grammars.agree": grammar},
    )
