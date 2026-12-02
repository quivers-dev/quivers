"""An extending deduction weighs the rules and entries it takes.

A signature's rules and a lexicon module's entries are unweighted; the
deduction extending the signature says, per ``extends`` and ``lexicon``
entry, whether they learn one weight (``shared``) or one per instance
(``per instance``). On a corpus that composes at degree one only,
per-instance weights move ``fc_1`` and leave ``fc_2`` at zero, shared
weights move them together, two grammars extending one signature learn
apart, and treating per instance as shared changes a fitted weight.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest
import torch

from quivers.dsl.ast_nodes import (
    DeductionDecl,
    DeductionExtension,
    DeductionSignatureDecl,
    LexiconReference,
    Module,
    SequentRule,
    Statement,
)
from quivers.dsl.ast_nodes.deduction_parts import WeightMode
from quivers.dsl.compiler import Compiler
from quivers.dsl.deduction_composition import CompositionError, compose_deductions

from quivers.dsl import deduction_composition
from quivers.dsl.compiler import deductions
from quivers.dsl.lexical import Instance, Specialization, Term, family_of_entry
from quivers.dsl.lexical import expand as expand_module
from quivers.dsl.modules import interpret_source
from quivers.stochastic.agenda import DeductionSystem
from quivers.stochastic.deduction import adam_fit_deduction

CORE = """\
object Word : FinSet 8

deduction signature Core
    atoms S, NP, Fwd, Bwd, span
    rule fa : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule ba : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)
    rule fc[n : Nat] : span(I, K, Fwd(X, Y)), span(K, J, Y |Fwd Z ... n) |- span(I, J, X |Fwd Z ... n)
"""

GRAMMAR = """
deduction {name} : Word -> Word [start=S, depth=6]
    extends Core
    rules fc[n <= 2] where n > 0
    atoms kim, sleeps, probably, surely, gives
    lexicon
        "Kim" : NP = kim
        "sleeps" : Bwd(S, NP) = sleeps
        "probably" : Fwd(S, S) = probably
        "surely" : Fwd(S, S) = surely
        "gives" : Fwd(Fwd(S, NP), NP) = gives
"""

CORPUS = [["probably", "surely", "Kim", "sleeps"]]
"""A sentence ``fc_1`` derives (``probably surely`` composed) and ``fc_2`` never does."""


def _weighed(
    source: str, modes: dict[str, WeightMode | tuple[WeightMode, ...]]
) -> Module:
    """A source's flat module with the named declarations' ``extends`` weighed.

    A single mode weighs every entry of the declaration's ``extends``; a
    tuple gives one mode per entry.
    """
    flat = interpret_source(source)
    statements: list[Statement] = []
    for statement in flat.module.statements:
        if (
            isinstance(statement, DeductionDecl | DeductionSignatureDecl)
            and statement.name in modes
        ):
            extends: tuple[DeductionExtension, ...] = statement.extends
            given = modes[statement.name]
            weights = given if isinstance(given, tuple) else (given,) * len(extends)
            statement = statement.with_(
                extends=tuple(
                    extension.with_(weights=mode)
                    for extension, mode in zip(extends, weights, strict=True)
                )
            )
        statements.append(statement)
    return flat.module.with_(statements=tuple(statements))


def _systems(module: Module) -> dict[str, DeductionSystem]:
    """The compiled deductions of a flat module, by name."""
    deductions = getattr(Compiler(module).compile(), "deductions")
    assert isinstance(deductions, dict)
    out: dict[str, DeductionSystem] = {}
    for name, system in deductions.items():
        assert isinstance(system, DeductionSystem)
        out[name] = system
    return out


def _fit(system: DeductionSystem) -> None:
    """Fit a deduction's weights to the corpus."""
    torch.manual_seed(0)
    adam_fit_deduction(system, CORPUS, steps=30, lr=5e-2)


def _parameters(system: DeductionSystem) -> dict[str, torch.nn.Parameter]:
    """A deduction's rule parameters, by name."""
    return dict(system.modules["_rule_module"].named_parameters())


def _weight(system: DeductionSystem, instance: str) -> float:
    """The fitted log weight an instance of ``fc`` reads, zero when it learned none."""
    parameters = _parameters(system)
    for name, parameter in parameters.items():
        if name.startswith(f"rule_{instance}.") or name == "families._LCore_Cfc_R":
            return float(parameter.detach())
    return 0.0


def test_per_instance_weights_train_independently() -> None:
    (system,) = _systems(
        _weighed(CORE + GRAMMAR.format(name="G"), {"G": "per instance"})
    ).values()
    _fit(system)
    names = _parameters(system)
    assert any(name.startswith("rule_fc_1.") for name in names)
    assert not any(name.startswith("families.") for name in names)
    assert _weight(system, "fc_1") != pytest.approx(0.0)
    assert _weight(system, "fc_2") == pytest.approx(0.0)


def test_shared_weights_tie_the_instances() -> None:
    (system,) = _systems(
        _weighed(CORE + GRAMMAR.format(name="G"), {"G": "shared"})
    ).values()
    _fit(system)
    names = _parameters(system)
    assert not any(name.startswith("rule_fc_") for name in names)
    assert "families._LCore_Cfc_R" in names
    assert _weight(system, "fc_1") == _weight(system, "fc_2") != pytest.approx(0.0)


def test_unweighted_is_the_default() -> None:
    (system,) = _systems(_weighed(CORE + GRAMMAR.format(name="G"), {})).values()
    assert float(system(CORPUS[0]).goal_weight().detach()) > float("-inf")
    module = system.modules.get("_rule_module")
    assert module is None or not list(module.parameters())


def test_two_grammars_extending_one_signature_do_not_share() -> None:
    source = CORE + GRAMMAR.format(name="G") + GRAMMAR.format(name="H")
    systems = _systems(_weighed(source, {"G": "shared", "H": "shared"}))
    (g,) = [system for name, system in systems.items() if name.endswith("G")]
    (h,) = [system for name, system in systems.items() if name.endswith("H")]
    _fit(g)
    assert _weight(g, "fc_1") != pytest.approx(0.0)
    assert _weight(h, "fc_1") == pytest.approx(0.0)
    assert all(
        parameter is not other
        for parameter in _parameters(g).values()
        for other in _parameters(h).values()
    )


def test_collapsing_per_instance_to_shared_changes_a_fitted_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = CORE + GRAMMAR.format(name="G")
    (honest,) = _systems(_weighed(source, {"G": "per instance"})).values()
    _fit(honest)
    original = deduction_composition._Composition._weighed

    def collapsed(
        self: deduction_composition._Composition,
        instance: deduction_composition.SequentRule,
        rule: deduction_composition.SequentRule,
        origin: str,
    ) -> deduction_composition.SequentRule:
        self.weights = {
            name: [extension.with_(weights="shared") for extension in extensions]
            for name, extensions in self.weights.items()
        }
        return original(self, instance, rule, origin)

    monkeypatch.setattr(deduction_composition._Composition, "_weighed", collapsed)
    (mutant,) = _systems(_weighed(source, {"G": "per instance"})).values()
    _fit(mutant)
    assert _weight(honest, "fc_2") == pytest.approx(0.0)
    assert _weight(mutant, "fc_2") != pytest.approx(0.0)


def _refusal(module: Module) -> CompositionError:
    """The composition error composing a module raises."""
    with pytest.raises(CompositionError) as caught:
        compose_deductions(module)
    return caught.value


def test_a_signature_cannot_weigh_what_it_extends() -> None:
    source = CORE + "\ndeduction signature Weighed\n    extends Core\n    atoms N\n"
    error = _refusal(_weighed(source, {"Weighed": "shared"}))
    assert "weight mode belongs to a deduction" in str(error)


def test_two_modes_on_one_rule_are_refused() -> None:
    source = (
        CORE
        + "\ndeduction signature More\n    extends Core\n    atoms N\n"
        + GRAMMAR.format(name="G").replace("extends Core", "extends Core, More")
    )
    error = _refusal(_weighed(source, {"G": ("shared", "per instance")}))
    assert "give it one weight mode" in str(error)


def test_a_rule_its_library_weighs_is_refused() -> None:
    source = (CORE + GRAMMAR.format(name="G")).replace(
        "|- span(I, J, X)\n    rule ba", "|- span(I, J, X) #[learnable]\n    rule ba"
    )
    error = _refusal(_weighed(source, {"G": "shared"}))
    assert "already weighs" in str(error)


COORDINATION = """\
object Word : FinSet 12

deduction signature Core
    atoms S, NP, span, Fwd, Bwd
    rule fwd : span(I, K, Fwd(X, Y)), span(K, J, Y) |- span(I, J, X)
    rule bwd : span(I, K, Y), span(K, J, Bwd(X, Y)) |- span(I, J, X)

lexicon Coordination for Core
    atoms and_c
    "and" : ∀ X in Conj. Fwd(Bwd(X, X), X) = and_c

deduction G : Word -> Word [start=S, depth=3]
    extends Core
    lexicon Coordination
    atoms john, sleeps, snores
    categories Arg = NP
    categories Conj = S, Bwd(Conj, Arg)
    lexicon
        "john" : NP = john
        "sleeps" : Bwd(S, NP) = sleeps
        "snores" : Bwd(S, NP) = snores
"""
"""A polymorphic "and" in a lexicon module, instantiated at ``S`` and ``Bwd(S, NP)``."""


def _lexicon_system(mode: WeightMode, source: str = COORDINATION) -> DeductionSystem:
    """A coordination grammar taking its lexicon weighed, fitted to one sentence."""
    flat = interpret_source(source)
    statements: list[Statement] = []
    for statement in flat.module.statements:
        if isinstance(statement, DeductionDecl) and statement.lexicons:
            references: tuple[LexiconReference, ...] = statement.lexicons
            statement = statement.with_(
                lexicons=tuple(item.with_(weights=mode) for item in references)
            )
        statements.append(statement)
    (system,) = _systems(flat.module.with_(statements=tuple(statements))).values()
    torch.manual_seed(0)
    adam_fit_deduction(system, [["john", "sleeps", "and", "snores"]], steps=30, lr=5e-2)
    return system


def _lexicon_fitted(mode: WeightMode, source: str = COORDINATION) -> dict[str, float]:
    """Every fitted weight of a coordination grammar taking its lexicon weighed."""
    system = _lexicon_system(mode, source)
    return {
        f"{owner}.{name}": float(parameter.detach())
        for owner, module in system.modules.items()
        for name, parameter in module.named_parameters()
    }


LAZY_COORDINATION = COORDINATION.replace("= and_c", "= and_c #[instantiate=lazy]")
"""The coordination grammar with its "and" instantiated lazily."""


def _chart(system: DeductionSystem, sentence: str) -> dict[tuple, float]:
    """A run's items and their weights."""
    chart = system(sentence.split())
    return {item: float(weight.detach()) for item, weight in chart.chart.items()}


def test_a_polymorphic_entry_learns_per_instance() -> None:
    # Each instantiation reads the entry's family at its categories, one
    # weight per instance: the one the sentence uses is fitted, the other
    # is untouched.
    fitted = _lexicon_fitted("per instance")
    instances = sorted(
        value for name, value in fitted.items() if "lexical__entry" in name
    )
    assert len(instances) == 2
    assert not any("lex_weight" in name for name in fitted)
    assert instances[0] == pytest.approx(0.0)
    assert instances[1] != pytest.approx(0.0)


def test_a_polymorphic_entry_shares_one_weight() -> None:
    fitted = _lexicon_fitted("shared")
    assert not any("lex_weight" in name for name in fitted)
    (shared,) = [value for name, value in fitted.items() if "lexical__entry" in name]
    assert shared != pytest.approx(0.0)


SENTENCES = ("john sleeps and snores", "john sleeps and john snores", "john sleeps")
"""Sentences coordinating at each instance of "and", and one without it."""


def _agree(eager: DeductionSystem, lazy: DeductionSystem) -> None:
    """Two fitted systems have the same weights and the same charts."""
    weights = {
        name: float(parameter.detach())
        for name, parameter in _parameters(eager).items()
    }
    found = {
        name: float(parameter.detach()) for name, parameter in _parameters(lazy).items()
    }
    assert found.keys() == weights.keys()
    for name, value in weights.items():
        assert found[name] == pytest.approx(value, abs=1e-6), name
    for sentence in SENTENCES:
        expected, run = _chart(eager, sentence), _chart(lazy, sentence)
        assert run.keys() == expected.keys(), sentence
        for item, value in expected.items():
            assert run[item] == pytest.approx(value, abs=1e-5), (sentence, item)


def test_per_instance_weights_on_a_lazy_entry_are_the_eager_ones() -> None:
    # The lazy placeholder weighs nothing, and each rule specialized to it
    # reads the consumed instance's own weight, so lazy and eager
    # instantiation fit the same weights and give the same charts.
    eager = _lexicon_system("per instance")
    lazy = _lexicon_system("per instance", LAZY_COORDINATION)
    assert sum(1 for name in _parameters(eager) if "lexical__entry" in name) == 2
    _agree(eager, lazy)


def test_a_placeholder_with_one_weight_is_not_the_eager_grammar(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Mutation: the placeholder carries the entry's one family and the
    # specialized rules read no instance weight, so every instance trains
    # one weight, which the eager per-instance weights do not.
    specialize = expand_module.specialize

    def single(
        lazy: Sequence[Instance],
        rules: Sequence[SequentRule],
        is_atom: Callable[[str], bool],
        owner: str,
        *,
        wrap: Callable[[Term], Term] | None = None,
        suffix: str = "lazy",
        per_word: bool = False,
    ) -> Specialization:
        """The specialization with every placeholder reading its entry's family.

        Parameters
        ----------
        lazy : Sequence[Instance]
            The lazily instantiated instances.
        rules : Sequence[SequentRule]
            The rules to specialize.
        is_atom : Callable[[str], bool]
            Whether a name is an atom.
        owner : str
            The deduction, for diagnostics.
        wrap : Callable[[Term], Term] | None
            The wrapper of a lexical item's category, if any.
        suffix : str
            The specialized rules' name suffix.
        per_word : bool
            Whether each word has its own placeholder.

        Returns
        -------
        Specialization
            The specialization, its placeholders weighing one family.
        """
        made = specialize(
            lazy,
            rules,
            is_atom,
            owner,
            wrap=wrap,
            suffix=suffix,
            per_word=per_word,
        )
        return made.with_(
            placeholders=tuple(
                p.with_(weights=(family_of_entry(p.source),), apart=False)
                for p in made.placeholders
            )
        )

    def ignored(
        weight_fn: Callable | None, factors: tuple[torch.Tensor, ...]
    ) -> Callable | None:
        """The rule's own weight function, without the instances' weights.

        Parameters
        ----------
        weight_fn : Callable | None
            The rule's own weight function.
        factors : tuple[torch.Tensor, ...]
            The instances' weights, dropped.

        Returns
        -------
        Callable | None
            The rule's own weight function.
        """
        return weight_fn

    monkeypatch.setattr(expand_module, "specialize", single)
    monkeypatch.setattr(deductions, "_times_entry_weights", ignored)
    eager = _lexicon_system("per instance")
    lazy = _lexicon_system("per instance", LAZY_COORDINATION)
    with pytest.raises(AssertionError):
        _agree(eager, lazy)
