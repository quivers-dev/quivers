"""Classify the extension of a deduction signature by a deduction.

A deduction ``G`` extending a signature ``S`` may derive items that are
already items of ``S``'s language (adding composition to an application
core derives new ``S`` categories), so a result about the core need not
survive the extension. In the vocabulary of theory inclusions
(`quivers.dsl.theories`), the inclusion of ``S``'s rules into ``G``'s is

* **definitional** when ``G`` adds no rules and no symbols to ``S``;
* **conservative** when, for every set of axioms in ``S``'s language, every
  item in ``S``'s language ``G`` derives from them ``S`` derives too;
* **neither** when some axioms in ``S``'s language let ``G`` derive an
  ``S`` item ``S`` does not.

The checker establishes conservativity by a sufficient syntactic
condition and refutes it with a witness, never by trust:

* every rule ``G`` adds concludes an item whose pattern applies a symbol
  ``S`` lacks, so its conclusions are never ``S`` items, and every rule of
  ``G`` keeps every premise variable in its conclusion, so no rule turns
  an item mentioning such a symbol back into an ``S`` item: **conservative**;
* a sentence over the entries of ``G``'s lexicon whose categories are in
  ``S``'s language, of at most `MAX_LENGTH` words, on which ``G``'s chart
  holds an ``S`` item that the chart of ``S``'s rules alone lacks:
  **neither**, with the sentence and the item as the witness;
* anything else is **undetermined**.

Results of generic code typed against ``Deduction extends S`` hold for an
extension exactly when its inclusion is conservative or definitional;
`extension_notes` reports every other verdict so a reader knows a result
about the core does not carry over.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from itertools import product

import didactic.api as dx

from quivers.dsl.ast_nodes import (
    DeductionDecl,
    LexiconCategoryFixed,
    Module,
    ObjectDecl,
    ObjectEffectApply,
    ObjectExpr,
    SemiringDecl,
    SequentRule,
    TheoryDecl,
    TypeName,
)
from quivers.dsl.compiler import Compiler
from quivers.dsl.compiler._deduction_positions import PositionSlots, position_slots
from quivers.dsl.compiler._deduction_presentation import (
    deduction_guard_names,
    deduction_view_names,
)
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.theories.values import Classification
from quivers.stochastic.agenda import DeductionSystem

MAX_LENGTH = 3
"""The longest sentence a refutation search parses."""

MAX_SENTENCES = 400
"""The most sentences a refutation search parses."""


class ExtensionVerdict(dx.Model):
    """The classification of one deduction's extension of one signature.

    Parameters
    ----------
    deduction : str
        The extending deduction.
    signature : str
        The extended signature.
    classification : Classification
        What the checker established.
    reason : str
        Why.
    sentence : tuple[str, ...]
        For ``"neither"``, the sentence the witness parses.
    item : str
        For ``"neither"``, the item of the signature's language the
        extension derives on it and the signature's rules do not.
    line, col : int
        The deduction's location.
    """

    deduction: str
    signature: str
    classification: Classification
    reason: str
    sentence: tuple[str, ...] = ()
    item: str = ""
    line: int = 0
    col: int = 0


def _symbols(pattern: ObjectExpr) -> set[str]:
    """Every applied symbol and atom-or-variable name of a pattern."""
    if isinstance(pattern, TypeName):
        return {pattern.name}
    if isinstance(pattern, ObjectEffectApply):
        found = {pattern.effect}
        for argument in pattern.args:
            found |= _symbols(argument)
        return found
    return set()


def _heads(pattern: ObjectExpr) -> set[str]:
    """Every applied symbol and every atom a pattern mentions."""
    if isinstance(pattern, ObjectEffectApply):
        found = {pattern.effect}
        for argument in pattern.args:
            found |= _heads(argument)
        return found
    return set()


def _variables(pattern: ObjectExpr, atoms: frozenset[str]) -> set[str]:
    """The variables of a pattern: names that are no atom or numeral."""
    return {
        name for name in _symbols(pattern) if name not in atoms and not name.isdigit()
    } - _heads(pattern)


def _positions(
    pattern: ObjectExpr, atoms: frozenset[str], slots: PositionSlots
) -> set[str]:
    """The variables of a pattern standing in chart-position slots."""
    if not isinstance(pattern, ObjectEffectApply):
        return set()
    flags = slots.get(pattern.effect, [])
    found: set[str] = set()
    for index, argument in enumerate(pattern.args):
        if (
            index < len(flags)
            and flags[index]
            and isinstance(argument, TypeName)
            and argument.name not in atoms
        ):
            found.add(argument.name)
        found |= _positions(argument, atoms, slots)
    return found


def _keeps_variables(
    rule: SequentRule, atoms: frozenset[str], slots: PositionSlots
) -> bool:
    """Whether every premise variable of a rule but its positions occurs in its conclusion."""
    premises: set[str] = set()
    positions: set[str] = set()
    for premise in rule.premises:
        premises |= _variables(premise, atoms)
        positions |= _positions(premise, atoms, slots)
    return premises - positions <= _variables(rule.conclusion, atoms)


def _core_atoms(deduction: DeductionDecl, signature: str) -> frozenset[str]:
    """The atoms of a signature's language, with what it includes."""
    for core in deduction.cores:
        if core.name == signature:
            return frozenset(core.symbols)
    raise ValueError(f"deduction {deduction.name} does not extend {signature}")


def _core_origins(deduction: DeductionDecl, signature: str) -> frozenset[str]:
    """The declarations whose rules and atoms are the signature's language."""
    for core in deduction.cores:
        if core.name == signature:
            return frozenset(core.includes)
    raise ValueError(f"deduction {deduction.name} does not extend {signature}")


def _sentences(words: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
    """Word sequences up to `MAX_LENGTH`, shortest first, at most `MAX_SENTENCES`."""
    count = 0
    for length in range(1, MAX_LENGTH + 1):
        for sentence in product(words, repeat=length):
            if count == MAX_SENTENCES:
                return
            count += 1
            yield sentence


def _in_language(item: tuple[object, ...] | object, atoms: frozenset[str]) -> bool:
    """Whether a chart item mentions only a signature's atoms."""
    if isinstance(item, tuple):
        if len(item) == 2 and item[0] == "atom":
            return item[1] in atoms
        head = item[0]
        if isinstance(head, str) and head not in atoms:
            return False
        return all(_in_language(part, atoms) for part in item[1:])
    return True


def _system(module: Module, deduction: DeductionDecl) -> DeductionSystem:
    """Compile one deduction with its objects and semiring declarations."""
    declarations = tuple(
        statement
        for statement in module.statements
        if isinstance(statement, ObjectDecl | SemiringDecl | TheoryDecl)
    )
    compiled = Compiler(
        module.with_(statements=(*declarations, deduction), tests=())
    ).compile()
    deductions = getattr(compiled, "deductions")
    assert isinstance(deductions, dict)
    system = deductions[deduction.name]
    assert isinstance(system, DeductionSystem)
    return system


def classify_extension(
    module: Module,
    deduction: DeductionDecl,
    signature: str,
    *,
    checked_env: Mapping[str, object] | None = None,
) -> ExtensionVerdict:
    """Classify a composed deduction's extension of one of its signatures.

    Parameters
    ----------
    module : Module
        The composed module holding the deduction.
    deduction : DeductionDecl
        A composed deduction.
    signature : str
        A signature it extends.
    checked_env
        The complete module's compiled environment, when the caller has it.

    Returns
    -------
    ExtensionVerdict
        The classification, with the reason or the witness.
    """
    atoms = _core_atoms(deduction, signature)
    origins = _core_origins(deduction, signature)
    rule_origins = {origin.symbol: origin.origin for origin in deduction.rule_origins}
    core_rules = tuple(
        rule for rule in deduction.rules if rule_origins.get(rule.name) in origins
    )
    added = tuple(rule for rule in deduction.rules if rule not in core_rules)
    added_symbols = sorted(
        origin.symbol for origin in deduction.origins if origin.origin not in origins
    )
    base = ExtensionVerdict(
        deduction=deduction.name,
        signature=signature,
        classification="undetermined",
        reason="",
        line=deduction.line,
        col=deduction.col,
    )
    if not added and not added_symbols:
        return base.with_(
            classification="definitional",
            reason=f"{deduction.name} adds no rules and no symbols to {signature}",
        )
    if not added:
        return base.with_(
            classification="conservative",
            reason=(
                f"{deduction.name} adds symbols and no rules to {signature}, so "
                "from any axioms its rules derive what the signature's do"
            ),
        )
    all_atoms = frozenset(deduction.atoms)
    if all(_heads(rule.conclusion) - atoms for rule in added) and all(
        _keeps_variables(rule, all_atoms, position_slots(deduction))
        for rule in deduction.rules
    ):
        return base.with_(
            classification="conservative",
            reason=(
                f"every rule {deduction.name} adds concludes an item applying a "
                f"symbol {signature} lacks, and no rule forgets a premise variable"
            ),
        )
    words = tuple(
        dict.fromkeys(
            word
            for entry in deduction.lexicon
            if isinstance(entry.category, LexiconCategoryFixed)
            and _heads(entry.category.category) | _symbols(entry.category.category)
            <= atoms
            for word in entry.words
        )
    )
    if words:
        if deduction_guard_names(deduction) | deduction_view_names(deduction):
            if checked_env is None:
                checked_env = Compiler(module).compile_env(defer_unresolved=True)
            extended = checked_env.get(deduction.name)
            if not isinstance(extended, DeductionSystem) or extended.reveal is not None:
                return base.with_(
                    reason="witness search through guards or views requires a "
                    "checked unspecialized chart"
                )
            # Keep the checked guard closures and their original Item type.
            # Rebuilding the source with fewer rules can change its vocabulary.
            extended = extended.with_(item_encoder=None, losses={})
            core_names = frozenset(rule.name for rule in core_rules)
            core = extended.with_(
                rules=tuple(rule for rule in extended.rules if rule.name in core_names),
                presentation=None,
            )
        else:
            core = _system(module, deduction.with_(rules=core_rules, deriving=()))
            extended = _system(module, deduction.with_(deriving=()))
        for sentence in _sentences(words):
            known = {
                repr(item)
                for item, weight in core(list(sentence)).chart.items()
                if not core.semiring.is_zero(weight).all()
            }
            for item, weight in extended(list(sentence)).chart.items():
                if (
                    _in_language(item, atoms)
                    and repr(item) not in known
                    and not extended.semiring.is_zero(weight).all()
                ):
                    return base.with_(
                        classification="neither",
                        reason=(
                            f"on {' '.join(sentence)!r} the rules of "
                            f"{deduction.name} derive {item!r}, an item of "
                            f"{signature}'s language its own rules do not"
                        ),
                        sentence=sentence,
                        item=repr(item),
                    )
    return base.with_(
        reason=(
            f"no sufficient condition holds and no sentence of at most "
            f"{MAX_LENGTH} words over {signature}'s lexical entries refutes it"
        ),
    )


def classify_extensions(
    module: Module, *, checked_env: Mapping[str, object] | None = None
) -> tuple[ExtensionVerdict, ...]:
    """Classify every extension of a signature by a deduction of a module.

    Parameters
    ----------
    module : Module
        A module; its deductions are composed first.
    checked_env
        The full module's compiled environment, used by guarded witness search.

    Returns
    -------
    tuple[ExtensionVerdict, ...]
        One verdict per deduction and signature it extends, in order.
    """
    composed = compose_deductions(module)
    if checked_env is None and any(
        isinstance(statement, DeductionDecl)
        and statement.cores
        and deduction_guard_names(statement) | deduction_view_names(statement)
        for statement in composed.statements
    ):
        checked_env = Compiler(composed).compile_env(defer_unresolved=True)
    return tuple(
        classify_extension(composed, statement, core.name, checked_env=checked_env)
        for statement in composed.statements
        if isinstance(statement, DeductionDecl)
        for core in statement.cores
    )


def extension_notes(
    module: Module, *, checked_env: Mapping[str, object] | None = None
) -> tuple[ExtensionVerdict, ...]:
    """The extensions whose generic results do not carry over from the core.

    Parameters
    ----------
    module : Module
        A module.
    checked_env
        The full module's compiled environment, used by guarded witness search.

    Returns
    -------
    tuple[ExtensionVerdict, ...]
        Every verdict that is neither definitional nor conservative: for
        those deductions, a result of generic code typed against
        ``Deduction extends S`` holds for ``S`` only.
    """
    return tuple(
        verdict
        for verdict in classify_extensions(module, checked_env=checked_env)
        if verdict.classification not in ("definitional", "conservative")
    )


__all__ = [
    "ExtensionVerdict",
    "MAX_LENGTH",
    "MAX_SENTENCES",
    "classify_extension",
    "classify_extensions",
    "extension_notes",
]
