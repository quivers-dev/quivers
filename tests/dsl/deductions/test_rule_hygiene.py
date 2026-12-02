"""A rule's variables are bound where the rule is written.

A signature's rule resolves its identifiers in the signature's scope: the
atoms visible there are constants and every other identifier is a pattern
variable or a bound name of the rule. A deduction extending the signature
may declare more atoms, and one spelled like a variable of an inherited
rule must not turn that variable into a constant. Every variable name of
the standard library's grammar signatures, declared as an atom of an
extending grammar, leaves the composed rules what they were.
"""

from __future__ import annotations

from pathlib import Path

import didactic.api as dx
import pytest

import quivers
from quivers._values import HeldValue
from quivers.dsl import loads, parse
from quivers.dsl import deduction_composition
from quivers.dsl.ast_nodes import (
    DeductionDecl,
    DeductionSignatureDecl,
    ObjectSpine,
    SequentRule,
    TypeName,
)
from quivers.dsl.deduction_composition import compose_deductions
from quivers.dsl.deduction_schemata import canonical_rule
from quivers.dsl.modules import interpret_source
from quivers.stochastic.agenda import DeductionSystem

GRAMMARS = Path(quivers.__file__).parent / "stdlib" / "std" / "grammar"
LIBRARIES = {
    "std.grammar.ccg": GRAMMARS / "ccg.qvr",
    "std.grammar.ccg.semantics": GRAMMARS / "ccg" / "semantics.qvr",
    "std.grammar.lambek": GRAMMARS / "lambek.qvr",
}
BASELINE = "Fresh"

CAPTURE = """\
import std.grammar.ccg.semantics as M

object Term : FinSet 8

deduction signature Named
    extends M.Semantic
    atoms {category}

deduction Grammar : Term -> Term [start=S, depth=4]
    extends Named, M.Application
    atoms x, y
    lexicon
        "x" : {category} = x
        "y" : Bwd(S, {category}) = y
"""


def _signatures(library: str) -> tuple[DeductionSignatureDecl, ...]:
    """The signatures of a library module, as written."""
    module = parse(LIBRARIES[library].read_text())
    return tuple(
        statement
        for statement in module.statements
        if isinstance(statement, DeductionSignatureDecl)
    )


def _names(rule: SequentRule) -> set[str]:
    """Every identifier a rule writes, a spine's argument at each length."""
    found: set[str] = set()
    pending: list[HeldValue] = [*rule.premises, rule.conclusion]
    while pending:
        value = pending.pop()
        if isinstance(value, TypeName):
            found.add(value.name)
        elif isinstance(value, ObjectSpine):
            found |= {f"{value.argument}_{length}" for length in range(1, 4)}
            pending.append(value.head)
        elif isinstance(value, tuple):
            pending.extend(value)
        elif isinstance(value, dx.Model):
            pending.extend(
                getattr(value, field) for field in type(value).__field_specs__
            )
    return found


def _variables(library: str) -> list[str]:
    """The variable names of a library's rules: identifiers no signature declares."""
    signatures = _signatures(library) + _signatures("std.grammar.ccg")
    atoms = {
        symbol
        for signature in signatures
        for symbol in (*signature.atoms, *signature.binders)
    }
    return sorted(
        name
        for signature in _signatures(library)
        for rule in signature.rules
        for name in _names(rule)
        if name not in atoms and not name.isdigit()
    )


def _grammar(library: str, atom: str) -> str:
    """A grammar extending every rule signature of a library and declaring one atom."""
    extended = ", ".join(
        f"L.{signature.name}"
        for signature in _signatures(library)
        if (signature.rules or signature.instantiations) and not signature.deriving
    )
    return f"""\
import {library} as L

object Word : FinSet 4

deduction signature Extra
    extends {extended}
    atoms {atom}

deduction Grammar : Word -> Word [start=S, depth=4]
    extends Extra
    atoms w
    lexicon
        "w" : S = w
"""


def _shapes(library: str, atom: str) -> dict[str, str]:
    """Each composed rule of the grammar up to the names of its variables."""
    flat = interpret_source(_grammar(library, atom))
    (grammar,) = [
        statement
        for statement in compose_deductions(flat.module).statements
        if isinstance(statement, DeductionDecl) and statement.name.endswith("Grammar")
    ]
    atoms = frozenset((*grammar.atoms, *grammar.binders))
    return {rule.name: canonical_rule(rule, atoms) for rule in grammar.rules}


CASES = [
    (library, name)
    for library in LIBRARIES
    for name in sorted(set(_variables(library)))
]


def test_every_library_names_variables() -> None:
    for library in LIBRARIES:
        assert {"I", "J", "K", "X"} <= set(_variables(library))


@pytest.mark.parametrize(("library", "name"), CASES)
def test_an_atom_spelled_like_a_variable_leaves_the_rules_unchanged(
    library: str, name: str
) -> None:
    assert _shapes(library, name) == _shapes(library, BASELINE)


def test_resolving_in_the_extending_scope_would_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        deduction_composition, "_hygienic", lambda rule, visible, composed: rule
    )
    assert _shapes("std.grammar.ccg.semantics", "A") != _shapes(
        "std.grammar.ccg.semantics", BASELINE
    )


@pytest.mark.parametrize("category", ["A", "P"])
def test_a_category_named_like_a_variable_parses(category: str) -> None:
    program = loads(CAPTURE.format(category=category))
    deductions = getattr(program, "deductions")
    assert isinstance(deductions, dict)
    (grammar,) = [
        system for name, system in deductions.items() if name.endswith("Grammar")
    ]
    assert isinstance(grammar, DeductionSystem)
    weight = float(grammar(["x", "y"]).goal_weight().detach())
    assert weight == pytest.approx(0.0)
