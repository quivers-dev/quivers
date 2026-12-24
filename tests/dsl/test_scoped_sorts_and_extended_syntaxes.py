"""Several bounds of a scoped sort, and a syntax that extends others.

``T : FO.Derivation[N, H]`` bounds the free variables of a term, one bound
for each sort of variables it can hold, and ``syntax S extends A, B`` names
the syntaxes a syntax takes its sorts and constructors from. Both parse,
print and resolve, and both are refused where they are written.
"""

from __future__ import annotations

import pytest

from quivers.dsl import loads
from quivers.dsl.ast_nodes import DeductionDecl, SyntaxDecl
from quivers.dsl.ast_nodes.qiec import QiecIndexBinder, QiecUserIndexSort
from quivers.dsl.emit import module_to_source
from quivers.dsl.modules import MappingLoader, interpret_source
from quivers.dsl.parser import parse
from quivers.dsl.parser.core import file_names, parse_tree
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError

BOUNDS = """import std.semiring

object Domain : FinSet 1

syntax L
    sorts
        Term : object
    constructors
        Zero : Term
        All : (x : Term).Term -> Term

deduction G[W = std.semiring.Boolean] : Domain -> Domain
    constructor start : Nat, Nat -> Item
    constructor found : L.Term -> Item
    rule pick[T : L.Term[N, H]] : start(N, H) |- found(T)
"""

EXTENDS = """syntax A
    sorts
        Term : object
    constructors
        Zero : Term

syntax B
    sorts
        Type : object
    constructors
        Base : Type

syntax C extends A, B
    sorts
        Judgment : object
    constructors
        Has : Term, Type -> Judgment
"""


def test_every_bound_of_a_scoped_sort_is_kept():
    module = parse(BOUNDS)
    (deduction,) = [x for x in module.statements if isinstance(x, DeductionDecl)]
    (binder,) = deduction.rules[0].parameters
    assert isinstance(binder, QiecIndexBinder)
    assert isinstance(binder.sort, QiecUserIndexSort)
    assert binder.sort.scopes == ("N", "H")
    emitted = module_to_source(module)
    assert "[T : L.Term[N, H]]" in emitted
    assert module_to_source(parse(emitted)) == emitted


def test_two_bounds_are_refused_at_the_sort():
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(BOUNDS)
    error = raised.value
    assert error.code == "qvr-unfinished-form"
    assert error.message == (
        "`L.Term[N, H]` is read by the grammar and has no meaning yet"
    )
    assert (error.line, error.column) == (15, 18)


def test_one_bound_still_loads():
    loads(BOUNDS.replace("[N, H]] : start(N, H)", "[N]] : start(N, H)"))


def test_every_extended_syntax_is_kept():
    module = parse(EXTENDS)
    syntaxes = [x for x in module.statements if isinstance(x, SyntaxDecl)]
    assert [x.extends for x in syntaxes] == [(), (), ("A", "B")]
    emitted = module_to_source(module)
    assert "syntax C extends A, B\n" in emitted
    assert module_to_source(parse(emitted)) == emitted


def test_an_extension_is_refused_at_the_syntax():
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(EXTENDS)
    error = raised.value
    assert error.code == "qvr-unfinished-form"
    assert error.message == (
        "`syntax C extends A, B` is read by the grammar and has no meaning yet"
    )
    assert (error.line, error.column) == (13, 0)


def test_an_extended_syntax_resolves_through_an_import():
    """Mutation caught: the names after ``extends`` left as labels, which an
    import alias would not reach."""
    root = "import lib as L\n\nsyntax C extends L.A\n    sorts\n        J : object\n"
    library = "export " + EXTENDS[: EXTENDS.index("\nsyntax B")]
    flat = interpret_source(root, loader=MappingLoader({"lib": library}))
    names = {
        name
        for statement in flat.module.statements
        if isinstance(statement, SyntaxDecl)
        for name in statement.extends
    }
    declared = {
        statement.name
        for statement in flat.module.statements
        if isinstance(statement, SyntaxDecl)
    }
    assert names and names <= declared


def _argument_roles(source: str) -> dict[str, str]:
    """How each constructor argument of a file is read.

    Parameters
    ----------
    source : str
        The file.

    Returns
    -------
    dict of str to str
        Each written argument with its role.
    """
    return {
        occurrence.text: occurrence.role
        for occurrence in file_names(parse_tree(source)).occurrences
        if (occurrence.parent_kind, occurrence.field)
        == ("constructor_argument", "sort")
    }


def test_a_bare_name_of_an_extended_syntaxs_sort_is_that_sort():
    """A sort reached through an extension is read bare, and a name no
    extended syntax declares is a type of the module."""
    assert _argument_roles(EXTENDS) == {"Term": "label", "Type": "label"}
    chained = EXTENDS.replace("syntax B\n", "export syntax B extends A\n").replace(
        "extends A, B", "extends B"
    )
    assert _argument_roles(chained) == {"Term": "label", "Type": "label"}
    apart = EXTENDS.replace("extends A, B", "extends A")
    assert _argument_roles(apart) == {"Term": "label", "Type": "reference"}


def test_an_extension_in_an_unmatched_signature_is_refused():
    """A signature's items are never elaborated, so a syntax only a
    signature declares reaches no other refusal."""
    before, _, extension = EXTENDS.partition("syntax C")
    item = "".join(
        f"    {line}\n" if line else "\n"
        for line in f"syntax C{extension}".splitlines()
    )
    source = f"{before}signature S\n{item}"
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    error = raised.value
    assert error.code == "qvr-unfinished-form"
    assert error.message == (
        "`syntax C extends A, B` is read by the grammar and has no meaning yet"
    )
    assert (error.line, error.column) == (14, 4)
    loads(source.replace(" extends A, B", "").replace("Term, Type -> J", "J -> J"))


def test_two_bounds_in_an_unmatched_signature_are_refused():
    """A deduction a signature states keeps its rules unread until a module
    matches it."""
    before, _, deduction = BOUNDS.partition("deduction G[W = std.semiring.Boolean]")
    item = "".join(f"    {line}\n" for line in f"deduction G{deduction}".splitlines())
    source = f"{before}signature S\n{item}"
    with pytest.raises(QiecDiagnosticError) as raised:
        loads(source)
    error = raised.value
    assert error.code == "qvr-unfinished-form"
    assert error.message == (
        "`L.Term[N, H]` is read by the grammar and has no meaning yet"
    )
    assert (error.line, error.column) == (16, 22)
    loads(source.replace("[N, H]] : start(N, H)", "[N]] : start(N, H)"))
