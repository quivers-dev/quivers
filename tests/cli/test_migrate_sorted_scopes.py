"""A variable's position counts the intervening binders of its own sort."""

import pytest

from quivers.cli.migrations import v0_97_0_to_v0_98_0 as hop
from quivers.cli.migrations._common import MigrationError
from quivers.cli.migrations.v0_97_0_to_v0_98_0.sorted_scopes import FEATURE
from quivers.dsl import loads

FO = """syntax FO
    sorts
        Term : object
        Proof : object
        Name : data
    constructors
        Named : Name -> Term
        At : Proof, Term -> Proof
        Implication : (h : Proof).Proof -> Proof
        Generalize : (x : Term).Proof -> Proof

"""
LAMBDA = FEATURE.probes[0].source.decode()


def _migrate(text: str) -> str:
    return hop.migrate(text.encode()).decode()


@pytest.mark.parametrize(
    ("member", "args", "result"),
    [("shift", "t, 0, 1", "L.Term"), ("occurs", "t, 0", "Bool")],
)
def test_a_single_sort_names_the_operation(member: str, args: str, result: str) -> None:
    source = (
        LAMBDA
        + f"\ndefine f(t : L.Term) : {result} !{{}} =\n    L.Term.{member}({args})\n"
    )
    migrated = _migrate(source)
    assert migrated == source.replace(f".{member}(", f".{member}.Term(")
    loads(migrated)
    assert _migrate(migrated) == migrated


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("FO.Proof.shift(t, 0, 1)", "FO.Term, FO.Proof"),
        ("FO.Proof.occurs(t, 0)", "FO.Term, FO.Proof"),
        ("FO.Proof.clashes.Term(t, 0)", "indices of different sorts"),
        ("FO.Proof.subst.Proof(t, 1, t)", "substitution index"),
        ("FO.Proof.var(2)", "among the variables"),
        ("FO.Proof.Generalize(FO.Proof.var(0))", "names a binder of FO.Term"),
    ],
)
def test_the_hop_locates_an_ambiguous_index(body: str, reason: str) -> None:
    with pytest.raises(MigrationError, match="line .*column .*" + reason):
        _migrate(FO + "define f(t : FO.Proof) : FO.Proof !{} =\n    " + body + "\n")


def test_all_variables_are_renumbered_once_in_their_own_scopes() -> None:
    source = (
        FO
        + """define f() : FO.Proof !{} =
    return FO.Proof.Implication(FO.Proof.Generalize(FO.Proof.At(FO.Proof.var(1), FO.Term.var(0))))
"""
    )
    result = _migrate(source)
    assert result == source.replace("Proof.var(1)", "Proof.var(0)")
    loads(result)


def test_an_index_argument_loses_one_intervening_binder() -> None:
    syntax = FO.replace(
        "        Name : data", "        Hyp : index\n        Name : data"
    ).replace("        Named :", "        Use : Hyp -> Proof\n        Named :")
    source = (
        syntax
        + "define f() : FO.Proof !{} =\n    return FO.Proof.Generalize(FO.Proof.Use(6))\n"
    )
    assert _migrate(source) == source.replace("Use(6)", "Use(5)")


def test_a_bound_tied_to_an_item_cannot_be_repeated() -> None:
    source = (
        "import std.semiring\n\nobject Domain : FinSet 1\n\n"
        + FO
        + """deduction G[W = std.semiring.Boolean] : Domain -> Domain
    constructor start : Nat -> Item
    constructor found : FO.Proof -> Item
    rule pick[T : FO.Proof[N]] : start(M) |- found(T)
"""
    )
    with pytest.raises(MigrationError, match="one bound for each"):
        _migrate(source.replace("start(M)", "start(N)"))


def test_a_qualified_shift_in_a_bound_call_uses_the_imported_sort() -> None:
    """The spelling of a call through the alias used in ccg.semantics."""
    source = """import std.syntax.lambda as L

export define compose(f : L.Lambda.Term, total : Int) : L.Lambda.Term !{} =
    let primary <- L.Lambda.Term.shift(f, 0, total)
    return primary
"""
    assert _migrate(source) == source.replace(".shift(", ".shift.Term(")
