"""A theory states a module signature: its laws bind the modules that match.

A signature includes a theory, a module parameter is bounded by one, and a
view maps one into a signature. In each case the theory's equations are
laws of the signature, checked as laws written in it are and named by the
theory that declares them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from quivers.cli import main
from quivers.dsl import load
from quivers.dsl.modules import ModuleError
from quivers.testing import run_module
from quivers.testing.runner import ModuleReport

_SEMILATTICE = """\
theory Semilattice
    sorts V
    operations
        meet : V, V -> V
    equations
        idempotent : meet(x, x) = x
        commutative : meet(x, y) = meet(y, x)
"""

_VALUES = """
signature Values
    family V : Type
    define meet(x : V, y : V) : V !{}
"""

_INCLUDED = _SEMILATTICE + _VALUES + "    include Semilattice\n"

_VIEWED = (
    _SEMILATTICE
    + _VALUES
    + """
view laws : Semilattice -> Values
    V => V
    meet => meet
"""
)


def _module(body: str, ascription: str = " : Values", name: str = "And") -> str:
    """A module over the Booleans whose ``meet`` returns an expression."""
    return f"""
module {name}{ascription}
    export family V : Type = Bool
    export define meet(x : V, y : V) : V !{{}} =
        return {body}
"""


def _report(tmp_path: Path, source: str, **modules: str) -> ModuleReport:
    """Test a file beside the modules it imports.

    Parameters
    ----------
    tmp_path : Path
        A directory for the files.
    source : str
        The file.
    **modules : str
        Each other file's source, by stem.

    Returns
    -------
    ModuleReport
        Its laws' and its tests' outcomes.
    """
    for name, text in {**modules, "main": source}.items():
        (tmp_path / f"{name}.qvr").write_text(text)
    return run_module(tmp_path / "main.qvr", roots=(tmp_path,))


def _laws(report: ModuleReport) -> set[str]:
    """The names of the laws a report checked, the file having loaded."""
    assert report.error == ""
    return {law.law for law in report.laws}


@pytest.mark.parametrize("signature", [_INCLUDED, _VIEWED], ids=["include", "view"])
def test_a_module_that_satisfies_the_theory_matches(
    tmp_path: Path, signature: str
) -> None:
    source = signature + _module("x && y")
    names = _laws(_report(tmp_path, source))
    suffix = " (by view laws)" if "view laws" in signature else ""
    assert names == {
        f"Semilattice.idempotent{suffix}",
        f"Semilattice.commutative{suffix}",
    }
    load(tmp_path / "main.qvr")


def test_the_witness_is_independent_of_assignment_order(tmp_path, monkeypatch):
    """Enumerate the two failures of commutativity in both orders."""
    from quivers.dsl.theories import models

    verify = models.verify_model
    observed = []

    def reverse(*args):
        verdict = verify(*args)
        if verdict.violations:
            observed.append(len(verdict.violations))
            assert models._counterexample(verdict) == models._counterexample(
                verdict.with_(violations=verdict.violations[::-1])
            )
        return verdict

    monkeypatch.setattr(models, "verify_model", reverse)
    report = _report(tmp_path, _INCLUDED + _module("x"))
    assert "at x = false, y = true: the left side" in report.error
    assert 2 in observed


@pytest.mark.parametrize("signature", [_INCLUDED, _VIEWED], ids=["include", "view"])
@pytest.mark.parametrize(
    ("body", "law", "counterexample"),
    [
        ("(x && y) == false", "idempotent", "x = false"),
        ("x", "commutative", "x = false, y = true"),
    ],
)
def test_a_violation_names_the_theorys_equation(
    tmp_path: Path, signature: str, body: str, law: str, counterexample: str
) -> None:
    source = signature + _module(body)
    report = _report(tmp_path, source)
    line = source[: source.index("module And")].count("\n") + 1
    assert f"main.qvr:{line}:" in report.error
    assert "[signature-mismatch]" in report.error
    assert f"'Semilattice.{law}" in report.error
    assert f"at {counterexample}: the left side" in report.error
    with pytest.raises(ModuleError) as refused:
        load(tmp_path / "main.qvr")
    assert f"'Semilattice.{law}" in str(refused.value)


def test_a_theory_bounds_a_module_parameter(tmp_path: Path) -> None:
    functor = """
module Use(M : Semilattice)
    export define twice(x : M.V, y : M.V) : M.V !{} =
        M.meet(x, y)
"""
    applied = "\nmodule Used = Use(And)\n"
    accepted = _SEMILATTICE + functor + _module("x && y", "") + applied
    test = '\ntest "used" =\n    expect Used.twice(true, false) == false\n'
    report = _report(tmp_path, accepted + test)
    assert _laws(report) == {"Semilattice.idempotent", "Semilattice.commutative"}
    assert [result.status for result in report.results] == ["passed"]
    refused = accepted.replace("x && y", "x == y")
    line = refused[: refused.index("module Used")].count("\n") + 1
    error = _report(tmp_path, refused).error
    assert f"main.qvr:{line}:" in error
    assert "violates the law 'Semilattice.idempotent' at x = false" in error


@pytest.mark.parametrize("signature", [_INCLUDED, _VIEWED], ids=["include", "view"])
def test_generic_code_relies_on_the_laws(tmp_path: Path, signature: str) -> None:
    """A parameter known by the signature is known to satisfy the theory."""
    generic = """
signature Needs
    family V : Type
    define meet(x : V, y : V) : V !{}
    equations
        same : meet(a, a) = a

module Inner(N : Needs)
    export define twice(x : N.V) : N.V !{} =
        N.meet(x, x)

module Outer(M : Values)
    module Inside = Inner(M)
"""
    assert _report(tmp_path, signature + generic).error == ""
    bare = _SEMILATTICE + _VALUES + generic
    error = _report(tmp_path, bare).error
    assert "it owes the law 'same'" in error


def test_a_law_two_theories_share_is_checked_once(tmp_path: Path) -> None:
    source = """\
theory Base
    sorts V
    operations
        meet : V, V -> V
    equations
        assoc : meet(meet(x, y), z) = meet(x, meet(y, z))

theory Unital
    include Base
    operations
        top : V
    equations
        left : meet(top, x) = x

theory Commuting
    include Base
    equations
        comm : meet(x, y) = meet(y, x)

signature Values
    include Unital
    include Commuting
"""
    module = (
        _module("x && y") + "    export define top() : V !{} =\n        return true\n"
    )
    report = _report(tmp_path, source + module)
    assert _laws(report) == {"Base.assoc", "Unital.left", "Commuting.comm"}
    assert len(report.laws) == 3


def test_a_renamed_copy_of_a_theory_is_a_law_of_each_name(tmp_path: Path) -> None:
    source = (
        _SEMILATTICE
        + """
theory Joins = Semilattice renaming (meet => join)

signature Values
    include Semilattice
    include Joins
"""
        + _module("x && y")
        + "    export define join(x : V, y : V) : V !{} =\n        return x || y\n"
    )
    assert len(_laws(_report(tmp_path, source))) == 4
    broken = source.replace("return x || y", "return x")
    error = _report(tmp_path, broken).error
    assert "renaming (meet => join).commutative'" in error


def test_a_signatures_family_of_a_type_stands_for_the_sort(tmp_path: Path) -> None:
    """The sort is read as the type the signature gives the family."""
    source = _SEMILATTICE + _VALUES.replace(
        "family V : Type\n    define meet(x : V, y : V) : V !{}",
        "family V : Type = Bool\n    define meet(x : Bool, y : V) : Bool !{}",
    )
    included = source + "    include Semilattice\n" + _module("x && y")
    assert len(_laws(_report(tmp_path, included))) == 2


@pytest.mark.parametrize(
    ("stated", "given"),
    [
        ("define meet(x : V) : V !{}", "a computation (V) -> V"),
        ("define meet(x : V, y : V) : Bool !{}", "a computation (V, V) -> Bool"),
        ("family meet : Type", "a family of types"),
    ],
)
def test_an_item_that_disagrees_with_the_theory_is_refused(
    tmp_path: Path, stated: str, given: str
) -> None:
    source = _INCLUDED.replace("define meet(x : V, y : V) : V !{}", stated)
    error = _report(tmp_path, source).error
    line = source[: source.index("    " + stated)].count("\n") + 1
    assert f"main.qvr:{line}:" in error
    assert "[signature-item]" in error
    assert "whose 'meet' is a computation (V, V) -> V" in error
    assert f"states 'meet' as {given}" in error


def test_two_signatures_that_state_one_computation_are_still_refused(
    tmp_path: Path,
) -> None:
    """Only a theory's operation is the signature's computation of its name."""
    source = _VALUES + _VALUES.replace("Values", "Others")
    source += "\nsignature Both\n    include Values\n    include Others\n"
    assert "specifies 'meet' twice" in _report(tmp_path, source).error


def test_a_view_sends_an_operation_to_a_term(tmp_path: Path) -> None:
    """The image of a law calls the term's computations, constants included,
    and none of its variables takes a computation's name."""
    source = (
        """\
theory Unary
    sorts S
    operations
        f : S -> S
    equations
        fixed : f(f(top)) = f(top)

signature Values
    family V : Type
    define top() : V !{}
    define meet(x : V, y : V) : V !{}

view through : Unary -> Values
    S => V
    f(a) => meet(a, top)
"""
        + _module("x && y")
        + "    export define top() : V !{} =\n        return true\n"
    )
    assert _laws(_report(tmp_path, source)) == {"Unary.fixed (by view through)"}
    broken = source.replace("return x && y", "return x == false")
    error = _report(tmp_path, broken).error
    assert "'Unary.fixed (by view through)' at top_1 = false" in error


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        ("meet(x, y) => meet(x)", "'meet' takes 2 arguments, got 1"),
        ("meet => other", "is sent to an operation of 'Values'"),
        (
            "meet => meet\n    assume idempotent",
            "a signature, whose modules are each checked against every equation",
        ),
    ],
)
def test_a_view_that_is_no_morphism_is_refused_at_it(
    tmp_path: Path, mapping: str, message: str
) -> None:
    source = _VIEWED.replace("meet => meet", mapping)
    error = _report(tmp_path, source).error
    first = source[: source.index("view laws")].count("\n") + 1
    assert "[signature-item]" in error
    assert message in error
    assert any(f"main.qvr:{line}:" in error for line in range(first, first + 5))


def test_a_view_to_an_effectful_computation_is_refused(tmp_path: Path) -> None:
    source = _VIEWED.replace(
        "define meet(x : V, y : V) : V !{}", "define meet(x : V, y : V) : V !{| e}"
    )
    error = _report(tmp_path, source).error
    assert "sends 'meet' to a term that calls 'meet'" in error


def test_a_view_into_an_imported_signature_is_refused(tmp_path: Path) -> None:
    library = (_SEMILATTICE + _VALUES).replace("\nsignature", "\nexport signature")
    library = "export " + library
    source = (
        "import lib\n\nview laws : lib.Semilattice -> lib.Values\n"
        "    V => V\n    meet => meet\n"
    )
    error = _report(tmp_path, source, lib=library).error
    assert "main.qvr:3:0: error[signature-item]" in error
    assert "a signature of another module" in error


def test_an_imported_theory_is_included(tmp_path: Path) -> None:
    source = (
        "import lib\n" + _VALUES + "    include lib.Semilattice\n" + _module("x == y")
    )
    error = _report(tmp_path, source, lib="export " + _SEMILATTICE).error
    assert "'lib.Semilattice.idempotent' at x = false" in error


def test_a_theory_with_dependent_sorts_states_no_signature(tmp_path: Path) -> None:
    source = """\
theory Category
    sorts Ob, Hom(a b : Ob)
    operations
        id : (x : Ob) -> Hom(x, x)

signature Values
    include Category
"""
    error = _report(tmp_path, source).error
    assert "main.qvr:7:" in error
    assert "theory 'Category' has sorts that depend on the elements" in error


def test_another_declaration_is_no_signature(tmp_path: Path) -> None:
    source = (
        _VALUES
        + "    include Letter\n\nfamily Letter : Type\n    constructor P : Letter\n"
    )
    assert "'Letter' is not a signature" in _report(tmp_path, source).error


def test_a_rule_is_a_law_of_the_signature(tmp_path: Path) -> None:
    """A rule ``l ~> r`` states the equation ``l = r``."""
    source = _INCLUDED.replace("meet(x, x) = x", "meet(x, x) ~> x")
    assert "Semilattice.idempotent" in _laws(
        _report(tmp_path, source + _module("x && y"))
    )
    error = _report(tmp_path, source + _module("x == y")).error
    assert "'Semilattice.idempotent' at x = false" in error


def test_a_law_variable_is_never_another_declaration(tmp_path: Path) -> None:
    """A theory's variable stays one beside a constant or a computation of
    its name."""
    source = """\
theory Odd
    sorts V
    operations
        meet : V, V -> V
    equations
        word : meet(unit, true) = meet(true, unit)
        plain : meet(meet(x, y), y) = meet(x, y)

define x() : Bool !{} =
    return true
""" + _module("x && y", " : Odd")
    assert _laws(_report(tmp_path, source)) == {"Odd.word", "Odd.plain"}
    broken = source.replace("return x && y", "return x")
    error = _report(tmp_path, broken).error
    assert "'Odd.word' at true_1 = " in error or "'Odd.word' at unit_1 = " in error


def test_a_constant_in_a_view_is_the_signatures_constant(tmp_path: Path) -> None:
    """The law holds at the constant's value and not at every value."""
    source = (
        """\
theory Unary
    sorts S
    operations
        f : S -> S
    equations
        fixed : f(x) = x

signature Values
    family V : Type
    define top() : V !{}
    define meet(x : V, y : V) : V !{}

view through : Unary -> Values
    S => V
    f(a) => meet(a, top)
"""
        + _module("x && y")
        + "    export define top() : V !{} =\n        return true\n"
    )
    assert _laws(_report(tmp_path, source)) == {"Unary.fixed (by view through)"}
    broken = source.replace("return true", "return false")
    error = _report(tmp_path, broken).error
    assert "'Unary.fixed (by view through)' at x = true" in error


def test_a_theory_with_one_name_for_two_items_is_refused_at_it(
    tmp_path: Path,
) -> None:
    source = """\
theory Clash
    sorts V
    operations
        V : V

signature Values
    include Clash
"""
    error = _report(tmp_path, source).error
    assert "main.qvr:4:8: error[signature-item]" in error
    assert "signature Clash specifies 'V' twice" in error


@pytest.mark.parametrize("body", ["x && y", "x == y"])
def test_the_commands_agree(
    tmp_path: Path, body: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "main.qvr"
    path.write_text(_INCLUDED + _module(body))
    refused = body == "x == y"
    assert main(["check", str(path), "--root", str(tmp_path)]) == int(refused)
    printed = capsys.readouterr()
    assert ("'Semilattice.idempotent'" in printed.out + printed.err) == refused
    assert bool(_report(tmp_path, path.read_text()).error) == refused


def test_a_view_states_the_laws_over_the_signatures_names(tmp_path: Path) -> None:
    signature = _VIEWED.replace("define meet", "define common").replace(
        "meet => meet", "meet => common"
    )
    module = _module("x && y").replace("define meet", "define common")
    names = _laws(_report(tmp_path, signature + module))
    assert names == {
        "Semilattice.idempotent (by view laws)",
        "Semilattice.commutative (by view laws)",
    }
    error = _report(tmp_path, signature + module.replace("x && y", "x")).error
    assert "'Semilattice.commutative (by view laws)' at x = false, y = true" in error
